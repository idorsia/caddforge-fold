"""Validated configuration for ``fold/predict``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from caddforge.config import BaseConfig
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..engines.registry import EngineSettings, engine_ids, example_settings
from ..runtime import node_local_path
from ..sequences import normalize_sequence, validate_chain_ids
from ..templates import TemplateSpec

LIGAND_CHAIN_CANDIDATES = ("L", "Z", "Y", "X", "W", "V")


class ProteinChain(BaseModel):
    """One protein entity; several chain ids declare identical copies."""

    model_config = ConfigDict(extra="forbid")

    chain_ids: list[str] = Field(min_length=1, examples=[["A"]])
    sequence: str = Field(
        description="One-letter amino-acid sequence as predicted (1-based positions).",
        examples=["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ"],
    )
    unpaired_msa_path: Path | None = Field(
        default=None,
        description="Unpaired A3M whose first record is this chain's sequence.",
    )
    paired_msa_path: Path | None = Field(
        default=None,
        description="Paired A3M (heteromers only); rows pair across entities.",
    )
    templates: list[TemplateSpec] = Field(
        default_factory=list,
        description=(
            "User-supplied structural templates (PDB/mmCIF) for this entity, for example a crystal "
            "structure of the receptor. Each is aligned to the sequence above and normalized once; "
            "never downloaded. OpenFold3 and Boltz-2 use every template, RF3 the first."
        ),
    )

    @field_validator("sequence")
    @classmethod
    def _sequence(cls, value: str) -> str:
        return normalize_sequence(value)

    @field_validator("chain_ids")
    @classmethod
    def _chain_ids(cls, value: list[str]) -> list[str]:
        return validate_chain_ids(value)

    @field_validator("unpaired_msa_path", "paired_msa_path")
    @classmethod
    def _absolute(cls, value: Path | None) -> Path | None:
        return None if value is None else Path(value).expanduser().resolve()


class MSAOptions(BaseModel):
    """Behaviour when a chain has no precomputed MSA."""

    model_config = ConfigDict(extra="forbid")

    on_missing: Literal["fail", "single_sequence"] = Field(
        default="fail",
        description=(
            "fail: every chain needs an unpaired MSA. single_sequence: predict without "
            "MSAs (explicit, recorded; usually much less accurate)."
        ),
    )


class QCOptions(BaseModel):
    """Structural quality control."""

    model_config = ConfigDict(extra="forbid")

    run_posebusters: bool = Field(default=True, description="Run PoseBusters dock checks per pose.")
    workers: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Parallel processes for chemistry mapping and QC of predicted poses on the prediction node; "
            "default: the CPUs allocated to the job. 1 runs serially."
        ),
    )


class PredictConfig(BaseConfig):
    """Cofolding of one receptor with every microstate of a ligand library."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    protein_chains: list[ProteinChain] = Field(min_length=1)
    ligands_path: Path = Field(
        description="Prepared, protonated ligand SDF; each record is one authoritative microstate.",
    )
    ligand_id_property: str | None = Field(
        default=None, description="SD property holding the ligand id; the record title otherwise."
    )
    pocket_residues: list[str] = Field(
        default_factory=list,
        description="Pocket as 'chain:position' with one-based positions in the declared sequence.",
    )
    engines: list[EngineSettings] = Field(  # type: ignore[valid-type]
        min_length=1,
        description=(
            "Engines to run, each with its own environment pack and parameters: openfold3 "
            "(OpenBind-0), boltz (Boltz-2) and rf3 (RoseTTAFold3). List one entry to run a single "
            "engine; entries with enabled: false are skipped."
        ),
    )
    msa_manifest_path: Path | None = Field(
        default=None,
        description=(
            "msa_manifest.json from fold/colabfold-search. Supplies MSAs for chains without "
            "explicit paths, matched by sequence and (for paired MSAs) chain composition."
        ),
    )
    msa: MSAOptions = Field(default_factory=MSAOptions)
    qc: QCOptions = Field(default_factory=QCOptions)
    environment_cache_dir: Path | None = Field(
        default=None,
        description=(
            "Node-local cache for unpacked engine environments; defaults to the scratch "
            "base on allocated workers and the user cache directory otherwise."
        ),
    )
    keep_engine_outputs: bool = Field(
        default=True, description="Publish the engine's native output tree for provenance."
    )
    allow_partial_ensemble: bool = Field(
        default=False,
        description=(
            "Explicitly accept microstates for which some requested engine/seed/sample "
            "members are missing. Missing members are always reported; by default they "
            "make the microstate incomplete, exclude its poses from the usable manifest "
            "and fail the job."
        ),
    )
    fail_without_usable_pose: bool = Field(
        default=True,
        description=(
            "Fail the job when every microstate executed but none has a usable pose. "
            "Campaign coordinators set false: fatal-QC-only outcomes are scientific results."
        ),
    )

    @field_validator("engines", mode="before")
    @classmethod
    def _legacy_engine_entries(cls, value: Any) -> Any:
        # Before several engines existed, entries without ``engine`` were OpenFold3.
        if isinstance(value, list):
            return [{**item, "engine": "openfold3"} if isinstance(item, dict) and "engine" not in item else item
                    for item in value]
        return value

    @model_validator(mode="after")
    def _validate(self) -> PredictConfig:
        # Workers start in the run directory; inputs must not depend on the cwd.
        self.ligands_path = Path(self.ligands_path).expanduser().resolve()
        if self.msa_manifest_path is not None:
            self.msa_manifest_path = Path(self.msa_manifest_path).expanduser().resolve()
        if self.environment_cache_dir is not None:
            self.environment_cache_dir = node_local_path(self.environment_cache_dir)
        chain_ids = [chain_id for chain in self.protein_chains for chain_id in chain.chain_ids]
        if len(set(chain_ids)) != len(chain_ids):
            raise ValueError("Protein chain ids must be unique")
        sequences = [chain.sequence for chain in self.protein_chains]
        if len(set(sequences)) != len(sequences):
            # OpenFold3 shares one MSA among chains with identical sequences, so
            # separate entries could not keep separate alignments.
            raise ValueError(
                "Protein entries with identical sequences must be declared as one entry "
                "with several chain_ids (copies)"
            )
        heteromer = len(self.protein_chains) > 1
        for chain in self.protein_chains:
            if chain.paired_msa_path is not None and not heteromer:
                raise ValueError("paired_msa_path applies only to complexes with several entities")
        lengths = {chain_id: len(chain.sequence) for chain in self.protein_chains for chain_id in chain.chain_ids}
        for residue in self.pocket_residues:
            chain_id, position = parse_pocket_residue(residue)
            if chain_id not in lengths:
                raise ValueError(f"Pocket residue {residue!r} names an undeclared chain")
            if not 1 <= position <= lengths[chain_id]:
                raise ValueError(f"Pocket residue {residue!r} is outside the chain sequence")
        if len(set(self.pocket_residues)) != len(self.pocket_residues):
            raise ValueError("pocket_residues must be unique")
        engine_ids_listed = [engine.engine for engine in self.engines]
        if len(set(engine_ids_listed)) != len(engine_ids_listed):
            raise ValueError("Each engine may be listed once")
        if not self.enabled_engines():
            raise ValueError("At least one engine must be enabled")
        return self

    def enabled_engines(self) -> list[Any]:
        """Engine settings that run, in configuration order."""
        return [engine for engine in self.engines if engine.enabled]

    def ligand_chain_id(self) -> str:
        """First ligand chain id that does not collide with a protein chain."""
        used = {chain_id for chain in self.protein_chains for chain_id in chain.chain_ids}
        for candidate in LIGAND_CHAIN_CANDIDATES:
            if candidate not in used:
                return candidate
        raise ValueError("No free ligand chain id; rename protein chains")

    def pocket(self) -> tuple[tuple[str, int], ...]:
        """Parsed pocket residues."""
        return tuple(parse_pocket_residue(residue) for residue in self.pocket_residues)

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        """Editable example exposing every field."""
        example = super().example_dict()
        example.update(
            {
                "protein_chains": [
                    {
                        "chain_ids": ["A"],
                        "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ",
                        "unpaired_msa_path": "msas/receptor_A.a3m",
                        "paired_msa_path": None,
                        "templates": [
                            {
                                "path": "templates/receptor_xtal.cif",
                                "chain_id": "A",
                                "min_identity": 0.3,
                                "min_coverage": 0.2,
                                "force": False,
                                "force_threshold_angstrom": None,
                            }
                        ],
                    }
                ],
                "ligands_path": "ligands.sdf",
                "pocket_residues": ["A:12", "A:15"],
                "engines": [example_settings(engine_id) for engine_id in engine_ids()],
            }
        )
        return example


def parse_pocket_residue(value: str) -> tuple[str, int]:
    """Parse ``chain:position``."""
    chain_id, separator, position = value.partition(":")
    if not separator or not chain_id or not position.isdigit():
        raise ValueError(f"Pocket residue {value!r} must be 'chain:position'")
    return chain_id, int(position)
