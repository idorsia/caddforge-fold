"""Boltz-2 adapter (boltz-community 2.15.2).

Targets ``boltz predict`` of the community-maintained Boltz fork. Every request
becomes one YAML input in a shared directory, so one process predicts all
complexes of a job. Boltz accepts one ``--seed`` per process, so each configured
seed is one invocation.

MSA reuse: single-entity receptors receive the cached ColabFold unpaired A3M
directly. Heteromers receive Boltz's CSV MSA format built from the cached paired
and unpaired A3Ms exactly as Boltz builds it from the ColabFold server itself:
paired rows first, keyed by row index so rows pair across chains, then unpaired
rows with key ``-1``. Boltz never contacts an MSA server here.

Offline execution: Boltz checks a cache directory for its CCD molecule library
(``mols``), the structure checkpoint and the affinity checkpoint before every
run and downloads missing files. The adapter assembles a private cache from the
verified, staged assets, so nothing is downloaded. The affinity checkpoint is
required by that check but is not loaded, because no affinity is requested.

Samples: Boltz writes the samples of a seed ordered by its ``confidence_score``,
so ``sample`` is the one-based confidence rank within the seed, not the
generation order.

References: https://github.com/Novel-Therapeutics/boltz-community
(``docs/prediction.md``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from caddforge.core.env_cache import PackedEnvironment
from pydantic import Field, field_validator, model_validator

from ..msa import read_a3m_records
from ..runtime import extract_verified_archive
from .base import (
    BaseEngine,
    ComplexRequest,
    EngineAsset,
    EngineCapabilities,
    EngineError,
    EngineInvocation,
    RawPrediction,
    ranked_prediction,
    read_confidence,
)
from .settings import EngineSettingsBase, normalize_sha256, reject_owned_options

RANKING_METRIC = "confidence_score"
#: Boltz's own limits for MSAs built from the ColabFold server (boltz.data.const).
MAX_PAIRED_ROWS = 8192
MAX_MSA_ROWS = 16384
INPUTS_DIRECTORY = "inputs"
TEMPLATE_DIRECTORY = "templates"
_OWNED_OPTIONS = {
    "--out_dir": "the adapter",
    "--cache": "the adapter (verified assets)",
    "--checkpoint": "checkpoint_path",
    "--affinity_checkpoint": "affinity_checkpoint_path",
    "--seed": "seeds",
    "--diffusion_samples": "diffusion_samples",
    "--recycling_steps": "recycling_steps",
    "--sampling_steps": "sampling_steps",
    "--step_scale": "step_scale",
    "--output_format": "the adapter (mmCIF)",
    "--use_msa_server": "fold/colabfold-search (MSAs are always precomputed)",
    "--msa_server_url": "fold/colabfold-search (MSAs are always precomputed)",
    "--use_potentials": "use_potentials",
    "--no_kernels": "use_kernels",
    "--max_msa_seqs": "max_msa_seqs",
    "--override": "the adapter",
    "--devices": "the adapter (one GPU per job)",
    "--accelerator": "accelerator",
}


class BoltzSettings(EngineSettingsBase):
    """Boltz-2 engine settings (boltz-community)."""

    engine: Literal["boltz"] = "boltz"
    checkpoint_path: Path | None = Field(
        default=None,
        description="Boltz-2 structure/confidence parameters (boltz2_conf.ckpt).",
        examples=["/path/to/weights/boltz2/boltz2_conf.ckpt"],
    )
    mols_archive_path: Path | None = Field(
        default=None,
        description=(
            "Boltz-2 CCD molecule library archive (mols.tar); unpacked once per node into the "
            "environment cache. Required when the engine is enabled."
        ),
        examples=["/path/to/weights/boltz2/mols.tar"],
    )
    mols_archive_sha256: str | None = Field(default=None, description="Expected SHA-256 of mols.tar.")
    affinity_checkpoint_path: Path | None = Field(
        default=None,
        description=(
            "Boltz-2 affinity parameters (boltz2_aff.ckpt). Boltz requires the file to be present "
            "before every run; it is not loaded because no affinity is predicted. Required when the "
            "engine is enabled."
        ),
        examples=["/path/to/weights/boltz2/boltz2_aff.ckpt"],
    )
    affinity_checkpoint_sha256: str | None = Field(
        default=None, description="Expected SHA-256 of boltz2_aff.ckpt."
    )
    diffusion_samples: int = Field(default=5, ge=1, description="Diffusion samples per seed.")
    recycling_steps: int = Field(default=3, ge=0, description="Trunk recycling steps (Boltz default 3).")
    sampling_steps: int = Field(default=200, ge=1, description="Diffusion sampling steps (Boltz default 200).")
    step_scale: float | None = Field(
        default=None,
        gt=0,
        description="Diffusion step scale; lower values increase sample diversity. Unset: Boltz-2 default (1.5).",
    )
    use_potentials: bool = Field(
        default=True,
        description=(
            "Inference-time steering potentials. Boltz enforces ligand stereocentres only with "
            "potentials; without them upstream reports most samples of chiral ligands with wrong "
            "stereochemistry (fatal in fold QC). About 2.4-3x slower."
        ),
    )
    use_pocket_constraint: bool = Field(
        default=True, description="Pass the configured pocket as a Boltz pocket constraint."
    )
    pocket_max_distance_angstrom: float = Field(
        default=6.0, ge=4.0, le=20.0, description="Pocket contact distance (Boltz supports 4-20 Å; default 6)."
    )
    pocket_force: bool = Field(
        default=False, description="Enforce the pocket constraint with a steering potential."
    )
    use_kernels: bool = Field(
        default=True, description="cuEquivariance triangle kernels; false passes --no_kernels."
    )
    max_msa_seqs: int = Field(default=8192, ge=1, description="Maximum MSA rows Boltz uses (Boltz default 8192).")
    accelerator: Literal["gpu", "cpu"] = Field(default="gpu", description="Boltz accelerator.")
    write_full_confidences: bool = Field(
        default=False, description="Also write full PAE/PDE matrices (large)."
    )
    extra_args: list[str] = Field(
        default_factory=list,
        description="Advanced: additional `boltz predict` options appended last (owned options rejected).",
    )

    @field_validator("mols_archive_sha256", "affinity_checkpoint_sha256")
    @classmethod
    def _asset_digest(cls, value: str | None) -> str | None:
        return normalize_sha256(value)

    @field_validator("mols_archive_path", "affinity_checkpoint_path")
    @classmethod
    def _asset_absolute(cls, value: Path | None) -> Path | None:
        return None if value is None else Path(value).expanduser().resolve()

    @field_validator("extra_args")
    @classmethod
    def _owned(cls, value: list[str]) -> list[str]:
        return reject_owned_options(value, _OWNED_OPTIONS)

    @model_validator(mode="after")
    def _assets_when_enabled(self) -> BoltzSettings:
        if self.enabled:
            for name in ("mols_archive_path", "affinity_checkpoint_path"):
                if getattr(self, name) is None:
                    raise ValueError(
                        f"engine boltz: {name} is required when the engine is enabled "
                        f"(provision boltz2_weights with `caddforge run fold databases`), or set enabled: false"
                    )
        return self

    def samples_per_seed(self) -> int:
        """Diffusion samples per seed."""
        return self.diffusion_samples

    def assets(self) -> tuple[EngineAsset, ...]:
        """Structure checkpoint, CCD molecule library and the (unloaded) affinity checkpoint."""
        assert self.checkpoint_path and self.mols_archive_path and self.affinity_checkpoint_path
        return (
            EngineAsset("checkpoint", self.checkpoint_path, self.checkpoint_sha256),
            EngineAsset("mols_archive", self.mols_archive_path, self.mols_archive_sha256),
            EngineAsset("affinity_checkpoint", self.affinity_checkpoint_path, self.affinity_checkpoint_sha256,
                        consumed=False),
        )


class BoltzEngine(BaseEngine):
    """Adapter for boltz-community 2.15.2 (Boltz-2)."""

    engine_id = "boltz"
    distribution = "boltz-community"
    supported_versions = frozenset({"2.15.2"})

    def __init__(self, settings: BoltzSettings, assets: dict[str, Path], digests: dict[str, str]):
        """Bind settings to verified assets.

        Args:
            settings: Engine settings.
            assets: Verified asset paths (``checkpoint``, ``mols_archive``, ``affinity_checkpoint``).
            digests: Verified asset digests.
        """
        super().__init__(assets, digests)
        self.settings = settings
        self.cache_dir: Path | None = None

    def capabilities(self) -> EngineCapabilities:
        """Pocket constraints and explicitly paired MSAs (CSV); one seed per process."""
        return EngineCapabilities(pocket_constraint=True, paired_msa=True, seeds_per_invocation=1,
                                  templates=True, template_variant="aligned")

    # ------------------------------------------------------------------ assets
    def prepare(self, work_dir: Path, cache_root: Path) -> None:
        """Assemble Boltz's private cache from the verified assets (no downloads)."""
        extracted = extract_verified_archive(self.assets["mols_archive"], self.digests["mols_archive"], cache_root)
        mols = extracted / "mols" if (extracted / "mols").is_dir() else extracted
        cache = work_dir / "boltz_cache"
        cache.mkdir(parents=True, exist_ok=True)
        for name, target in (
            ("mols", mols),
            ("boltz2_conf.ckpt", self.assets["checkpoint"]),
            ("boltz2_aff.ckpt", self.assets["affinity_checkpoint"]),
        ):
            link = cache / name
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(target, link)
        self.cache_dir = cache

    # ------------------------------------------------------------------ inputs
    def _csv_msas(self, request: ComplexRequest, root: Path) -> dict[int, Path]:
        """Boltz CSV alignments for a heteromer, one per entity (index in ``request.chains``)."""
        if any(chain.unpaired_msa is None for chain in request.chains):
            self.note_unsupported(
                "cross-chain MSA pairing: an entity has no unpaired MSA; available alignments are used unpaired"
            )
            return {}
        if any(chain.paired_msa is None for chain in request.chains):
            raise EngineError("Paired MSAs must cover every entity of a heteromer or none")
        paired: dict[int, list[str]] = {}
        unpaired: dict[int, list[str]] = {}
        sources: dict[int, dict[str, str | None]] = {}
        for index, chain in enumerate(request.chains):
            assert chain.unpaired_msa is not None and chain.paired_msa is not None
            staged = self.stage_alignment(chain.unpaired_msa, chain.unpaired_msa_sha256, root, "unpaired",
                                          "unpaired.a3m")
            unpaired[index] = [sequence for _, sequence in read_a3m_records(staged)]
            staged_paired = self.stage_alignment(chain.paired_msa, chain.paired_msa_sha256, root, "paired",
                                                 "paired.a3m")
            paired[index] = [sequence for _, sequence in read_a3m_records(staged_paired)]
            sources[index] = {"unpaired_sha256": chain.unpaired_msa_sha256, "paired_sha256": chain.paired_msa_sha256}
        if len({len(rows) for rows in paired.values()}) > 1:
            raise EngineError(
                "Paired MSAs of the entities have different row counts; rows would pair the wrong partners"
            )
        written: dict[int, Path] = {}
        for index in range(len(request.chains)):
            rows = paired.get(index, [])[:MAX_PAIRED_ROWS]
            keys = [row for row, sequence in enumerate(rows) if sequence != "-" * len(sequence)]
            kept = [sequence for sequence in rows if sequence != "-" * len(sequence)]
            others = unpaired[index][: MAX_MSA_ROWS - len(kept)]
            if kept:
                others = others[1:]  # the query is the first paired row
            lines = ["key,sequence", *(f"{key},{sequence}" for key, sequence in zip(keys, kept)),
                     *(f"-1,{sequence}" for sequence in others)]
            data = ("\n".join(lines) + "\n").encode("ascii")
            written[index] = self.write_derived_msa(
                root, f"entity{index}.csv", data,
                {"format": "boltz_csv", "paired_rows": len(kept), "unpaired_rows": len(others), **sources[index]},
            )
        return written

    def write_inputs(self, requests: list[ComplexRequest], directory: Path) -> Path:
        """One Boltz YAML per request in ``<directory>/inputs``; returns that directory."""
        inputs = directory / INPUTS_DIRECTORY
        inputs.mkdir(parents=True, exist_ok=True)
        msa_root = directory / "msas"
        for request in requests:
            heteromer = len(request.chains) > 1
            csv = self._csv_msas(request, msa_root) if request.use_msas and heteromer and any(
                chain.paired_msa is not None for chain in request.chains) else {}
            sequences: list[dict[str, Any]] = []
            for index, chain in enumerate(request.chains):
                if not request.use_msas or chain.unpaired_msa is None:
                    msa: str = "empty"  # explicit single-sequence mode for this entity
                elif index in csv:
                    msa = str(csv[index])
                else:
                    msa = str(self.stage_alignment(chain.unpaired_msa, chain.unpaired_msa_sha256, msa_root,
                                                   "unpaired", "unpaired.a3m"))
                ids: Any = list(chain.chain_ids) if len(chain.chain_ids) > 1 else chain.chain_ids[0]
                sequences.append({"protein": {"id": ids, "sequence": chain.sequence, "msa": msa}})
            sequences.append({"ligand": {"id": request.ligand_chain, "smiles": request.microstate.smiles}})
            document: dict[str, Any] = {"version": 1, "sequences": sequences}
            templates = self._templates(request, directory / TEMPLATE_DIRECTORY)
            if templates:
                document["templates"] = templates
            if request.pocket and self.settings.use_pocket_constraint:
                document["constraints"] = [
                    {
                        "pocket": {
                            "binder": request.ligand_chain,
                            "contacts": [[chain_id, position] for chain_id, position in request.pocket],
                            "max_distance": self.settings.pocket_max_distance_angstrom,
                            "force": self.settings.pocket_force,
                        }
                    }
                ]
            (inputs / f"{request.query_id}.yaml").write_text(yaml.safe_dump(document, sort_keys=False),
                                                              encoding="utf-8")
        return inputs

    def _templates(self, request: ComplexRequest, root: Path) -> list[dict[str, Any]]:
        """Boltz-2 ``templates`` entries: each normalized template bound to every copy of its entity."""
        entries: list[dict[str, Any]] = []
        for chain in request.chains:
            for template in chain.templates:
                entry: dict[str, Any] = {
                    "cif": str(self.stage_template(template, root)),
                    # Explicit matching: every copy is templated by the normalized chain.
                    "chain_id": list(chain.chain_ids),
                    "template_id": [template.query_chain_id] * len(chain.chain_ids),
                }
                if template.force:
                    entry["force"] = True
                    entry["threshold"] = template.force_threshold_angstrom
                entries.append(entry)
        return entries
    def invocations(self, environment: PackedEnvironment, inputs: Path, output_dir: Path) -> list[EngineInvocation]:
        """One ``boltz predict`` process per seed over all inputs."""
        if self.cache_dir is None:
            raise EngineError("Boltz cache not prepared; call prepare() first")
        executable = self.executable(environment, "boltz")
        settings = self.settings
        result = []
        for seed in settings.seeds:
            out = output_dir / f"seed-{seed}"
            command = [
                str(executable), "predict", str(inputs),
                "--out_dir", str(out),
                "--cache", str(self.cache_dir),
                "--checkpoint", str(self.assets["checkpoint"]),
                "--seed", str(seed),
                "--diffusion_samples", str(settings.diffusion_samples),
                "--recycling_steps", str(settings.recycling_steps),
                "--sampling_steps", str(settings.sampling_steps),
                "--max_msa_seqs", str(settings.max_msa_seqs),
                "--output_format", "mmcif",
                "--accelerator", settings.accelerator,
                "--devices", "1",
                "--override",
            ]
            if settings.step_scale is not None:
                command += ["--step_scale", str(settings.step_scale)]
            if settings.use_potentials:
                command.append("--use_potentials")
            if not settings.use_kernels:
                command.append("--no_kernels")
            if not settings.write_full_confidences:
                command += ["--no_write_full_pae", "--no_write_full_pde"]
            command += list(settings.extra_args)
            result.append(EngineInvocation(f"seed-{seed}", command, out, {"seed": seed}))
        return result

    def environment_variables(self, work_dir: Path) -> dict[str, str]:
        """Point Boltz's cache at the verified private cache."""
        return {"BOLTZ_CACHE": str(self.cache_dir or work_dir / "boltz_cache")}

    def parse(self, output_dir: Path, requests: list[ComplexRequest]) -> list[RawPrediction]:
        """Collect ``seed-<s>/boltz_results_inputs/predictions/<q>/<q>_model_<rank>.cif``."""
        predictions: list[RawPrediction] = []
        for seed in self.settings.seeds:
            root = output_dir / f"seed-{seed}" / f"boltz_results_{INPUTS_DIRECTORY}" / "predictions"
            for request in requests:
                directory = root / request.query_id
                for rank in range(self.settings.diffusion_samples):
                    structure = directory / f"{request.query_id}_model_{rank}.cif"
                    if not structure.is_file():
                        continue
                    confidence = read_confidence(directory / f"confidence_{request.query_id}_model_{rank}.json")
                    predictions.append(ranked_prediction(request.query_id, seed, rank + 1, structure, confidence,
                                                         RANKING_METRIC))
        return predictions

    def expected_members(self, requests: list[ComplexRequest]) -> set[tuple[str, int, int]]:
        """Every (query id, seed, sample) the settings require."""
        return {
            (request.query_id, seed, sample)
            for request in requests
            for seed in self.settings.seeds
            for sample in range(1, self.settings.diffusion_samples + 1)
        }

    def provenance(self) -> dict[str, Any]:
        """Settings, asset and alignment identities used for the predictions."""
        settings = self.settings
        return {
            "engine": self.engine_id,
            "model": "Boltz-2",
            "checkpoint_sha256": self.digests["checkpoint"],
            "assets": self.asset_provenance(),
            "seeds": list(settings.seeds),
            "diffusion_samples": settings.diffusion_samples,
            "sample_meaning": "one-based confidence_score rank within the seed",
            "recycling_steps": settings.recycling_steps,
            "sampling_steps": settings.sampling_steps,
            "step_scale": settings.step_scale,
            "use_potentials": settings.use_potentials,
            "use_kernels": settings.use_kernels,
            "pocket": {
                "used": settings.use_pocket_constraint,
                "max_distance_angstrom": settings.pocket_max_distance_angstrom,
                "force": settings.pocket_force,
            },
            "affinity_predicted": False,
            "capabilities": vars(self.capabilities()),
            "unsupported_inputs": list(self.unsupported_inputs),
            "staged_msas": self.staged_msa_provenance(),
            "derived_msas": list(self.derived_msas),
            "templates": list(self.staged_templates),
            "extra_args": list(settings.extra_args),
        }
