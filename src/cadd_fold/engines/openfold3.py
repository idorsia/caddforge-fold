"""OpenFold3 / OpenBind-0 adapter.

Targets the ``run_openfold predict`` CLI of OpenFold3 0.5.1. All requests of one
job are written as queries of a single query JSON, so the model is loaded once.
MSAs are supplied as precomputed ColabFold-style files named ``colabfold_main``
(unpaired) and ``colabfold_paired`` (paired), which OpenFold3 0.5.1 selects by
default. The MSA server and template search are always disabled.

Reference: https://openfold-3.readthedocs.io/en/latest/input_format_reference.html
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from caddforge.core.env_cache import PackedEnvironment
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..msa import StagedMSA, stage_a3m
from .base import ComplexRequest, EngineError, RawPrediction

RANKING_METRIC = "sample_ranking_score"


class OpenFold3Settings(BaseModel):
    """OpenFold3 engine settings (OpenBind-0 parameters by default)."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["openfold3"] = "openfold3"
    env_pack_path: Path = Field(
        description="conda-pack archive of the OpenFold3 environment, with a `.sha256` sidecar.",
        examples=["/path/to/envs/cadd-fold-openfold3-0.5.1.tar.gz"],
    )
    checkpoint_path: Path = Field(
        description="Model parameters, for example of3-ob-2025-06-30-174k.pt (OpenBind-0).",
        examples=["/path/to/weights/of3-ob-2025-06-30-174k.pt"],
    )
    checkpoint_sha256: str | None = Field(
        default=None,
        description="Expected SHA-256 of the checkpoint; the computed digest is always recorded.",
    )
    seeds: list[int] = Field(
        default_factory=lambda: [42, 43],
        min_length=1,
        description="Model seeds; each seed runs the trunk once and yields diffusion_samples poses.",
    )
    diffusion_samples: int = Field(default=5, ge=1, description="Diffusion samples per seed.")
    use_pocket_constraint: bool = Field(
        default=True, description="Pass the configured pocket as an OpenFold3 pocket constraint."
    )
    pocket_max_distance_angstrom: float = Field(default=4.0, gt=0)
    low_memory: bool = Field(default=False, description="Apply OpenFold3's low_mem preset.")
    use_cuequivariance: bool = Field(
        default=False, description="Enable cuEquivariance triangle kernels (requires the extra)."
    )
    write_full_confidences: bool = Field(
        default=False, description="Also write per-atom pLDDT/PAE/PDE files (large)."
    )
    runner_overrides: dict[str, Any] = Field(
        default_factory=dict,
        description="Advanced: deep-merged into the generated runner.yml last.",
    )

    @field_validator("checkpoint_sha256")
    @classmethod
    def _digest(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip().lower()
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("checkpoint_sha256 must be a 64-character hexadecimal SHA-256")
        return value

    @field_validator("seeds")
    @classmethod
    def _unique_seeds(cls, value: list[int]) -> list[int]:
        if len(set(value)) != len(value):
            raise ValueError("seeds must be unique")
        return value

    @field_validator("runner_overrides")
    @classmethod
    def _owned_settings(cls, value: dict[str, Any]) -> dict[str, Any]:
        owned = {
            ("experiment_settings", "seeds"): "seeds",
            ("experiment_settings", "num_seeds"): "seeds",
            ("output_writer_settings", "structure_format"): "the adapter (mmCIF)",
        }
        for (section, key), owner in owned.items():
            if isinstance(value.get(section), dict) and key in value[section]:
                raise ValueError(f"runner_overrides must not set {section}.{key}; it is controlled by {owner}")
        return value

    @field_validator("env_pack_path", "checkpoint_path")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        return Path(value).expanduser().resolve()


def _deep_merge(target: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_merge(target[key], value)
        else:
            target[key] = copy.deepcopy(value)
    return target


class OpenFold3Engine:
    """Adapter for OpenFold3 0.5.1."""

    engine_id = "openfold3"
    supported_versions = frozenset({"0.5.1"})

    def __init__(self, settings: OpenFold3Settings, *, checkpoint_path: Path, checkpoint_sha256: str):
        """Bind settings to the verified, staged checkpoint the engine will read.

        Args:
            settings: Engine settings.
            checkpoint_path: Staged checkpoint whose digest was verified.
            checkpoint_sha256: Verified digest of ``checkpoint_path``.
        """
        self.settings = settings
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint_sha256 = checkpoint_sha256
        self.staged_msas: list[StagedMSA] = []
        self._staged_by_input: dict[tuple[str, Path, str | None], StagedMSA] = {}

    def version_command(self, environment: PackedEnvironment) -> list[str]:
        """Print the installed openfold3 distribution version."""
        return [
            str(environment.python),
            "-c",
            "import importlib.metadata as m; print(m.version('openfold3'))",
        ]

    def runner_settings(self) -> dict[str, Any]:
        """Generated runner.yml content."""
        presets = ["predict", *(["low_mem"] if self.settings.low_memory else [])]
        runner: dict[str, Any] = {
            "experiment_settings": {"seeds": list(self.settings.seeds)},
            "model_update": {"presets": presets},
            "output_writer_settings": {
                "structure_format": "cif",
                "write_full_confidence_scores": self.settings.write_full_confidences,
            },
        }
        if self.settings.use_cuequivariance:
            runner["model_update"]["custom"] = {
                "settings": {"memory": {"eval": {"use_cueq_triangle_kernels": True}}}
            }
        return _deep_merge(runner, self.settings.runner_overrides)

    def _stage(self, source: Path, expected: str | None, root: Path, role: str, name: str) -> Path:
        """Stage one alignment under its own role and source-content identity."""
        key = (role, Path(source), expected)
        if key in self._staged_by_input:
            return self._staged_by_input[key].destination
        digest = expected or hashlib.sha256(Path(source).read_bytes()).hexdigest()
        staged = stage_a3m(source, root / role / digest[:16] / name, expected_sha256=digest)
        self._staged_by_input[key] = staged
        self.staged_msas.append(staged)
        return staged.destination

    def write_inputs(self, requests: list[ComplexRequest], directory: Path) -> Path:
        """Write query JSON, runner.yml and engine-named MSA files.

        Each chain entry references the staged copy of its own alignment, keyed by
        role and source digest, never by sequence.
        """
        directory.mkdir(parents=True, exist_ok=True)
        msa_root = directory / "msas"
        queries: dict[str, Any] = {}
        for request in requests:
            chains: list[dict[str, Any]] = []
            for chain in request.chains:
                entry: dict[str, Any] = {
                    "molecule_type": "protein",
                    "chain_ids": list(chain.chain_ids) if len(chain.chain_ids) > 1 else chain.chain_ids[0],
                    "sequence": chain.sequence,
                }
                if request.use_msas and chain.unpaired_msa is not None:
                    entry["main_msa_file_paths"] = str(
                        self._stage(chain.unpaired_msa, chain.unpaired_msa_sha256, msa_root, "unpaired", "colabfold_main.a3m")
                    )
                if request.use_msas and chain.paired_msa is not None:
                    entry["paired_msa_file_paths"] = str(
                        self._stage(chain.paired_msa, chain.paired_msa_sha256, msa_root, "paired", "colabfold_paired.a3m")
                    )
                chains.append(entry)
            chains.append(
                {
                    "molecule_type": "ligand",
                    "chain_ids": request.ligand_chain,
                    "smiles": request.microstate.smiles,
                    "ligand_name": "LIG",
                }
            )
            query: dict[str, Any] = {"chains": chains, "use_msas": request.use_msas}
            if request.pocket and self.settings.use_pocket_constraint:
                query["pocket_constraint"] = {
                    "ligand_chain_id": request.ligand_chain,
                    "pocket_residues": [[chain_id, position] for chain_id, position in request.pocket],
                    "max_distance": self.settings.pocket_max_distance_angstrom,
                }
            queries[request.query_id] = query
        query_json = directory / "query.json"
        query_json.write_text(json.dumps({"queries": queries}, indent=2), encoding="utf-8")
        (directory / "runner.yml").write_text(
            yaml.safe_dump(self.runner_settings(), sort_keys=False), encoding="utf-8"
        )
        return query_json

    def command(self, environment: PackedEnvironment, inputs: Path, output_dir: Path) -> list[str]:
        """One ``run_openfold predict`` invocation for all queries."""
        executable = environment.bin_dir / "run_openfold"
        if not executable.exists():
            raise EngineError(f"OpenFold3 environment {environment.pack_path} has no run_openfold")
        return [
            str(executable),
            "predict",
            "--query_json",
            str(inputs),
            "--inference_ckpt_path",
            str(self.checkpoint_path),
            "--num_diffusion_samples",
            str(self.settings.diffusion_samples),
            "--runner_yaml",
            str(inputs.parent / "runner.yml"),
            "--use_msa_server",
            "false",
            "--use_templates",
            "false",
            "--cluster_environment",
            "local",
            "--output_dir",
            str(output_dir),
        ]

    def environment_variables(self, work_dir: Path) -> dict[str, str]:
        """Private parameter cache so no user-level runner.yml or download is used."""
        cache = work_dir / "openfold_cache"
        cache.mkdir(parents=True, exist_ok=True)
        return {"OPENFOLD_CACHE": str(cache)}

    def parse(self, output_dir: Path, requests: list[ComplexRequest]) -> list[RawPrediction]:
        """Collect ``<query>/seed_<seed>/<query>_seed_<seed>_sample_<n>_model.cif`` files."""
        predictions: list[RawPrediction] = []
        for request in requests:
            for seed in self.settings.seeds:
                directory = output_dir / request.query_id / f"seed_{seed}"
                for sample in range(1, self.settings.diffusion_samples + 1):
                    prefix = directory / f"{request.query_id}_seed_{seed}_sample_{sample}"
                    structure = Path(f"{prefix}_model.cif")
                    if not structure.is_file():
                        continue
                    confidence_path = Path(f"{prefix}_confidences_aggregated.json")
                    confidence: dict[str, Any] = {}
                    if confidence_path.is_file():
                        try:
                            confidence = json.loads(confidence_path.read_text(encoding="utf-8"))
                        except (OSError, ValueError) as error:
                            confidence = {"unreadable": f"{type(error).__name__}: {error}"}
                    score = confidence.get(RANKING_METRIC)
                    if not isinstance(score, (int, float)):
                        score = None
                    predictions.append(
                        RawPrediction(
                            query_id=request.query_id,
                            seed=seed,
                            sample=sample,
                            structure_path=structure,
                            confidence=confidence,
                            ranking_metric=RANKING_METRIC if score is not None else None,
                            ranking_score=float(score) if score is not None else None,
                        )
                    )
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
        """Settings, checkpoint and staged-alignment identities used for the predictions."""
        return {
            "engine": self.engine_id,
            "checkpoint_path": str(self.settings.checkpoint_path),
            "checkpoint_staged_path": str(self.checkpoint_path),
            "checkpoint_sha256": self.checkpoint_sha256,
            "seeds": list(self.settings.seeds),
            "diffusion_samples": self.settings.diffusion_samples,
            "runner": self.runner_settings(),
            "staged_msas": [
                {
                    "source": str(item.source),
                    "source_sha256": item.source_sha256,
                    "staged": str(item.destination.name),
                    "staged_sha256": item.staged_sha256,
                    "role": item.destination.parent.parent.name,
                }
                for item in self.staged_msas
            ],
        }
