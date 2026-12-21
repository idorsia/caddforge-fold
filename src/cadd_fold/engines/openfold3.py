"""OpenFold3 / OpenBind-0 adapter.

Targets the ``run_openfold predict`` CLI of OpenFold3 0.5.1. All requests of one
job are written as queries of a single query JSON, and all seeds run in the same
process, so the model is loaded once. MSAs are supplied as precomputed
ColabFold-style files named ``colabfold_main`` (unpaired) and
``colabfold_paired`` (paired), which OpenFold3 0.5.1 selects by default. The
MSA server and template search are always disabled. User templates are passed
per chain as CIF-direct templates (``template_cif_paths``) read from the staged
template directory; fetching from the PDB is disabled.

Reference: https://openfold-3.readthedocs.io/en/latest/input_format_reference.html
"""

from __future__ import annotations

import copy
import json
import zipfile
from pathlib import Path
from typing import Any, Literal

import yaml
from caddforge.core.env_cache import PackedEnvironment
from pydantic import Field, field_validator

from ..templates import PreparedTemplate
from .base import (
    BaseEngine,
    ComplexRequest,
    EngineAsset,
    EngineCapabilities,
    EngineInvocation,
    RawPrediction,
    ranked_prediction,
    read_confidence,
)
from .settings import EngineSettingsBase

RANKING_METRIC = "sample_ranking_score"
TEMPLATE_DIRECTORY = "templates"
TEMPLATE_PREPROCESSING_DIRECTORY = "template_preprocessing"
#: Template preprocessor settings the adapter owns: user templates are read from the
#: staged directory, never fetched, and are already filtered by the configured thresholds.
TEMPLATE_OWNED_SETTINGS = (
    "structure_directory", "structure_file_format", "fetch_missing_structures", "output_directory",
    "cif_direct_min_score", "create_logs", "mode",
)


class OpenFold3Settings(EngineSettingsBase):
    """OpenFold3 engine settings (OpenBind-0 parameters by default)."""

    engine: Literal["openfold3"] = "openfold3"
    checkpoint_path: Path | None = Field(
        default=None,
        description="Model parameters, for example of3-ob-2025-06-30-174k.pt (OpenBind-0).",
        examples=["/path/to/weights/of3-ob-2025-06-30-174k.pt"],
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

    @field_validator("runner_overrides")
    @classmethod
    def _owned_settings(cls, value: dict[str, Any]) -> dict[str, Any]:
        owned = {
            ("experiment_settings", "seeds"): "seeds",
            ("experiment_settings", "num_seeds"): "seeds",
            ("experiment_settings", "use_templates"): "the configured protein_chains[].templates",
            ("output_writer_settings", "structure_format"): "the adapter (mmCIF)",
            **{("template_preprocessor_settings", key): "the adapter (offline user templates)"
               for key in TEMPLATE_OWNED_SETTINGS},
        }
        for (section, key), owner in owned.items():
            if isinstance(value.get(section), dict) and key in value[section]:
                raise ValueError(f"runner_overrides must not set {section}.{key}; it is controlled by {owner}")
        return value

    def samples_per_seed(self) -> int:
        """Diffusion samples per seed."""
        return self.diffusion_samples

    def assets(self) -> tuple[EngineAsset, ...]:
        """The checkpoint."""
        assert self.checkpoint_path is not None
        return (EngineAsset("checkpoint", self.checkpoint_path, self.checkpoint_sha256),)


def _deep_merge(target: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_merge(target[key], value)
        else:
            target[key] = copy.deepcopy(value)
    return target


class OpenFold3Engine(BaseEngine):
    """Adapter for OpenFold3 0.5.1."""

    engine_id = "openfold3"
    distribution = "openfold3"
    supported_versions = frozenset({"0.5.1"})

    def __init__(self, settings: OpenFold3Settings, assets: dict[str, Path], digests: dict[str, str]):
        """Bind settings to the verified, staged checkpoint the engine will read.

        Args:
            settings: Engine settings.
            assets: Verified asset paths (``checkpoint``).
            digests: Verified asset digests.
        """
        super().__init__(assets, digests)
        self.settings = settings
        self.template_directory: Path | None = None

    @property
    def checkpoint_path(self) -> Path:
        """Staged checkpoint."""
        return self.assets["checkpoint"]

    def capabilities(self) -> EngineCapabilities:
        """Pocket constraints, precomputed paired MSAs and CIF templates; all seeds in one process."""
        return EngineCapabilities(pocket_constraint=True, paired_msa=True, seeds_per_invocation=None,
                                  templates=True, template_variant="aligned")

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
        if self.template_directory is not None:
            # CIF-direct templates: read by file stem from the staged directory and never
            # fetched from the PDB. Thresholds were applied when templates were prepared.
            runner["template_preprocessor_settings"] = {
                "structure_directory": str(self.template_directory),
                "structure_file_format": "cif",
                "fetch_missing_structures": False,
                "output_directory": str(self.template_directory.parent.parent / TEMPLATE_PREPROCESSING_DIRECTORY),
                "cif_direct_min_score": 0.0,
                "create_logs": True,
            }
        return _deep_merge(runner, self.settings.runner_overrides)

    def template_stage_name(self, template: PreparedTemplate) -> str:
        """Underscore-free stem: OpenFold3 template entry ids are ``<stem>_<chain>``.

        OpenFold3's template parser splits every entry id on ``_`` into exactly two
        parts, so a staged stem must not contain underscores (the normalized names
        ``template_<key>_<variant>.cif`` would). The normalized file's parent
        directory carries the collision-free template/chain content key.
        """
        return f"{template.files[self.capabilities().template_variant].parent.name}.cif"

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
                        self.stage_alignment(chain.unpaired_msa, chain.unpaired_msa_sha256, msa_root, "unpaired",
                                             "colabfold_main.a3m")
                    )
                if request.use_msas and chain.paired_msa is not None:
                    entry["paired_msa_file_paths"] = str(
                        self.stage_alignment(chain.paired_msa, chain.paired_msa_sha256, msa_root, "paired",
                                             "colabfold_paired.a3m")
                    )
                if chain.templates:
                    self.template_directory = directory / TEMPLATE_DIRECTORY
                    if any(template.force for template in chain.templates):
                        self.note_unsupported("template force: OpenFold3 has no template steering potential")
                    entry["template_cif_paths"] = [
                        str(self.stage_template(template, self.template_directory)) for template in chain.templates
                    ]
                    entry["template_cif_chain_ids"] = [template.query_chain_id for template in chain.templates]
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
        """One ``run_openfold predict`` invocation for all queries and seeds."""
        return [
            str(self.executable(environment, "run_openfold")),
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
            "true" if self.template_directory is not None else "false",
            "--cluster_environment",
            "local",
            "--output_dir",
            str(output_dir),
        ]

    def invocations(self, environment: PackedEnvironment, inputs: Path, output_dir: Path) -> list[EngineInvocation]:
        """A single process (one model load) for every seed."""
        return [EngineInvocation("", self.command(environment, inputs, output_dir), output_dir,
                                 {"seeds": list(self.settings.seeds)})]

    def environment_variables(self, work_dir: Path) -> dict[str, str]:
        """Private parameter cache so no user-level runner.yml or download is used."""
        cache = work_dir / "openfold_cache"
        cache.mkdir(parents=True, exist_ok=True)
        return {"OPENFOLD_CACHE": str(cache)}

    def parse(self, output_dir: Path, requests: list[ComplexRequest]) -> list[RawPrediction]:
        """Collect ``<query>/seed_<seed>/<query>_seed_<seed>_sample_<n>_model.cif`` files.

        Templates OpenFold3 skipped (it only logs that) are reported as unsupported inputs.
        """
        usage = self.template_usage()
        if usage["status"] == "incomplete":
            for stem in usage["not_selected"]:
                self.note_unsupported(f"template {stem}: not selected by OpenFold3's template preprocessor")
        elif usage["status"] == "unverified":
            self.note_unsupported(f"template use not verifiable: {usage['reason']}")
        predictions: list[RawPrediction] = []
        for request in requests:
            for seed in self.settings.seeds:
                directory = output_dir / request.query_id / f"seed_{seed}"
                for sample in range(1, self.settings.diffusion_samples + 1):
                    prefix = directory / f"{request.query_id}_seed_{seed}_sample_{sample}"
                    structure = Path(f"{prefix}_model.cif")
                    if not structure.is_file():
                        continue
                    confidence = read_confidence(Path(f"{prefix}_confidences_aggregated.json"))
                    predictions.append(ranked_prediction(request.query_id, seed, sample, structure, confidence,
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
        """Settings, checkpoint and staged-alignment identities used for the predictions."""
        return {
            "engine": self.engine_id,
            "checkpoint_path": str(self.settings.checkpoint_path),
            "checkpoint_staged_path": str(self.checkpoint_path),
            "checkpoint_sha256": self.digests["checkpoint"],
            "assets": self.asset_provenance(),
            "seeds": list(self.settings.seeds),
            "diffusion_samples": self.settings.diffusion_samples,
            "sample_meaning": "generation index within the seed",
            "capabilities": vars(self.capabilities()),
            "unsupported_inputs": list(self.unsupported_inputs),
            "runner": self.runner_settings(),
            "staged_msas": self.staged_msa_provenance(),
            "templates": list(self.staged_templates),
            "template_usage": self.template_usage(),
        }

    def template_usage(self) -> dict[str, Any]:
        """Which staged templates OpenFold3's template preprocessor selected.

        The preprocessor stores one npz per query sequence whose keys are the
        selected entry ids (``<stem>_<chain>``); they are the durable evidence that
        a template conditioned the prediction. The worker logs corroborate and
        explain rejections but may be empty, so they are only fallback evidence.
        """
        if self.template_directory is None:
            return {"status": "no_templates"}
        preprocessing = self.template_directory.parent.parent / TEMPLATE_PREPROCESSING_DIRECTORY
        staged = sorted({record["staged"].rsplit(".", 1)[0] for record in self.staged_templates})
        logs = preprocessing / "template_logs"
        text = ""
        if logs.is_dir():
            text = "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in sorted(logs.glob("*.log")))
        messages = [line.strip() for line in text.splitlines()
                    if "Failed to process CIF file" in line or "does not pass" in line or "is missing" in line]
        entry_ids = _template_cache_entry_ids(preprocessing / "template_cache")
        if entry_ids is not None:
            selected = [stem for stem in staged if any(entry.startswith(f"{stem}_") for entry in entry_ids)]
            evidence = "template_cache"
        elif text:
            selected = [stem for stem in staged if f"from {stem} " in text]
            evidence = "logs"
        else:
            return {"status": "unverified", "reason": f"no template cache or logs in {preprocessing}"}
        return {"status": "verified" if len(selected) == len(staged) else "incomplete",
                "selected": selected, "not_selected": sorted(set(staged) - set(selected)),
                "evidence": evidence, "messages": messages[:20]}


def _template_cache_entry_ids(cache_directory: Path) -> list[str] | None:
    """Selected template entry ids (``<stem>_<chain>``) from the preprocessor's npz cache.

    An npz is a zip archive whose members are ``<entry id>.npy`` arrays, so the keys
    are read without loading (and unpickling) any array.

    Args:
        cache_directory: The preprocessor's ``template_cache`` directory.

    Returns:
        list[str] | None: Sorted entry ids, or None when no readable cache exists.
    """
    if not cache_directory.is_dir():
        return None
    entry_ids: set[str] = set()
    found = False
    for cache in sorted(cache_directory.glob("*.npz")):
        try:
            with zipfile.ZipFile(cache) as archive:
                entry_ids.update(name[: -len(".npy")] for name in archive.namelist() if name.endswith(".npy"))
            found = True
        except (OSError, zipfile.BadZipFile, ValueError):
            continue
    return sorted(entry_ids) if found else None
