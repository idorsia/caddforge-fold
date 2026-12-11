"""Validated configuration for ``fold/cofoldia``.

Top-level :class:`~caddforge.config.BaseConfig` compute fields are the defaults for
scientific workers. Every scheduling phase has a ``compute`` block: partition, time,
account and environment settings inherit from the top level when unset;
``sbatch_options`` never inherit, so each phase declares its own (for example the
GPU request of the prediction phase). The coordinator itself always runs locally
(``orchestration.backend: local``).

Tool settings blocks (``clustering_*.settings``, ``docking.gnina``) are generated
from the tool configs minus the fields Cofoldia binds, so new tool options appear
here automatically and ``show-config`` stays complete.
"""

from __future__ import annotations

import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

from cadd_docking.gnina import GninaConfig
from cadd_md.cluster_complexes import ClusterComplexesConfig
from cadd_md.minimize.config import MinimizeConfig
from caddforge.config import BaseConfig
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    create_model,
    field_validator,
    model_validator,
)

from ..colabfold.config import DatabaseSelection, SearchDatabases, SearchSettings
from ..engines.registry import ENGINES, engine_ids, example_settings
from ..predict.config import ProteinChain, QCOptions, parse_pocket_residue
from ..runtime import node_local_path
from .presets import PHASE_FIELDS, PRESET_NAMES
from .presets import apply as apply_preset

_GPU_OPTION = re.compile(r"^(--gres(=|\s+)\S*gpu|--gpus(-per-\w+)?(=|\s+)|-G(\s*|=)\d)")
#: BaseConfig fields a phase may override (sbatch_options never inherit).
_COMPUTE_FIELDS = (
    "backend",
    "slurm_partition",
    "slurm_time",
    "slurm_account",
    "slurm_python_executable",
    "slurm_setup_commands",
    "slurm_nodes",
    "slurm_ntasks",
    "slurm_cpus_per_task",
    "slurm_env_pack_path",
    "slurm_env_cache_enabled",
    "slurm_env_cache_dir",
    "slurm_wheelhouse_path",
    "slurm_requirements_path",
)


def _optional(field_name: str) -> tuple[Any, Any]:
    field = deepcopy(BaseConfig.model_fields[field_name])
    annotation = field.annotation
    return annotation | None, Field(default=None, description=field.description or f"Override of {field_name}.")


PhaseCompute = create_model(
    "PhaseCompute",
    __config__=ConfigDict(extra="forbid"),
    __doc__="Compute of one phase; unset fields inherit from the top level, sbatch_options never inherit.",
    **{name: _optional(name) for name in _COMPUTE_FIELDS},
    sbatch_options=(list[str], Field(default_factory=list, description="sbatch options of this phase only.")),
)


def _tool_settings(name: str, config_cls: type[BaseModel], bound: set[str], defaults: dict[str, Any]) -> type[BaseModel]:
    fields = {}
    for field_name, field in config_cls.model_fields.items():
        if field_name in BaseConfig.model_fields or field_name in bound:
            continue
        copied = deepcopy(field)
        if field_name in defaults:
            copied.default = defaults[field_name]
            copied.default_factory = None
        fields[field_name] = (field.annotation, copied)
    return create_model(name, __config__=ConfigDict(extra="forbid"), **fields)


#: Cluster settings without the inputs and grouping Cofoldia binds.
ClusterSettings = _tool_settings(
    "ClusterSettings",
    ClusterComplexesConfig,
    {"pose_manifest_paths", "group_by", "cluster_id_prefix"},
    {},
)
#: GNINA settings without the receptor, ligand and search box Cofoldia binds.
GninaSettings = _tool_settings(
    "GninaSettings",
    GninaConfig,
    {
        "receptor_path", "ligand_path", "ligand_paths", "autobox_ligand_path",
        "center_x", "center_y", "center_z", "size_x", "size_y", "size_z",
    },
    {"no_gpu": True, "num_modes": 5, "autobox_add": 4.0},
)
#: md/minimize settings without the per-hypothesis inputs and the fields Cofoldia
#: binds. Receptors are single predicted proteins (no cofactors, metals, ions or
#: prepared Amber files); the missing chain-terminal OXT of predictions is
#: reconstructed and CPU threads follow the allocation.
MINIMIZE_BOUND_FIELDS = frozenset(
    {
        "complex_pdb_path", "protein_pdb_path", "ligand_path", "lig_resname", "ligand_atom_map_path",
        "ligand_net_charge", "protein_states_path", "protein_links_path", "cofactors",
        "isolated_ion_residue_indices", "metal_sites", "amber_topology_path", "amber_coordinates_path",
        "amber_mapping_path", "component_mobility", "terminal_oxt", "cpu_threads", "ligand_parameters_path",
    }
)
MinimizeSettings = _tool_settings(
    "MinimizeSettings",
    MinimizeConfig,
    set(MINIMIZE_BOUND_FIELDS),
    {"mode": "pocket_restrained"},
)


def _default_cluster_settings() -> BaseModel:
    return ClusterSettings(representative={"prefer": [{"column": "qc_class", "values": ["plausible", "repairable"]}]})


def _default_post_minimization_settings() -> BaseModel:
    """Cluster #3 prefers minimized coordinates, then cofolded poses, then QC class."""
    return ClusterSettings(
        representative={
            "prefer": [
                {"column": "minimization_status", "values": ["minimized"]},
                {"column": "source", "values": ["cofold", "gnina"]},
                {"column": "qc_class", "values": ["plausible", "repairable"]},
            ]
        }
    )


class _EnginesBase(BaseModel):
    """Ensemble members; every registered engine is enabled unless opted out."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _complete(cls, value: Any) -> Any:
        """Default every engine to enabled; accept the earlier list form.

        A mapping names engines by id; omitted engines use their defaults and are
        therefore enabled (their pack and parameter paths are then required).
        A list (the earlier form) runs exactly the listed engines, so persisted
        configurations of existing campaigns keep their meaning on resume.
        """
        if value is None:
            value = {}
        if isinstance(value, list):
            listed: dict[str, Any] = {}
            for item in value:
                engine = item.get("engine") if isinstance(item, dict) else getattr(item, "engine", None)
                if engine not in ENGINES:
                    raise ValueError(f"Unknown engine {engine!r}; registered: {', '.join(engine_ids())}")
                if engine in listed:
                    raise ValueError(f"Engine {engine} is listed twice")
                listed[engine] = item
            return {engine: listed.get(engine, {"enabled": False}) for engine in engine_ids()}
        if not isinstance(value, dict):
            return value
        completed = dict(value)
        for engine in engine_ids():
            entry = completed.setdefault(engine, {})
            declared = entry.get("engine") if isinstance(entry, dict) else getattr(entry, "engine", engine)
            if declared not in (None, engine):
                raise ValueError(f"engines.{engine} declares engine {declared!r}")
        return completed

    def enabled(self) -> list[Any]:
        """Enabled engine settings in ensemble order."""
        return [getattr(self, engine) for engine in engine_ids() if getattr(self, engine).enabled]


#: ``engines`` block: one entry per registered engine (openfold3, boltz, rf3).
CofoldiaEngines = create_model(
    "CofoldiaEngines",
    __base__=_EnginesBase,
    **{
        engine: (settings_cls, Field(description=f"{engine} settings; set enabled: false to opt out."))
        for engine, (settings_cls, _) in ENGINES.items()
    },
)


class OrchestrationSettings(BaseModel):
    """The Cofoldia coordinator (always local; it submits and monitors phases)."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["local"] = Field(default="local", description="Coordinator backend (local only).")
    poll_interval_seconds: float = Field(default=30.0, gt=0, description="Phase monitoring interval.")
    wait_timeout_seconds: float | None = Field(
        default=None, gt=0, description="Stop monitoring after this long; science stays registered."
    )


class CampaignSettings(BaseModel):
    """Completion policy (execution coverage, Case A)."""

    model_config = ConfigDict(extra="forbid")

    min_coverage: float = Field(
        default=1.0,
        ge=0,
        le=1,
        description=(
            "Fraction of microstates that must execute every phase; execution failures only. "
            "Microstates without a valid pose (fatal QC) count as executed."
        ),
    )
    allow_partial_ensemble: bool = Field(
        default=False, description="Accept microstates with missing engine/seed/sample members."
    )


class MSAPhase(BaseModel):
    """MSAs for chains without explicit alignments."""

    model_config = ConfigDict(extra="forbid")

    on_missing: Literal["search", "single_sequence", "fail"] = Field(
        default="fail",
        description=(
            "Chains without explicit MSAs: search (fold/colabfold-search, cache first), "
            "single_sequence (explicit, usually much less accurate) or fail."
        ),
    )
    mode: Literal["local", "server"] = Field(default="local", description="Local databases or MSA server.")
    server_url: str | None = Field(default=None, description="MSA server; server mode only.")
    allow_insecure_http: bool = Field(default=False, description="Permit a plain-http server_url.")
    databases_dir: Path | None = Field(default=None, description="fold/databases installation directory.")
    databases: SearchDatabases = Field(default_factory=SearchDatabases)
    search: SearchSettings = Field(default_factory=SearchSettings)
    colabfold_env_pack_path: Path | None = Field(default=None, description="ColabFold environment pack.")
    msa_cache_dir: Path | None = Field(default=None, description="Shared MSA cache.")
    lock_wait_minutes: float = Field(default=240.0, ge=0, description="Wait for alignments other jobs compute.")
    compute: PhaseCompute = Field(default_factory=PhaseCompute)

    @model_validator(mode="after")
    def _validate(self) -> MSAPhase:
        if self.on_missing == "search" and self.colabfold_env_pack_path is None:
            raise ValueError("msa.colabfold_env_pack_path is required with msa.on_missing: search")
        return self


class PredictionPhase(BaseModel):
    """fold/predict jobs: ``gpus_per_engine`` parallel GPU jobs per engine."""

    model_config = ConfigDict(extra="forbid")

    gpus_per_engine: int = Field(
        default=1,
        ge=1,
        description=(
            "Parallel prediction jobs (one GPU each) per engine. The library is split into this many "
            "balanced groups (microstates of one ligand stay together), so the ensemble uses up to "
            "gpus_per_engine x enabled engines GPUs at once. Every job pays the engine start-up "
            "(environment, parameters, model load: minutes), so 1 wastes the least GPU time and larger "
            "values shorten large campaigns when idle GPUs are available. Never more jobs than ligands."
        ),
    )
    chunk_size: int = Field(
        default=50,
        ge=1,
        description=(
            "Microstates per downstream chunk (microstates of one ligand stay together). Each chunk gets "
            "its own clustering and docking phase graphs; independent of the prediction jobs."
        ),
    )
    qc: QCOptions = Field(default_factory=QCOptions)
    keep_engine_outputs: bool = Field(default=True, description="Publish native engine outputs.")
    compute: PhaseCompute = Field(default_factory=PhaseCompute)
    collector_compute: PhaseCompute = Field(  # type: ignore[valid-type]
        default_factory=PhaseCompute,
        description="CPU settings for prediction collectors. The prediction worker environment is inherited.",
    )
    engine_compute: dict[str, PhaseCompute] = Field(  # type: ignore[valid-type]
        default_factory=dict,
        description=(
            "Per-engine compute overrides keyed by engine name. Set fields replace prediction.compute "
            "fields; non-empty sbatch_options replace prediction.compute.sbatch_options."
        ),
    )
    max_concurrent: int | None = Field(
        default=None, ge=1,
        description="Concurrent prediction array tasks per engine; at most gpus_per_engine run in any case.",
    )

    @model_validator(mode="after")
    def _cpu_collector(self) -> PredictionPhase:
        if self.collector_compute.backend is not None:
            raise ValueError("Prediction collectors use the backend of their prediction workers")
        if any(_GPU_OPTION.match(option.strip()) for option in self.collector_compute.sbatch_options):
            raise ValueError("prediction.collector_compute must not request GPUs")
        return self

    def engine_profile(self, engine: str) -> BaseModel:
        """Effective compute of one engine's prediction jobs."""
        override = self.engine_compute.get(engine)
        if override is None:
            return self.compute
        values = self.compute.model_dump()
        values.update({name: value for name, value in override.model_dump().items()
                       if name != "sbatch_options" and value is not None})
        if override.sbatch_options:
            values["sbatch_options"] = list(override.sbatch_options)
        return PhaseCompute.model_validate(values)


class ClusteringPhase(BaseModel):
    """md/cluster-complexes per prediction chunk (groups: microstates)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    settings: ClusterSettings = Field(default_factory=_default_cluster_settings)  # type: ignore[valid-type]
    compute: PhaseCompute = Field(default_factory=PhaseCompute)


class PostMinimizationClusteringPhase(ClusteringPhase):
    """md/cluster-complexes #3 on the minimized hypotheses, per chunk (groups: microstates).

    Minimization moves near-duplicate hypotheses into the same local minimum; this
    step merges them. Each hypothesis enters with the coordinates it is reported
    with: minimized when its minimization produced structures, otherwise its
    unminimized coordinates, so no microstate loses its hypotheses. The
    representatives become the final hypotheses; every minimized hypothesis and its
    cluster-#3 assignment stay in ``minimized_hypotheses.csv``. Runs only when
    minimization is enabled.
    """

    settings: ClusterSettings = Field(  # type: ignore[valid-type]
        default_factory=_default_post_minimization_settings,
        description=(
            "md/cluster-complexes settings. Representatives prefer minimized coordinates, then cofolded "
            "poses, then QC class (rule columns: minimization_status, source, qc_class, engine)."
        ),
    )


class DockingPhase(BaseModel):
    """docking/gnina per cluster-#1 representative (CPU by default)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    gnina: GninaSettings = Field(default_factory=GninaSettings)  # type: ignore[valid-type]
    run_posebusters: bool = Field(default=True, description="PoseBusters QC of docked poses.")
    max_concurrent: int | None = Field(default=None, ge=1, description="Concurrent GNINA array tasks.")
    compute: PhaseCompute = Field(  # type: ignore[valid-type]
        default_factory=lambda: PhaseCompute(slurm_cpus_per_task=8),
        description=(
            "GNINA task compute (8 CPUs by default, matching GNINA's default exhaustiveness of 8). "
            "With docking.gnina.cpu unset, GNINA uses the allocated CPUs."
        ),
    )


    @model_validator(mode="after")
    def _sdf_poses(self) -> DockingPhase:
        if self.gnina.output_format != "sdf":
            raise ValueError("docking.gnina.output_format must be sdf (chemistry-preserving poses are required)")
        return self


class MinimizationPhase(BaseModel):
    """md/minimize per final hypothesis (cluster-#2 representative), CPU by default.

    Each hypothesis is minimized in its own receptor (OpenMM, ff14SB/GAFF2/AM1-BCC,
    OBC2 implicit solvent; pocket-restrained by default). Original and minimized
    coordinates are both kept; quality flags are reported, not used to discard
    hypotheses. A failed minimization keeps the unminimized hypothesis. The worker
    pack of this phase needs AmberTools (pdb4amber, antechamber, sqm, parmchk2,
    tleap) and ParmEd.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    settings: MinimizeSettings = Field(default_factory=MinimizeSettings)  # type: ignore[valid-type]
    ligand_parameters: Literal["per_microstate", "per_hypothesis"] = Field(
        default="per_microstate",
        description=(
            "per_microstate: md/ligand-parameters generates GAFF2/AM1-BCC parameters once per microstate "
            "from its authoritative conformer, and every hypothesis of that microstate reuses them "
            "(identical charges for all its hypotheses). per_hypothesis: md/minimize parameterizes "
            "each hypothesis from its own pose (one AM1-BCC calculation per hypothesis)."
        ),
    )
    max_concurrent: int | None = Field(default=None, ge=1, description="Concurrent minimization array tasks.")
    compute: PhaseCompute = Field(  # type: ignore[valid-type]
        default_factory=lambda: PhaseCompute(slurm_cpus_per_task=8),
        description="Minimization task compute (8 CPUs by default; OpenMM CPU threads follow the allocation).",
    )


def _preset_decided_phases(example: dict[str, Any]) -> dict[str, Any]:
    """Show every optional phase's ``enabled`` as null, so ``preset`` governs it.

    ``show-config`` exposes every field, which would otherwise pin each switch and
    make the preset a no-op for an edited example.
    """
    for field in PHASE_FIELDS:
        phase = example.get(field)
        if isinstance(phase, dict) and "enabled" in phase:
            phase["enabled"] = None
    return example


class CofoldiaConfig(BaseConfig):
    """Cofold one receptor with a ligand library, cluster, dock with GNINA and cluster again."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    protein_chains: list[ProteinChain] = Field(min_length=1)
    preset: Literal[PRESET_NAMES] = Field(  # type: ignore[valid-type]
        default="standard",
        description=(
            "Named bundle of defaults for the optional phases, resolved before validation: a phase "
            "whose enabled is unset or null takes the preset's value, and an explicit enabled always "
            "wins. The persisted configuration holds the resolved values, so a resumed campaign is "
            "unaffected by a later change to a preset. standard: every phase. fast: cofold, cluster "
            "and minimize, no docking. prediction_only: cofolded poses only. custom: decides nothing "
            "(unset phases keep their model default). A preset never selects engines or supplies "
            "paths, sampling, protein states or compute profiles."
        ),
    )
    ligands_path: Path = Field(description="Prepared ligand SDF; each record is one authoritative microstate.")
    ligand_id_property: str | None = Field(default=None, description="SD property holding the ligand id.")
    pocket_residues: list[str] = Field(
        default_factory=list, description="Pocket as 'chain:position' (one-based in the declared sequence)."
    )
    engines: CofoldiaEngines = Field(  # type: ignore[valid-type]
        default_factory=dict,
        validate_default=True,
        description=(
            "Ensemble engines. All registered engines (openfold3, boltz, rf3) run by default; each needs "
            "its env_pack_path and parameters, or enabled: false to opt out."
        ),
    )
    environment_cache_dir: Path | None = Field(
        default=None, description="Node-local cache for engine and ColabFold environment packs."
    )
    campaign: CampaignSettings = Field(default_factory=CampaignSettings)
    msa: MSAPhase = Field(default_factory=MSAPhase)
    prediction: PredictionPhase = Field(default_factory=PredictionPhase)
    clustering_pre_docking: ClusteringPhase = Field(default_factory=ClusteringPhase)
    docking: DockingPhase = Field(default_factory=DockingPhase)
    clustering_post_docking: ClusteringPhase = Field(default_factory=ClusteringPhase)
    minimization: MinimizationPhase = Field(default_factory=MinimizationPhase)
    clustering_post_minimization: PostMinimizationClusteringPhase = Field(
        default_factory=PostMinimizationClusteringPhase
    )
    orchestration: OrchestrationSettings = Field(default_factory=OrchestrationSettings)

    @model_validator(mode="before")
    @classmethod
    def _resolve_preset(cls, value: Any) -> Any:
        """Fill in the preset's defaults where the author wrote nothing.

        Runs before field validation so the validated model, ``show-config`` and the
        persisted configuration all contain resolved values; an author's value is
        never replaced.
        """
        if not isinstance(value, dict):
            return value
        name = value.get("preset", "standard")
        if not isinstance(name, str) or name not in PRESET_NAMES:
            return value  # reported by the field validator
        return apply_preset(name, value)

    @field_validator("ligands_path")
    @classmethod
    def _absolute(cls, value: Path | None) -> Path | None:
        return None if value is None else Path(os.path.expandvars(str(value))).expanduser().resolve()

    @field_validator("environment_cache_dir")
    @classmethod
    def _node_local(cls, value: Path | None) -> Path | None:
        return None if value is None else node_local_path(value)

    @model_validator(mode="after")
    def _validate(self) -> CofoldiaConfig:
        enabled = self.engines.enabled()
        if not enabled:
            raise ValueError("At least one engine must be enabled")
        engine_names = [engine.engine for engine in enabled]
        unknown = sorted(set(self.prediction.engine_compute) - set(engine_ids()))
        if unknown:
            raise ValueError(f"prediction.engine_compute names unknown engines: {', '.join(unknown)}")
        chain_ids = [chain_id for chain in self.protein_chains for chain_id in chain.chain_ids]
        if len(set(chain_ids)) != len(chain_ids):
            raise ValueError("Protein chain ids must be unique")
        lengths = {chain_id: len(chain.sequence) for chain in self.protein_chains for chain_id in chain.chain_ids}
        for residue in self.pocket_residues:
            chain_id, position = parse_pocket_residue(residue)
            if chain_id not in lengths or not 1 <= position <= lengths[chain_id]:
                raise ValueError(f"Pocket residue {residue!r} is outside the declared chains")
        for name, compute, cpu_only in (
            *((f"prediction.engine_compute[{name}]", self.prediction.engine_profile(name), False)
              for name in engine_names),
            ("msa", self.msa.compute, True),
            ("clustering_pre_docking", self.clustering_pre_docking.compute, True),
            ("clustering_post_docking", self.clustering_post_docking.compute, True),
            ("clustering_post_minimization", self.clustering_post_minimization.compute, True),
            ("docking", self.docking.compute, bool(self.docking.gnina.no_gpu)),
            ("minimization", self.minimization.compute, self.minimization.settings.platform in {"CPU", "Reference"}),
        ):
            gpu = any(_GPU_OPTION.match(option.strip()) for option in compute.sbatch_options)
            backend = compute.backend or self.backend
            if name.startswith("prediction") and backend == "slurm" and not gpu:
                raise ValueError(
                    f"{name}: prediction sbatch_options must request a GPU (for example --gres=gpu:1) on Slurm"
                )
            if cpu_only and gpu:
                raise ValueError(f"{name}.compute requests a GPU but the phase is configured for CPU")
        if self.minimization.enabled:
            self._require_histidine_states()
        return self

    def _require_histidine_states(self) -> None:
        """Histidine tautomers/charges are explicit decisions, never inferred for minimization.

        Predicted receptors carry no hydrogens, and md/minimize rejects bare
        histidines, so every histidine needs a ``minimization.settings.residue_states``
        entry (``chain:position``, one-based in the declared sequence) before hours of
        prediction run.
        """
        keys = [
            f"{chain_id}:{position}"
            for chain in self.protein_chains
            for chain_id in chain.chain_ids
            for position, residue in enumerate(chain.sequence, start=1)
            if residue == "H"
        ]
        states = self.minimization.settings.residue_states
        missing = [key for key in keys if key not in states]
        if missing:
            raise ValueError(
                "minimization needs an explicit state (HID, HIE or HIP) for every histidine; add "
                f"minimization.settings.residue_states entries for {', '.join(missing)} "
                "or set minimization.enabled: false"
            )

    def phase_runtime(self, compute: BaseModel, **overrides: Any) -> dict[str, Any]:
        """BaseConfig fields of one phase's workers (top level, then phase compute)."""
        values = {name: getattr(self, name) for name in _COMPUTE_FIELDS}
        values.update({name: value for name, value in compute.model_dump().items()
                       if name in _COMPUTE_FIELDS and value is not None})
        values["sbatch_options"] = list(compute.sbatch_options)
        values.update(
            registry_path=self.registry_path,
            export_results=False,
            progress_update_interval_seconds=self.progress_update_interval_seconds,
            heartbeat_interval_seconds=self.heartbeat_interval_seconds,
            log_sync_interval_seconds=self.log_sync_interval_seconds,
        )
        values.update(overrides)
        return values

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        """Editable example exposing every field (generic placeholder paths)."""
        example = super().example_dict()
        example.update(
            {
                "protein_chains": [
                    {
                        "chain_ids": ["A"],
                        "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ",
                        "unpaired_msa_path": None,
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
                "engines": {engine: example_settings(engine) for engine in engine_ids()},
                "msa": MSAPhase(
                    on_missing="search",
                    databases_dir=Path("/path/to/colabfold/databases"),
                    colabfold_env_pack_path=Path("/path/to/envs/cadd-fold-colabfold-1.6.3.tar.gz"),
                    msa_cache_dir=Path("/path/to/colabfold/msa_cache"),
                    databases=SearchDatabases(
                        uniref=DatabaseSelection(name="uniref30"),
                        environmental=DatabaseSelection(name="colabfold_envdb"),
                    ),
                ).model_dump(mode="json"),
                # Empty overrides (inherit prediction.compute) keep the per-engine fields visible.
                "prediction": PredictionPhase(
                    engine_compute={engine: PhaseCompute() for engine in engine_ids()}  # type: ignore[call-arg]
                ).model_dump(mode="json"),
                # The example sequence has a histidine at position 18; its state is a user decision.
                "minimization": MinimizationPhase(
                    settings=MinimizeSettings(residue_states={"A:18": "HIE"})  # type: ignore[call-arg]
                ).model_dump(mode="json"),
            }
        )
        return _preset_decided_phases(example)
