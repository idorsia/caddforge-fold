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
from ..engines.openfold3 import OpenFold3Settings
from ..predict.config import ProteinChain, QCOptions, parse_pocket_residue
from ..runtime import node_local_path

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
        "amber_mapping_path", "component_mobility", "terminal_oxt", "cpu_threads",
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
    """fold/predict jobs: one per engine and chunk (one model load per job)."""

    model_config = ConfigDict(extra="forbid")

    chunk_size: int = Field(
        default=50,
        ge=1,
        description=(
            "Microstates per prediction job (microstates of one ligand stay together). Every job pays "
            "the engine's fixed start-up (environment, checkpoint, model load), so very small chunks "
            "spend most GPU time on start-up; size chunks to the GPUs available."
        ),
    )
    qc: QCOptions = Field(default_factory=QCOptions)
    keep_engine_outputs: bool = Field(default=True, description="Publish native engine outputs.")
    compute: PhaseCompute = Field(default_factory=PhaseCompute)
    engine_compute: dict[str, PhaseCompute] = Field(  # type: ignore[valid-type]
        default_factory=dict,
        description=(
            "Per-engine compute overrides keyed by engine name. Set fields replace prediction.compute "
            "fields; non-empty sbatch_options replace prediction.compute.sbatch_options."
        ),
    )
    max_concurrent: int | None = Field(default=None, ge=1, description="Concurrent prediction array tasks per engine.")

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
    max_concurrent: int | None = Field(default=None, ge=1, description="Concurrent minimization array tasks.")
    compute: PhaseCompute = Field(  # type: ignore[valid-type]
        default_factory=lambda: PhaseCompute(slurm_cpus_per_task=8),
        description="Minimization task compute (8 CPUs by default; OpenMM CPU threads follow the allocation).",
    )


class CofoldiaConfig(BaseConfig):
    """Cofold one receptor with a ligand library, cluster, dock with GNINA and cluster again."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    protein_chains: list[ProteinChain] = Field(min_length=1)
    ligands_path: Path = Field(description="Prepared ligand SDF; each record is one authoritative microstate.")
    ligand_id_property: str | None = Field(default=None, description="SD property holding the ligand id.")
    pocket_residues: list[str] = Field(
        default_factory=list, description="Pocket as 'chain:position' (one-based in the declared sequence)."
    )
    engines: list[OpenFold3Settings] = Field(min_length=1)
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
    orchestration: OrchestrationSettings = Field(default_factory=OrchestrationSettings)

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
        engine_names = [engine.engine for engine in self.engines]
        if len(set(engine_names)) != len(engine_names):
            raise ValueError("Engine names must be unique (each engine runs as its own prediction jobs)")
        unknown = sorted(set(self.prediction.engine_compute) - set(engine_names))
        if unknown:
            raise ValueError(f"prediction.engine_compute names unconfigured engines: {', '.join(unknown)}")
        chain_ids = [chain_id for chain in self.protein_chains for chain_id in chain.chain_ids]
        if len(set(chain_ids)) != len(chain_ids):
            raise ValueError("Protein chain ids must be unique")
        lengths = {chain_id: len(chain.sequence) for chain in self.protein_chains for chain_id in chain.chain_ids}
        for residue in self.pocket_residues:
            chain_id, position = parse_pocket_residue(residue)
            if chain_id not in lengths or not 1 <= position <= lengths[chain_id]:
                raise ValueError(f"Pocket residue {residue!r} is outside the declared chains")
        for name, compute, cpu_only in (
            *((f"prediction.engine_compute[{engine.engine}]", self.prediction.engine_profile(engine.engine), False)
              for engine in self.engines),
            ("msa", self.msa.compute, True),
            ("clustering_pre_docking", self.clustering_pre_docking.compute, True),
            ("clustering_post_docking", self.clustering_post_docking.compute, True),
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
                    }
                ],
                "ligands_path": "ligands.sdf",
                "pocket_residues": ["A:12", "A:15"],
                "engines": [
                    OpenFold3Settings(
                        env_pack_path=Path("/path/to/envs/cadd-fold-openfold3-0.5.1.tar.gz"),
                        checkpoint_path=Path("/path/to/weights/of3-ob-2025-06-30-174k.pt"),
                    ).model_dump(mode="json")
                ],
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
                # An empty override (inherits prediction.compute) keeps the per-engine fields visible.
                "prediction": PredictionPhase(
                    engine_compute={"openfold3": PhaseCompute()}  # type: ignore[call-arg]
                ).model_dump(mode="json"),
                # The example sequence has a histidine at position 18; its state is a user decision.
                "minimization": MinimizationPhase(
                    settings=MinimizeSettings(residue_states={"A:18": "HIE"})  # type: ignore[call-arg]
                ).model_dump(mode="json"),
            }
        )
        return example
