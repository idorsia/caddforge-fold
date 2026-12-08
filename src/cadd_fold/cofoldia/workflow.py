"""``fold/cofoldia``: cofolding campaigns as a durable registry coordinator.

Phases: MSA (cache first) → prediction chunks → cluster #1 → GNINA → cluster #2 →
finalize. The coordinator always runs locally and detached. It plans each phase
from committed predecessor results, persists the phase's child configs and job
identities in ``cofoldia_state.json`` before submission, and submits each phase
(per prediction chunk for downstream phases) as one core execution graph: the
independent child jobs (a Slurm array when there are several) plus a collector
finalizer that runs on the phase's worker backend. Completed children are reused
on resume, so only failed or missing work is recomputed.

Every microstate proceeds independently: a failed chunk or docking job only marks
its own microstates. Execution failures reduce coverage; microstates whose poses
are all fatal QC are scientific outcomes and do not.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar
from uuid import uuid4

from caddforge.config import BaseConfig
from caddforge.core.distribution import Collector
from caddforge.core.execution import (
    default_run_directory,
    persist_config,
    prepare_workflow_job,
)
from caddforge.core.execution_state import TERMINAL, read_state
from caddforge.core.filesystem import atomic_write_json, file_sha256
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import get_job, record_job
from caddforge.core.molecule_files import iter_sdf_records
from caddforge.core.reporting import report_stage, reported_workflow
from caddforge.core.result import Result
from caddforge.core.runtime_context import RuntimeContext
from caddforge.core.status_refresh import refresh_job_status
from caddforge.core.task_graph import Task, read_task_result, submit_task_graph
from caddforge.core.workflow import Workflow

from ..chemistry import Microstate, load_microstates, safe_identifier
from ..msa import assign_from_manifest
from ..structures import validate_histidine_numbering
from ..templates import TemplateError, align_template
from .collectors import (
    DOCKING_MANIFEST,
    PHASE_RECORD,
    collect_children,
    collect_docking,
)
from .config import CofoldiaConfig

LOGGER_NAME = "cadd_fold.cofoldia"
logger = logging.getLogger(LOGGER_NAME)
STATE_FILE = "cofoldia_state.json"
STATE_VERSION = 1
_ChunkPlan = TypeVar("_ChunkPlan")
OUTPUT_NAME = "cofoldia"
HYPOTHESIS_COLUMNS = (
    "pose_id",
    "parent_id",
    "ligand_id",
    "microstate_id",
    "source",
    "engine",
    "seed",
    "sample",
    "qc_class",
    "qc_flags",
    "cluster_pre_docking_id",
    "cluster_post_docking_id",
    "cluster_size",
    "cluster_support",
    "cluster_post_minimization_id",
    "cluster_post_minimization_size",
    "cluster_post_minimization_support",
    "cluster_post_minimization_coordinates",  # minimized | unminimized: coordinates cluster #3 used
    "native_ranking_metric",
    "native_ranking_score",
    "minimizedAffinity",
    "CNNscore",
    "CNNaffinity",
    "pose_file",
    "source_record_index",
    "receptor_file",
    "complex_file",
    "atom_map_file",
    "qc_file",
)
PATH_COLUMNS = ("pose_file", "receptor_file", "complex_file", "atom_map_file", "qc_file")
#: md/minimize outputs of a hypothesis; the unminimized paths above are always kept.
MINIMIZED_PATH_COLUMNS = (
    "minimized_pose_file",
    "minimized_receptor_file",
    "minimized_complex_file",
    "minimization_diagnostics_file",
)
MINIMIZATION_COLUMNS = (
    "minimization_status",  # minimized | quality_rejected | failed | not_run
    "minimization_convergence",
    "minimization_flags",
    "minimization_ligand_rmsd_angstrom",
    "minimization_ligand_max_displacement_angstrom",
    "minimization_pocket_backbone_rmsd_angstrom",
    "minimization_physical_energy_change_kj_mol",
    "minimization_error",
    *MINIMIZED_PATH_COLUMNS,
)
MICROSTATE_COLUMNS = ("microstate_id", "ligand_id", "chunk", "status", "failure", "hypotheses")
#: Passthrough columns of the cluster-#3 input manifest (representative rules may use them).
POST_MINIMIZATION_INPUT_COLUMNS = (
    "pose_id", "parent_id", "ligand_id", "microstate_id", "source", "engine", "seed", "qc_class",
    "minimization_status",
)


class CofoldiaError(RuntimeError):
    """The campaign cannot continue (for example an input changed after review)."""


@dataclass
class ChildSpec:
    """One child job of a phase."""

    key: str
    tool: str  # section/name
    config: BaseConfig
    metadata: dict[str, Any]


def _tool(identifier: str):
    from caddforge.plugins import get_tool

    return get_tool(*identifier.split("/", 1))


class CofoldiaWorkflow(Workflow):
    """Registered local coordinator of a cofolding campaign."""

    section = "fold"
    tool_name = "cofoldia"
    registry_coordinator = True

    def __init__(self, config: CofoldiaConfig, **_compat: Any):
        self.config = config
        self.state: dict[str, Any] = {}
        self.root: Path | None = None

    def _default_run_directory(self, job_id: str) -> Path:
        return Path(self.config.run_directory or default_run_directory("runs", job_id)).resolve()

    # ------------------------------------------------------------------ preparation
    def prepare_job(self) -> Job:
        """Validate the library, retain chunked inputs and register the coordinator."""
        microstates = load_microstates(self.config.ligands_path, id_property=self.config.ligand_id_property)
        for chain in self.config.protein_chains:
            for path in (chain.unpaired_msa_path, chain.paired_msa_path):
                if path is not None and not Path(path).is_file():
                    raise ValueError(f"MSA file not found: {path}")
        if self.config.msa.on_missing == "fail" and any(c.unpaired_msa_path is None for c in self.config.protein_chains):
            raise ValueError("Chains without unpaired_msa_path need msa.on_missing: search or single_sequence")
        for chain in self.config.protein_chains:
            # Reject unusable templates before any search or prediction job is submitted.
            for spec in chain.templates:
                if not spec.path.is_file():
                    raise ValueError(f"Template not found: {spec.path}")
                try:
                    align_template(spec, chain.sequence)
                except TemplateError as error:
                    raise ValueError(f"Chain {','.join(chain.chain_ids)}: {error}") from error
        self._validate_tool_settings()
        job_id = uuid4().hex
        root = self._default_run_directory(job_id)
        if (root / STATE_FILE).exists():
            raise ValueError("A Cofoldia campaign already exists in run_directory; resume it or choose a fresh one")
        root.mkdir(parents=True, exist_ok=True)
        chunks = self._write_chunks(root, microstates)
        prediction_groups = self._write_prediction_groups(root, microstates)
        state = {
            "version": STATE_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "worker_backend": self.config.backend,
            "ligands": {"path": str(self.config.ligands_path), "sha256": file_sha256(self.config.ligands_path)},
            "microstates": [
                {"microstate_id": m.microstate_id, "ligand_id": m.ligand_id, "record_index": m.record_index}
                for m in microstates
            ],
            "chunks": chunks,
            "prediction_groups": prediction_groups,
            "phases": {},
        }
        atomic_write_json(root / STATE_FILE, state)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            backend="local",
            run_directory=root,
            metadata={
                "section": self.section,
                "job_name": self.config.job_name,
                "job_kind": "cofoldia",
                "microstates": len(microstates),
                "chunks": len(chunks),
                "prediction_jobs_per_engine": len(prediction_groups),
                "worker_backend": self.config.backend,
                "child_job_ids": [],
                "child_run_directories": {},
                "results_export_include_children": True,
            },
        )
        persist_config(self.config, root)
        job.save_metadata(root / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    def _validate_tool_settings(self) -> None:
        """Run the child tools' own validators at submission, not hours later.

        The generated settings blocks copy the tools' fields but not their model
        validators, so each block is validated once against placeholder inputs.
        """
        import tempfile

        from cadd_docking.gnina import GninaConfig
        from cadd_md.cluster_complexes import ClusterComplexesConfig

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("receptor.pdb", "ligand.sdf", "box.sdf"):
                (root / name).write_text("placeholder\n", encoding="utf-8")
            if self.config.docking.enabled:
                try:
                    GninaConfig.model_validate(
                        {**self.config.docking.gnina.model_dump(mode="json"), "receptor_path": root / "receptor.pdb",
                         "ligand_path": root / "ligand.sdf", "autobox_ligand_path": root / "box.sdf"}
                    )
                except Exception as error:
                    raise ValueError(f"docking.gnina is invalid: {error}") from error
            for name, phase in (("clustering_pre_docking", self.config.clustering_pre_docking),
                                ("clustering_post_docking", self.config.clustering_post_docking),
                                ("clustering_post_minimization", self.config.clustering_post_minimization)):
                if phase.enabled:
                    try:
                        ClusterComplexesConfig.model_validate(
                            {**phase.settings.model_dump(mode="json"), "pose_manifest_paths": [root / "m.csv"],
                             "group_by": ["microstate_id"]}
                        )
                    except Exception as error:
                        raise ValueError(f"{name}.settings is invalid: {error}") from error
            if self.config.minimization.enabled:
                from cadd_md.minimize import MinimizeConfig

                try:
                    MinimizeConfig.model_validate(
                        {**self.config.minimization.settings.model_dump(mode="json"),
                         "protein_pdb_path": root / "receptor.pdb", "ligand_path": root / "ligand.sdf",
                         "terminal_oxt": "reconstruct"}
                    )
                except Exception as error:
                    raise ValueError(f"minimization.settings is invalid: {error}") from error

    def _write_chunks(self, root: Path, microstates: list[Microstate]) -> list[dict[str, Any]]:
        """Chunk by ligand (microstates of one ligand stay together) and retain inputs."""
        by_ligand: dict[str, list[Microstate]] = {}
        for microstate in microstates:
            by_ligand.setdefault(microstate.ligand_id, []).append(microstate)
        groups: list[list[Microstate]] = [[]]
        for members in by_ligand.values():
            if groups[-1] and len(groups[-1]) + len(members) > self.config.prediction.chunk_size:
                groups.append([])
            groups[-1].extend(members)
        records = list(iter_sdf_records(self.config.ligands_path))
        inputs = root / "inputs"
        for members in groups:
            for member in members:
                single = inputs / "microstates" / f"{safe_identifier(member.microstate_id)}.sdf"
                single.parent.mkdir(parents=True, exist_ok=True)
                single.write_text(_terminated(records[member.record_index - 1]), encoding="utf-8")
        return self._retain_groups(inputs / "chunks", "chunk", groups, records)

    def _write_prediction_groups(self, root: Path, microstates: list[Microstate]) -> list[dict[str, Any]]:
        """Split the library into ``gpus_per_engine`` balanced, ligand-preserving groups.

        Groups are contiguous in library order and balanced by microstate count;
        there are never more groups than ligands.
        """
        by_ligand: dict[str, list[Microstate]] = {}
        for microstate in microstates:
            by_ligand.setdefault(microstate.ligand_id, []).append(microstate)
        ligands = list(by_ligand.values())
        count = min(self.config.prediction.gpus_per_engine, len(ligands))
        groups: list[list[Microstate]] = []
        remaining = len(microstates)
        position = 0
        for group in range(count):
            target = remaining / (count - group)
            members: list[Microstate] = []
            # Leave at least one ligand for every later group.
            while position < len(ligands) - (count - group - 1) and (not members or len(members) < target):
                members.extend(ligands[position])
                position += 1
            remaining -= len(members)
            groups.append(members)
        records = list(iter_sdf_records(self.config.ligands_path))
        return self._retain_groups(root / "inputs" / "prediction", "group", groups, records)

    def _retain_groups(
        self, directory: Path, prefix: str, groups: list[list[Microstate]], records: list[str]
    ) -> list[dict[str, Any]]:
        """Write one SDF per group and verify that identifiers survive the split.

        Microstate identifiers depend on every record of a ligand being present,
        which holds because groups never split a ligand.
        """
        retained = []
        for index, members in enumerate(groups):
            path = directory / f"{prefix}_{index:04d}.sdf"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(_terminated(records[m.record_index - 1]) for m in members), encoding="utf-8")
            reloaded = [m.microstate_id for m in load_microstates(path, id_property=self.config.ligand_id_property)]
            if reloaded != [m.microstate_id for m in members]:
                raise ValueError(f"Splitting changed microstate identifiers in {path}")
            retained.append(
                {
                    "index": index,
                    "ligands_path": str(path),
                    "sha256": file_sha256(path),
                    "microstates": [m.microstate_id for m in members],
                }
            )
        return retained

    def submit_prepared_job(self, job: Job, **_options: Any) -> Job:
        """Always run the coordinator locally and detached (``orchestration.backend: local``)."""
        from caddforge.core.backends.local import LocalBackend

        job.backend = "local"
        job.metadata["backend"] = "local"
        job.save_metadata(Path(job.run_directory) / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        backend = LocalBackend(async_mode=True, registry_path=self.config.registry_path)
        backend.submit(job, self.run)
        emit = _options.get("emit")
        if emit is not None:
            emit(f"Cofoldia coordinator {job.id} started in the background")
            emit(f"Monitor progress: caddforge logs {job.id} --follow")
        return job

    # ------------------------------------------------------------------ execution
    @reported_workflow(LOGGER_NAME)
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Plan, submit and monitor every phase, then commit the campaign result."""
        self.root = Path(job.run_directory).resolve()
        self.job = job
        self.state = json.loads((self.root / STATE_FILE).read_text(encoding="utf-8"))
        # Resume may record the coordinator's local backend as the config backend.
        self.config = self.config.model_copy(update={"backend": self.state["worker_backend"]})
        failures: dict[str, str] = {}
        try:
            self._verify_inputs()
            msa_manifest = self._msa_phase(failures)
            prediction = self._prediction_phase(msa_manifest)
            chunk_outcomes = self._prediction_outcomes(prediction, failures)
            cluster1 = self._cluster_phase("cluster1", self.config.clustering_pre_docking, chunk_outcomes,
                                           lambda chunk: list(chunk["usable_manifests"]), failures, prefix="c1")
            docking = self._docking_phase(chunk_outcomes, cluster1, failures)

            def cluster2_inputs(chunk: dict[str, Any]) -> list[str]:
                manifests = list(chunk["usable_manifests"])
                docked = docking.get(chunk["index"])
                if docked and _has_rows(Path(docked)):
                    manifests.append(docked)
                return manifests

            cluster2 = self._cluster_phase("cluster2", self.config.clustering_post_docking, chunk_outcomes,
                                           cluster2_inputs, failures, prefix="c2")
            hypotheses = self._hypotheses(chunk_outcomes, cluster1, docking, cluster2)
            minimization = self._minimization_phase(chunk_outcomes, hypotheses)
            cluster3 = self._post_minimization_phase(chunk_outcomes, hypotheses, minimization, failures)
            return self._finalize(chunk_outcomes, hypotheses, minimization, failures, cluster3)
        except InterruptedError as error:
            return Result(job.id, self.tool_name, JobStatus.CANCELLED, metrics={"error": str(error)})

    def _verify_inputs(self) -> None:
        for group in [*self.state["chunks"], *self.state.get("prediction_groups", [])]:
            if file_sha256(Path(group["ligands_path"])) != group["sha256"]:
                raise CofoldiaError(f"Retained ligand file {group['ligands_path']} changed after review")

    def _prediction_groups(self) -> list[dict[str, Any]]:
        """Prediction jobs per engine; campaigns planned before GPU groups used their chunks."""
        groups = self.state.get("prediction_groups")
        if groups is None:
            return [{**chunk, "key": f"chunk_{chunk['index']:04d}"} for chunk in self.state["chunks"]]
        return [{**group, "key": f"group_{group['index']:04d}"} for group in groups]

    # ------------------------------------------------------------------ phases
    def _msa_phase(self, failures: dict[str, str]) -> Path | None:
        """Search MSAs for chains without explicit alignments (no search job on full cache hits)."""
        msa = self.config.msa
        if msa.on_missing != "search" or all(c.unpaired_msa_path is not None for c in self.config.protein_chains):
            return None
        from ..colabfold import ColabFoldSearchConfig, ColabFoldSearchWorkflow

        report_stage("msa", summary="Resolving MSAs (cache first)")
        settings = {
            "queries": [
                {
                    "name": "receptor",
                    "chains": [{"chain_ids": c.chain_ids, "sequence": c.sequence} for c in self.config.protein_chains],
                }
            ],
            "msa": {"mode": msa.mode, "server_url": msa.server_url, "allow_insecure_http": msa.allow_insecure_http},
            "databases_dir": msa.databases_dir,
            "databases": msa.databases.model_dump(mode="json"),
            "search": msa.search.model_dump(mode="json"),
            "colabfold_env_pack_path": msa.colabfold_env_pack_path,
            "environment_cache_dir": self.config.environment_cache_dir,
            "msa_cache_dir": msa.msa_cache_dir,
            "lock_wait_minutes": msa.lock_wait_minutes,
        }
        entry = self.state["phases"].get("msa")
        overrides: dict[str, Any] = {}
        if entry is None:
            probe = ColabFoldSearchConfig.model_validate({**settings, **self.config.phase_runtime(msa.compute)})
            try:
                # The coordinator host's own cache (environment_cache_dir is node-local).
                from caddforge.core.env_cache import default_environment_cache_root

                missing = ColabFoldSearchWorkflow(probe).uncached_alignments(default_environment_cache_root(None))
            except Exception:
                logger.warning("MSA cache could not be checked on the coordinator host; searching", exc_info=True)
                missing = -1
            logger.info("MSA cache: %s alignments to search", "unknown" if missing < 0 else missing)
            if missing == 0:
                overrides["backend"] = "local"  # a full cache hit submits no search job
        config = ColabFoldSearchConfig.model_validate({**settings, **self.config.phase_runtime(msa.compute, **overrides)})
        parent = self._phase("msa", [ChildSpec("receptor", "fold/colabfold-search", config, {})], collect_children,
                             msa.compute, overrides={"backend": config.backend})
        self._wait([parent])
        record = self._phase_record(parent)
        child = record["children"][0] if record["children"] else {}
        manifest = child.get("paths", {}).get("msa_manifest")
        if child.get("status") != JobStatus.COMPLETED.value or not manifest:
            raise CofoldiaError(f"MSA search did not complete: {child.get('error') or 'no result'}")
        return Path(manifest)

    def _prediction_phase(self, msa_manifest: Path | None) -> dict[str, Any]:
        from ..predict import PredictConfig

        report_stage("prediction", summary=f"Cofolding {len(self.state['microstates'])} microstates")
        prediction = self.config.prediction
        on_missing = "single_sequence" if self.config.msa.on_missing == "single_sequence" else "fail"
        parents: dict[str, Job] = {}
        # One phase per engine: engines need their own environment, model load and
        # (possibly) GPU profile, and core submits a phase's array with one profile.
        # Within a phase, each child is one GPU job over one prediction group
        # (prediction.gpus_per_engine groups, one model start-up each).
        groups = self._prediction_groups()
        chains = [chain.model_copy() for chain in self.config.protein_chains]
        if msa_manifest is not None:
            assign_from_manifest(chains, msa_manifest)
        alignment_inputs = {
            path for chain in chains for path in (chain.unpaired_msa_path, chain.paired_msa_path)
            if path is not None
        }
        if msa_manifest is not None:
            alignment_inputs.add(msa_manifest)
        for engine in self.config.engines.enabled():
            compute = prediction.engine_profile(engine.engine)
            specs = []
            for group in groups:
                config = PredictConfig.model_validate(
                    {
                        "protein_chains": [c.model_dump(mode="json") for c in self.config.protein_chains],
                        "ligands_path": group["ligands_path"],
                        "ligand_id_property": self.config.ligand_id_property,
                        "pocket_residues": list(self.config.pocket_residues),
                        "engines": [engine.model_dump(mode="json")],
                        "msa_manifest_path": str(msa_manifest) if msa_manifest else None,
                        "msa": {"on_missing": on_missing},
                        "qc": prediction.qc.model_dump(mode="json"),
                        "environment_cache_dir": self.config.environment_cache_dir,
                        "keep_engine_outputs": prediction.keep_engine_outputs,
                        "allow_partial_ensemble": self.config.campaign.allow_partial_ensemble,
                        # Fatal-QC-only jobs are scientific outcomes, not work to retry.
                        "fail_without_usable_pose": False,
                        **self.config.phase_runtime(compute),
                    }
                )
                specs.append(ChildSpec(group["key"], "fold/predict", config,
                                       {"group": group["index"], "engine": engine.engine,
                                        "microstates": list(group["microstates"])}))
            parents[engine.engine] = self._phase(_predict_phase_name(engine.engine), specs, collect_children,
                                                 compute, max_concurrent=prediction.max_concurrent,
                                                 inputs=[*alignment_inputs, *(group["ligands_path"] for group in groups)])
        self._wait(list(parents.values()))
        return {engine: self._phase_record(parent) for engine, parent in parents.items()}

    def _prediction_outcomes(self, records: dict[str, dict[str, Any]], failures: dict[str, str]) -> list[dict[str, Any]]:
        """Per chunk: usable manifests of every engine and executed microstates (Case A coverage).

        A microstate is executed only if every enabled engine executed it (each
        engine's ``allow_partial_ensemble`` rule applies to its own members).
        Prediction jobs are matched to microstates through their recorded
        metadata. A job covering microstates of several chunks contributes a
        filtered view of its manifest to each chunk, so downstream phases only see
        their own microstates.
        """
        by_engine: dict[str, dict[str, tuple[str, dict[str, Any], str | None]]] = {}
        for engine, record in records.items():
            entry = self.state["phases"][_predict_phase_name(engine)]
            results = {child["key"]: child for child in record["children"]}
            owners: dict[str, tuple[str, dict[str, Any], str | None]] = {}
            planned = [(item, results.get(item["key"], {}), None) for item in entry["children"]]
            planned += [(item, {}, item["error"]) for item in entry.get("preparation_failures", [])]
            for item, child, error in planned:
                for microstate_id in self._job_microstates(item):
                    owners[microstate_id] = (item["key"], child, error)
            by_engine[engine] = owners
        outcomes = []
        for chunk in self.state["chunks"]:
            members = set(chunk["microstates"])
            usable_manifests: list[str] = []
            for engine, owners in by_engine.items():
                jobs: dict[str, dict[str, Any]] = {}
                for microstate_id in chunk["microstates"]:
                    if microstate_id not in owners:
                        failures.setdefault(microstate_id, f"prediction ({engine}): no prediction job was planned")
                        continue
                    key, child, error = owners[microstate_id]
                    jobs[key] = child
                    executed = self._executed_microstates(child.get("paths", {}).get("microstates"))
                    if not executed.get(microstate_id, False):
                        reason = error or child.get("error") or "prediction job produced no result"
                        failures.setdefault(microstate_id, f"prediction ({engine}): {reason}")
                for key, child in jobs.items():
                    usable = child.get("paths", {}).get("usable_pose_manifest")
                    if not usable or not _has_rows(Path(usable)):
                        continue
                    view = self._chunk_view(Path(usable), members, engine, key, chunk["index"])
                    if view is not None:
                        usable_manifests.append(str(view))
            outcomes.append(
                {
                    "index": chunk["index"],
                    "usable_manifests": usable_manifests,
                    "microstates": chunk["microstates"],
                    "ligands_path": chunk["ligands_path"],
                }
            )
        return outcomes

    def _job_microstates(self, item: dict[str, Any]) -> list[str]:
        """Microstates one prediction job covers (earlier campaigns record only the chunk)."""
        metadata = item.get("metadata", {})
        if metadata.get("microstates"):
            return list(metadata["microstates"])
        chunk = next((c for c in self.state["chunks"] if c["index"] == metadata.get("chunk")), None)
        return list(chunk["microstates"]) if chunk else []

    def _chunk_view(self, manifest: Path, members: set[str], engine: str, key: str, chunk: int) -> Path | None:
        """The manifest itself, or a view restricted to one chunk's microstates.

        The view lives in the coordinator's directory with absolute paths, so it
        references the committed prediction files without copying them. Its
        content changes whenever the source manifest changes, which supersedes
        downstream phases planned from an earlier prediction.
        """
        rows = _rows(manifest)
        selected = [row for row in rows if row.get("microstate_id") in members]
        if not selected:
            return None
        if len(selected) == len(rows):
            return manifest
        from ..manifest import PATH_COLUMNS as MANIFEST_PATH_COLUMNS

        for row in selected:
            for column in MANIFEST_PATH_COLUMNS:
                if row.get(column):
                    row[column] = str(_resolve(manifest, row[column]))
        assert self.root is not None
        view = self.root / "views" / f"{safe_identifier(engine)}__{key}__chunk_{chunk:04d}.csv"
        view.parent.mkdir(parents=True, exist_ok=True)
        columns = tuple(rows[0].keys())
        content = _csv_text(columns, selected)
        if not view.is_file() or view.read_text(encoding="utf-8") != content:
            temporary = view.with_name(f".{view.name}.pending")
            temporary.write_text(content, encoding="utf-8")
            temporary.replace(view)
        return view

    def _executed_microstates(self, microstates_csv: str | None) -> dict[str, bool]:
        """Execution completeness per microstate from one prediction job's microstates.csv."""
        executed: dict[str, bool] = {}
        if not microstates_csv or not Path(microstates_csv).is_file():
            return executed
        with Path(microstates_csv).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                ok = row["execution_complete"] in {"1", "True", "true"} or (
                    self.config.campaign.allow_partial_ensemble and int(row["produced_members"] or 0) > 0
                )
                executed[row["microstate_id"]] = executed.get(row["microstate_id"], True) and ok
        return executed

    def _cluster_phase(
        self,
        name: str,
        phase: Any,
        chunks: list[dict[str, Any]],
        inputs: Callable[[dict[str, Any]], list[str]],
        failures: dict[str, str],
        *,
        prefix: str,
    ) -> dict[int, dict[str, str]]:
        """One md/cluster-complexes job per chunk with usable poses."""
        if not phase.enabled:
            return {}
        from cadd_md.cluster_complexes import ClusterComplexesConfig

        report_stage(name, summary=f"Joint receptor-ligand clustering ({name})")
        settings = phase.settings.model_dump(mode="json")
        if name == "cluster2":
            preferences = settings["representative"]["prefer"]
            settings["representative"]["prefer"] = [
                {"column": "source", "values": ["cofold", "gnina"]},
                *(rule for rule in preferences if rule["column"] != "source"),
            ]
        parents = {}
        for chunk in chunks:
            if not chunk["usable_manifests"]:
                continue
            manifests = inputs(chunk)
            group = f"{name}-{chunk['index']:04d}"
            specs, preparation = [], []
            try:
                config = ClusterComplexesConfig.model_validate(
                    {
                        **settings,
                        "pose_manifest_paths": manifests,
                        "group_by": ["microstate_id"],
                        "cluster_id_prefix": prefix,
                        **self.config.phase_runtime(phase.compute),
                    }
                )
                specs.append(ChildSpec("cluster", "md/cluster-complexes", config, {}))
            except Exception as error:  # noqa: BLE001 - reported per chunk, never fatal
                preparation.append({"key": "cluster", "error": f"{type(error).__name__}: {error}", "metadata": {}})
            parents[chunk["index"]] = self._phase(group, specs, collect_children, phase.compute,
                                                  inputs=_pose_inputs(manifests), preparation_failures=preparation)
        self._wait(list(parents.values()))
        outputs: dict[int, dict[str, str]] = {}
        for index, parent in parents.items():
            record = self._phase_record(parent)
            child = (record["children"] or [{}])[0]
            chunk = next(c for c in chunks if c["index"] == index)
            entry = self.state["phases"][parent.metadata["cofoldia_phase"]]
            if child.get("status") != JobStatus.COMPLETED.value:
                reason = child.get("error") or next(
                    (item["error"] for item in entry.get("preparation_failures", [])), "clustering failed"
                )
                affected = _failed_cluster_microstates(child.get("paths", {}).get("membership"))
                for microstate_id in affected if affected else chunk["microstates"]:
                    failures.setdefault(microstate_id, f"{name}: {reason}")
            outputs[index] = child.get("paths", {})
        return outputs

    def _docking_phase(
        self, chunks: list[dict[str, Any]], cluster1: dict[int, dict[str, str]], failures: dict[str, str]
    ) -> dict[int, str]:
        """One GNINA job per cluster-#1 representative; normalization in the phase collector."""
        docking = self.config.docking
        if not docking.enabled:
            return {}
        from cadd_docking.gnina import GninaConfig

        report_stage("docking", summary="GNINA docking of cluster representatives")
        planned = []
        for chunk in chunks:
            if not chunk["usable_manifests"]:
                continue
            if self.config.clustering_pre_docking.enabled:
                manifests = [cluster1.get(chunk["index"], {}).get("representatives_manifest")]
            else:
                manifests = list(chunk["usable_manifests"])
            manifests = [Path(path) for path in manifests if path and Path(path).is_file()]
            if manifests:
                planned.append((chunk, manifests))
        parents = {}
        for (chunk, manifests), share in self._limited_chunks(planned, parents, docking.max_concurrent):
            specs, preparation = [], []
            ligand_inputs: set[Path] = set()
            for manifest, row in ((path, row) for path in manifests for row in _rows(path)):
                metadata = {
                    "parent_pose_id": row["pose_id"],
                    "microstate_id": row["microstate_id"],
                    "ligand_id": row["ligand_id"],
                    "seed": docking.gnina.seed if docking.gnina.seed is not None else "",
                    "chunk_ligands_path": chunk["ligands_path"],
                    "ligand_id_property": self.config.ligand_id_property,
                }
                key = safe_identifier(row["pose_id"])
                runtime = self.config.phase_runtime(docking.compute)
                gnina_settings = docking.gnina.model_dump(mode="json")
                if gnina_settings.get("cpu") is None and runtime["backend"] == "slurm":
                    # GNINA's auto-detection sees every core of the node, not the allocation.
                    gnina_settings["cpu"] = runtime["slurm_cpus_per_task"]
                ligand_path = self.root / "inputs" / "microstates" / f"{safe_identifier(row['microstate_id'])}.sdf"
                ligand_inputs.add(ligand_path)
                try:
                    config = GninaConfig.model_validate(
                        {
                            **gnina_settings,
                            "receptor_path": _resolve(manifest, row["receptor_file"]),
                            "ligand_path": ligand_path,
                            "autobox_ligand_path": _resolve(manifest, row["pose_file"]),
                            **runtime,
                        }
                    )
                except Exception as error:  # noqa: BLE001 - isolate one representative, as Inducia does
                    preparation.append({"key": key, "error": f"{type(error).__name__}: {error}", "metadata": metadata})
                    continue
                specs.append(ChildSpec(key, "docking/gnina", config, metadata))
            parents[chunk["index"]] = self._phase(
                f"gnina-{chunk['index']:04d}", specs, collect_docking, docking.compute,
                inputs=_pose_inputs(manifests) | ligand_inputs,
                max_concurrent=share, preparation_failures=preparation,
                options={"run_posebusters": docking.run_posebusters},
            )
        self._wait(list(parents.values()))
        outputs: dict[int, str] = {}
        for index, parent in parents.items():
            record = self._phase_record(parent)
            chunk_failures = {item["key"]: item for item in self.state["phases"][parent.metadata["cofoldia_phase"]].get("preparation_failures", [])}
            for item in chunk_failures.values():
                failures.setdefault(item["metadata"]["microstate_id"], f"docking preparation: {item['error']}")
            entry = self.state["phases"][parent.metadata["cofoldia_phase"]]
            microstate_of = {child["key"]: child["metadata"]["microstate_id"] for child in entry["children"]}
            for child in record["children"]:
                if child["status"] != JobStatus.COMPLETED.value:
                    failures.setdefault(microstate_of[child["key"]], f"docking: {child.get('error') or 'GNINA failed'}")
            manifest = Path(parent.run_directory) / "results" / DOCKING_MANIFEST
            if manifest.is_file():
                outputs[index] = str(manifest)
            else:
                for microstate_id in set(microstate_of.values()):
                    failures.setdefault(microstate_id, "docking: collector produced no pose manifest")
        return outputs

    # ------------------------------------------------------------------ graph mechanics

    def _limited_chunks(
        self,
        planned: list[tuple[dict[str, Any], _ChunkPlan]],
        parents: dict[int, Job],
        limit: int | None,
    ) -> Iterator[tuple[tuple[dict[str, Any], _ChunkPlan], int | None]]:
        """Yield chunk plans while reserving a combined limit on active array slots."""
        if not planned:
            return
        if limit is None:
            yield from ((item, None) for item in planned)
            return
        width = min(len(planned), limit)
        share = limit // width
        active: dict[str, Job] = {}
        for chunk, payload in planned:
            if len(active) == width:
                completed = self._wait(list(active.values()), until_one_finishes=True)
                for job_id in completed:
                    del active[job_id]
            yield (chunk, payload), share
            parent = parents[chunk["index"]]
            active[parent.id] = parent

    def _phase(
        self,
        name: str,
        specs: list[ChildSpec],
        collect: Callable[..., Result],
        compute: Any,
        *,
        inputs: list[str | Path] = (),
        max_concurrent: int | None = None,
        options: dict[str, Any] | None = None,
        overrides: dict[str, Any] | None = None,
        preparation_failures: list[dict[str, Any]] = (),
    ) -> Job:
        """Create (or reload) one phase graph, persist it, then submit it.

        The collector config carries the phase's full compute profile, because core
        submits a phase's child array with the finalizer's scheduler profile. A phase
        whose recorded inputs changed (for example after a resumed prediction chunk)
        is superseded by a new generation instead of being reused.
        """
        assert self.root is not None
        fingerprint = _fingerprint(inputs)
        entry = self.state["phases"].get(name)
        if entry is not None and entry.get("inputs_fingerprint", fingerprint) != fingerprint:
            logger.info("Inputs of phase %s changed since it was planned; creating a new generation", name)
            self.state.setdefault("superseded", []).append({"name": name, **entry})
            del self.state["phases"][name]
            atomic_write_json(self.root / STATE_FILE, self.state)
            entry = None
        generation = sum(1 for item in self.state.get("superseded", []) if item["name"] == name)
        directory_name = name if generation == 0 else f"{name}-g{generation + 1}"
        collector_config = BaseConfig.model_validate(
            self.config.phase_runtime(compute, run_directory=self.root / "phases" / directory_name,
                                      job_name=f"{self.config.job_name or 'cofoldia'}-{name}",
                                      **(overrides or {}))
        )
        if entry is not None:
            # Children and collector keep the backend recorded when the phase was planned.
            collector_config.backend = Job.from_metadata_dict(
                json.loads((Path(entry["run_directory"]) / "metadata.json").read_text())
            ).backend
        if entry is None or not entry.get("planned", True):
            entry = self._create_phase(name, directory_name, specs, collector_config, options or {},
                                       fingerprint, list(preparation_failures), entry)
        parent = Job.from_metadata_dict(json.loads((Path(entry["run_directory"]) / "metadata.json").read_text()))
        children, tasks = [], []
        for item in entry["children"]:
            tool = _tool(item["tool"])
            config = tool.config_cls.model_validate(item["config"])
            child = Job.from_metadata_dict(json.loads((Path(item["run_directory"]) / "metadata.json").read_text()))
            children.append(child)
            tasks.append(Task(child, config, tool.workflow_cls(config).run, input_ports=tuple(tool.plugin.input_ports)))
        finalizer = Task(parent, collector_config, Collector(collect, collector_config, children),
                         dependencies=tuple(children), require_success=False)
        bulk = None
        if collector_config.backend == "slurm" and len(children) > 1:
            bulk = {"max_concurrent": max_concurrent, "task_limit": collector_config.distribution.array_task_limit}
        submit_task_graph(parent, tasks, finalizer, bulk_options=bulk)
        return parent

    def _create_phase(
        self,
        name: str,
        directory_name: str,
        specs: list[ChildSpec],
        collector_config: BaseConfig,
        options: dict[str, Any],
        fingerprint: str,
        preparation_failures: list[dict[str, Any]],
        entry: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Register the phase parent, then each child, persisting after every step."""
        assert self.root is not None
        if entry is None:
            directory = self.root / "phases" / directory_name
            directory.mkdir(parents=True, exist_ok=True)
            parent = Job(
                id=uuid4().hex,
                tool_name=self.tool_name,
                backend=collector_config.backend,
                run_directory=directory,
                metadata={
                    "section": self.section,
                    "job_name": collector_config.job_name,
                    "cofoldia_phase": name,
                    "cofoldia_options": options,
                    "parent_job_id": self.job.id,
                },
            )
            persist_config(collector_config, directory)
            parent.save_metadata(directory / "metadata.json")
            record_job(parent, registry_path=self.config.registry_path)
            self.job.metadata.setdefault("child_job_ids", []).append(parent.id)
            self.job.metadata.setdefault("child_run_directories", {})[parent.id] = str(directory)
            self.job.save_metadata(self.root / "metadata.json")
            record_job(self.job, registry_path=self.config.registry_path)
            entry = {"run_directory": str(directory), "job_id": parent.id, "children": [],
                     "preparation_failures": preparation_failures, "inputs_fingerprint": fingerprint,
                     "planned": False}
            self.state["phases"][name] = entry
            atomic_write_json(self.root / STATE_FILE, self.state)
        directory = Path(entry["run_directory"])
        done = {item["key"] for item in entry["children"]} | {item["key"] for item in entry["preparation_failures"]}
        for spec in specs:
            if spec.key in done:
                continue
            spec.config.run_directory = directory / spec.key
            tool = _tool(spec.tool)
            try:
                child = prepare_workflow_job(tool.workflow_cls(spec.config), spec.config, backend_name=spec.config.backend)
            except Exception as error:
                logger.exception("Preparation of %s/%s failed", name, spec.key)
                entry["preparation_failures"].append(
                    {"key": spec.key, "error": f"{type(error).__name__}: {error}", "metadata": spec.metadata}
                )
            else:
                child.metadata["cofoldia"] = {**spec.metadata, "key": spec.key, "phase": name}
                child.save_metadata(Path(child.run_directory) / "metadata.json")
                record_job(child, registry_path=self.config.registry_path)
                entry["children"].append(
                    {
                        "key": spec.key,
                        "tool": spec.tool,
                        "job_id": child.id,
                        "run_directory": str(child.run_directory),
                        "config": spec.config.model_dump(mode="json"),
                        "metadata": spec.metadata,
                    }
                )
            # Persisted before submission: resume reuses these identities and configs.
            atomic_write_json(self.root / STATE_FILE, self.state)
        entry["planned"] = True
        atomic_write_json(self.root / STATE_FILE, self.state)
        return entry

    def _wait(self, parents: list[Job], *, until_one_finishes: bool = False) -> set[str]:
        settings = self.config.orchestration
        deadline = time.monotonic() + settings.wait_timeout_seconds if settings.wait_timeout_seconds else None
        pending = {parent.id: parent for parent in parents}
        completed: set[str] = set()
        while pending:
            if read_state(self.job).get("phase") == "cancelled":
                raise InterruptedError("Cofoldia cancellation requested")
            for identifier, parent in list(pending.items()):
                current = get_job(identifier, registry_path=self.config.registry_path) or parent
                try:
                    current = refresh_job_status(current, registry_path=self.config.registry_path)
                except Exception:
                    logger.warning("Status refresh of phase %s failed; retrying", identifier, exc_info=True)
                    continue
                if current.status in TERMINAL or read_task_result(current) is not None:
                    pending.pop(identifier)
                    completed.add(identifier)
            if not pending or (until_one_finishes and completed):
                break
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Phase monitoring timed out; science remains registered and can be resumed")
            time.sleep(settings.poll_interval_seconds)
        return completed

    @staticmethod
    def _phase_record(parent: Job) -> dict[str, Any]:
        path = Path(parent.run_directory) / "results" / PHASE_RECORD
        if not path.is_file():
            return {"children": []}
        return json.loads(path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ hypotheses
    def _hypotheses(
        self,
        chunks: list[dict[str, Any]],
        cluster1: dict[int, dict[str, str]],
        docking: dict[int, str],
        cluster2: dict[int, dict[str, str]],
    ) -> dict[int, dict[str, Any]]:
        """Final hypotheses per chunk from the last enabled phase (absolute paths)."""
        c1_of: dict[str, str] = {}
        for paths in cluster1.values():
            membership = paths.get("membership")
            if membership and Path(membership).is_file():
                c1_of.update({row["pose_id"]: row.get("cluster_id", "") for row in _rows(Path(membership))})
        result: dict[int, dict[str, Any]] = {}
        for chunk in chunks:
            index = chunk["index"]
            if self.config.clustering_post_docking.enabled and index in cluster2:
                source = cluster2[index].get("representatives_manifest")
                rows = _rows(Path(source)) if source and Path(source).is_file() else []
                stage = "cluster2"
            elif self.config.docking.enabled and index in docking:
                source = docking[index]
                rows = [row for row in _rows(Path(source)) if row.get("qc_class") in {"plausible", "repairable"}]
                stage = "docking"
            elif self.config.clustering_pre_docking.enabled and index in cluster1:
                source = cluster1[index].get("representatives_manifest")
                rows = _rows(Path(source)) if source and Path(source).is_file() else []
                stage = "cluster1"
            else:
                rows = []
                for manifest in chunk["usable_manifests"]:
                    rows.extend({**row, "_source": manifest} for row in _rows(Path(manifest)))
                source = None
                stage = "prediction"
            records = []
            sources = sorted({str(row.get("_source") or source) for row in rows})
            for row in rows:
                row_source = Path(row.pop("_source", None) or source)
                record = {column: row.get(column, "") for column in HYPOTHESIS_COLUMNS}
                if stage == "cluster2":
                    record["cluster_post_docking_id"] = row.get("cluster_id", "")
                    record["cluster_size"] = row.get("cluster_size", "")
                    record["cluster_support"] = row.get("cluster_support", "")
                lineage = row.get("parent_id") or row["pose_id"]
                record["cluster_pre_docking_id"] = c1_of.get(row["pose_id"]) or c1_of.get(lineage, "")
                for column in PATH_COLUMNS:
                    value = row.get(column, "")
                    record[column] = str(_resolve(row_source, value)) if value else ""
                record["source_record_index"] = row.get("source_record_index", "")
                records.append(record)
            result[index] = {"sources": sources, "rows": records}
        return result

    def _minimization_phase(
        self, chunks: list[dict[str, Any]], hypotheses: dict[int, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        """One md/minimize job per final hypothesis; failures keep the unminimized hypothesis."""
        phase = self.config.minimization
        if not phase.enabled:
            return {}
        from cadd_md.minimize import MinimizeConfig

        report_stage("minimization", summary="OpenMM minimization of the final hypotheses")
        runtime = self.config.phase_runtime(phase.compute)
        settings = phase.settings.model_dump(mode="json")
        if settings.get("platform", "CPU") == "CPU":
            settings["cpu_threads"] = int(runtime["slurm_cpus_per_task"] or 1)
        planned = [(chunk, hypotheses[chunk["index"]]) for chunk in chunks
                   if hypotheses.get(chunk["index"], {}).get("rows")]
        ligand_parameters: dict[str, dict[str, str]] = {}
        if phase.ligand_parameters == "per_microstate":
            ligand_parameters = self._ligand_parameter_phase(planned, runtime)
        parents: dict[int, Job] = {}
        validated_receptors: set[Path] = set()
        unparameterized: dict[str, dict[str, Any]] = {}
        for (chunk, entry), share in self._limited_chunks(planned, parents, phase.max_concurrent):
            specs, preparation = [], []
            for row in entry["rows"]:
                key = safe_identifier(row["pose_id"])
                metadata = {"pose_id": row["pose_id"], "microstate_id": row["microstate_id"],
                            "ligand_id": row["ligand_id"]}
                parameters = ligand_parameters.get(row["microstate_id"], {})
                if phase.ligand_parameters == "per_microstate" and not parameters.get("manifest"):
                    # The microstate's parameterization failed: no minimization, reason kept.
                    unparameterized[row["pose_id"]] = {
                        "status": "failed",
                        "error": f"ligand parameterization: {parameters.get('error', 'no committed result')}",
                    }
                    continue
                try:
                    receptor = Path(row["receptor_file"])
                    if receptor not in validated_receptors:
                        validate_histidine_numbering(receptor, self.config.protein_chains)
                        validated_receptors.add(receptor)
                    config = MinimizeConfig.model_validate(
                        {
                            **settings,
                            "protein_pdb_path": receptor,
                            "ligand_path": self._single_record(row, key),
                            # Predicted receptors omit the chain-terminal OXT.
                            "terminal_oxt": "reconstruct",
                            "ligand_parameters_path": parameters.get("manifest"),
                            **runtime,
                        }
                    )
                except Exception as error:  # noqa: BLE001 - one hypothesis, reported and kept unminimized
                    preparation.append({"key": key, "error": f"{type(error).__name__}: {error}", "metadata": metadata})
                    continue
                specs.append(ChildSpec(key, "md/minimize", config, metadata))
            parents[chunk["index"]] = self._phase(
                f"minimize-{chunk['index']:04d}", specs, collect_children, phase.compute,
                inputs=_pose_inputs(entry["sources"]), max_concurrent=share, preparation_failures=preparation,
            )
        self._wait(list(parents.values()))
        outcomes: dict[str, dict[str, Any]] = dict(unparameterized)
        for parent in parents.values():
            entry = self.state["phases"][parent.metadata["cofoldia_phase"]]
            for item in entry.get("preparation_failures", []):
                outcomes[item["metadata"]["pose_id"]] = {"status": "failed", "error": f"preparation: {item['error']}"}
            results = {child["key"]: child for child in self._phase_record(parent)["children"]}
            for child in entry["children"]:
                pose_id = child["metadata"]["pose_id"]
                if result := results.get(child["key"]):
                    outcomes[pose_id] = _minimization_outcome(result, Path(child["run_directory"]) / "results")
        return outcomes

    def _ligand_parameter_phase(
        self, planned: list[tuple[dict[str, Any], dict[str, Any]]], runtime: dict[str, Any]
    ) -> dict[str, dict[str, str]]:
        """md/ligand-parameters once per microstate with hypotheses (per chunk graph).

        The parameterization input is the authoritative microstate rebuilt exactly as
        hypothesis poses are built (authoritative heavy atoms, hydrogens added by
        RDKit), so every pose of the microstate has the same ordered graph and can
        reuse the parameters. Charges come from the authoritative conformer.

        Returns:
            dict: Microstate id to ``{"manifest": path}`` or ``{"error": reason}``.
        """
        from cadd_md.ligand_parameters import LigandParametersConfig

        phase = self.config.minimization
        report_stage("ligand_parameters", summary="GAFF2/AM1-BCC parameters once per microstate")
        assert self.root is not None
        parents: dict[int, Job] = {}
        results: dict[str, dict[str, str]] = {}
        for (chunk, entry), share in self._limited_chunks(planned, parents, phase.max_concurrent):
            wanted = list(dict.fromkeys(row["microstate_id"] for row in entry["rows"]))
            microstates = {
                m.microstate_id: m
                for m in load_microstates(Path(chunk["ligands_path"]), id_property=self.config.ligand_id_property)
            }
            specs, preparation = [], []
            for microstate_id in wanted:
                key = safe_identifier(microstate_id)
                metadata = {"microstate_id": microstate_id}
                try:
                    config = LigandParametersConfig.model_validate(
                        {"ligand_path": self._parameterization_input(microstates[microstate_id], key),
                         "lig_resname": "LIG", **runtime}
                    )
                except Exception as error:  # noqa: BLE001 - one microstate, reported
                    preparation.append({"key": key, "error": f"{type(error).__name__}: {error}", "metadata": metadata})
                    continue
                specs.append(ChildSpec(key, "md/ligand-parameters", config, metadata))
            parents[chunk["index"]] = self._phase(
                f"ligparams-{chunk['index']:04d}", specs, collect_children, phase.compute,
                inputs=[spec.config.ligand_path for spec in specs], max_concurrent=share,
                preparation_failures=preparation,
            )
        self._wait(list(parents.values()))
        for parent in parents.values():
            entry = self.state["phases"][parent.metadata["cofoldia_phase"]]
            for item in entry.get("preparation_failures", []):
                results[item["metadata"]["microstate_id"]] = {"error": f"preparation: {item['error']}"}
            committed = {child["key"]: child for child in self._phase_record(parent)["children"]}
            for child in entry["children"]:
                microstate_id = child["metadata"]["microstate_id"]
                record = committed.get(child["key"], {})
                manifest = record.get("paths", {}).get("ligand_parameters")
                if record.get("status") == JobStatus.COMPLETED.value and manifest and Path(manifest).is_file():
                    results[microstate_id] = {"manifest": str(manifest)}
                else:
                    results[microstate_id] = {"error": record.get("error") or "md/ligand-parameters produced no result"}
        return results

    def _parameterization_input(self, microstate: Microstate, key: str) -> Path:
        """Authoritative microstate with the atom order of its hypothesis poses (content-addressed)."""
        from rdkit import Chem

        assert self.root is not None
        molecule = Chem.AddHs(Chem.RemoveHs(microstate.molecule()), addCoords=True)
        molecule.SetProp("_Name", microstate.microstate_id)
        block = Chem.MolToMolBlock(molecule, forceV3000=molecule.GetNumAtoms() > 999) + "$$$$\n"
        data = block.encode("utf-8")
        path = self.root / "inputs" / "ligand_parameters" / hashlib.sha256(data).hexdigest()[:16] / f"{key}.sdf"
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.pending")
            temporary.write_bytes(data)
            temporary.replace(path)
        return path

    def _with_minimization(self, row: dict[str, Any], minimization: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """One hypothesis with its minimization outcome (absolute paths)."""
        enabled = self.config.minimization.enabled
        record = dict(row)
        outcome = minimization.get(row["pose_id"], {}) if enabled else {}
        for column in MINIMIZATION_COLUMNS:
            record[column] = outcome.get(column, "")
        record["minimization_status"] = outcome.get("status", "failed" if enabled else "not_run")
        record["minimization_error"] = outcome.get("error", "" if not enabled or outcome else
                                                   "hypothesis was not minimized")
        return record

    def _post_minimization_phase(
        self,
        chunks: list[dict[str, Any]],
        hypotheses: dict[int, dict[str, Any]],
        minimization: dict[str, dict[str, Any]],
        failures: dict[str, str],
    ) -> dict[int, dict[str, dict[str, Any]]]:
        """Cluster #3: md/cluster-complexes on the hypotheses after minimization.

        Each hypothesis enters with the coordinates it is reported with (minimized
        structures when minimization produced them, else its unminimized ones), so
        microstates whose minimizations failed keep their hypotheses.

        Returns:
            dict: Per chunk, pose id to its cluster-#3 assignment (``cluster_id``,
            ``cluster_size``, ``cluster_support``, ``representative``, ``coordinates``).
            Chunks absent from the result were not clustered.
        """
        phase = self.config.clustering_post_minimization
        if not phase.enabled or not self.config.minimization.enabled:
            return {}
        assert self.root is not None
        planned: list[dict[str, Any]] = []
        coordinates: dict[int, dict[str, str]] = {}
        for chunk in chunks:
            rows = hypotheses.get(chunk["index"], {}).get("rows", [])
            if not rows:
                continue
            manifest_rows, used = [], {}
            for row in rows:
                record = self._with_minimization(row, minimization)
                minimized = record["minimization_status"] == "minimized"
                used[row["pose_id"]] = "minimized" if minimized else "unminimized"
                manifest_rows.append(
                    {
                        **{column: record.get(column, "") for column in POST_MINIMIZATION_INPUT_COLUMNS},
                        "cluster_post_minimization_coordinates": used[row["pose_id"]],
                        "pose_file": record["minimized_pose_file"] if minimized else record["pose_file"],
                        "source_record_index": 1 if minimized else record["source_record_index"],
                        "receptor_file": record["minimized_receptor_file"] if minimized else record["receptor_file"],
                        "complex_file": record["minimized_complex_file"] if minimized else record["complex_file"],
                    }
                )
            path = self.root / "inputs" / "cluster3" / f"chunk_{chunk['index']:04d}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            content = _csv_text(
                (*POST_MINIMIZATION_INPUT_COLUMNS, "cluster_post_minimization_coordinates",
                 "pose_file", "source_record_index", "receptor_file", "complex_file"),
                manifest_rows,
            )
            # Rewritten only when it changes, so resumed campaigns reuse completed clustering.
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                temporary = path.with_name(f".{path.name}.pending")
                temporary.write_text(content, encoding="utf-8")
                temporary.replace(path)
            coordinates[chunk["index"]] = used
            planned.append({**chunk, "usable_manifests": [str(path)]})
        outputs = self._cluster_phase("cluster3", phase, planned, lambda chunk: list(chunk["usable_manifests"]),
                                      failures, prefix="c3")
        assignments: dict[int, dict[str, dict[str, Any]]] = {}
        for index, paths in outputs.items():
            membership = paths.get("membership")
            representatives = paths.get("representatives_manifest")
            if not membership or not representatives or not Path(representatives).is_file():
                continue
            support = {row["cluster_id"]: row.get("cluster_support", "") for row in _rows(Path(representatives))}
            chunk_assignments = {}
            for row in _rows(Path(membership)):
                cluster_id = row.get("cluster_id", "")
                chunk_assignments[row["pose_id"]] = {
                    "cluster_id": cluster_id,
                    "cluster_size": row.get("cluster_size", ""),
                    "cluster_support": support.get(cluster_id, ""),
                    # Rows excluded from clustering are kept as their own hypotheses.
                    "representative": row.get("is_representative") in {"1", "True", "true"} or not cluster_id,
                    "coordinates": coordinates[index].get(row["pose_id"], ""),
                }
            assignments[index] = chunk_assignments
        return assignments

    def _single_record(self, row: dict[str, Any], key: str) -> Path:
        """The hypothesis ligand as a one-record SDF (md/minimize reads exactly one molecule)."""
        path = Path(row["pose_file"])
        records = list(iter_sdf_records(path))
        raw_index = row.get("source_record_index")
        if raw_index in (None, "") and len(records) != 1:
            raise ValueError(f"An explicit source_record_index is required for {path}")
        index = int(raw_index) if raw_index not in (None, "") else 1
        if not 1 <= index <= len(records):
            raise ValueError(f"source_record_index {index} is outside 1..{len(records)} for {path}")
        if len(records) == 1:
            return path
        assert self.root is not None
        record = _terminated(records[index - 1]).encode("utf-8")
        digest = hashlib.sha256(record).hexdigest()
        single = self.root / "inputs" / "minimization" / digest / f"{key}.sdf"
        single.parent.mkdir(parents=True, exist_ok=True)
        if not single.is_file() or file_sha256(single) != digest:
            temporary = single.with_name(f".{single.name}.pending")
            temporary.write_bytes(record)
            temporary.replace(single)
        return single

    # ------------------------------------------------------------------ finalize
    def _finalize(
        self,
        chunks: list[dict[str, Any]],
        hypotheses_by_chunk: dict[int, dict[str, Any]],
        minimization: dict[str, dict[str, Any]],
        failures: dict[str, str],
        cluster3: dict[int, dict[str, dict[str, Any]]] | None = None,
    ) -> Result:
        """Commit hypotheses, per-microstate outcomes and coverage (Case A).

        With cluster #3, ``hypotheses.csv`` holds its representatives and
        ``minimized_hypotheses.csv`` every hypothesis that entered it.
        """
        assert self.root is not None
        cluster3 = cluster3 or {}
        report_stage("finalize", summary="Committing hypotheses and coverage")
        output = self.root / "results" / OUTPUT_NAME
        output.mkdir(parents=True, exist_ok=True)
        all_hypotheses: list[dict[str, Any]] = []
        hypotheses: list[dict[str, Any]] = []
        minimized_checksums: dict[str, str] = {}
        for chunk in chunks:
            assignments = cluster3.get(chunk["index"])
            for row in hypotheses_by_chunk.get(chunk["index"], {}).get("rows", []):
                record = self._with_minimization(row, minimization)
                assignment = (assignments or {}).get(row["pose_id"])
                if assignment is not None:
                    record.update(
                        cluster_post_minimization_id=assignment["cluster_id"],
                        cluster_post_minimization_size=assignment["cluster_size"],
                        cluster_post_minimization_support=assignment["cluster_support"],
                        cluster_post_minimization_coordinates=assignment["coordinates"],
                    )
                for column in (*PATH_COLUMNS, *MINIMIZED_PATH_COLUMNS):
                    value = record.get(column, "")
                    record[column] = os.path.relpath(value, output) if value else ""
                try:
                    hashes = {
                        record[column]: file_sha256((output / record[column]).resolve())
                        for column in MINIMIZED_PATH_COLUMNS if record[column]
                    }
                except OSError as error:
                    record.update(dict.fromkeys(MINIMIZATION_COLUMNS, ""))
                    record.update(minimization_status="failed", minimization_error=f"Cannot read minimized artifacts: {error}")
                else:
                    minimized_checksums.update(hashes)
                all_hypotheses.append(record)
                # Unclustered chunks (cluster #3 disabled or failed) keep every hypothesis.
                if assignments is None or assignment is None or assignment["representative"]:
                    hypotheses.append(record)
        clustered = bool(cluster3)
        counts = Counter(row["microstate_id"] for row in hypotheses)
        microstate_rows = []
        for chunk in chunks:
            for microstate_id in chunk["microstates"]:
                ligand = next(m["ligand_id"] for m in self.state["microstates"] if m["microstate_id"] == microstate_id)
                failure = failures.get(microstate_id, "")
                status = "failed" if failure else ("completed" if counts[microstate_id] else "no_valid_pose")
                microstate_rows.append({"microstate_id": microstate_id, "ligand_id": ligand, "chunk": chunk["index"],
                                        "status": status, "failure": failure, "hypotheses": counts[microstate_id]})
        total = len(microstate_rows)
        failed = sorted(row["microstate_id"] for row in microstate_rows if row["status"] == "failed")
        coverage = (total - len(failed)) / total if total else 0.0
        _write_csv(output / "hypotheses.csv", (*HYPOTHESIS_COLUMNS, *MINIMIZATION_COLUMNS), hypotheses)
        if clustered:
            _write_csv(output / "minimized_hypotheses.csv", (*HYPOTHESIS_COLUMNS, *MINIMIZATION_COLUMNS),
                       all_hypotheses)
        _write_csv(output / "microstates.csv", MICROSTATE_COLUMNS, microstate_rows)
        referenced = {
            value for row in all_hypotheses for column in PATH_COLUMNS
            if (value := row[column])
        }
        atomic_write_json(
            output / "manifest_checksums.json",
            {"algorithm": "sha256", "files": {
                **{name: file_sha256((output / name).resolve()) for name in sorted(referenced)},
                **minimized_checksums,
            }},
        )
        atomic_write_json(
            output / "hypotheses.schema.json",
            {"schema": "cadd_fold.cofoldia_hypotheses", "version": 1, "record_index": "one-based",
             "paths": "relative to this directory; checksummed in manifest_checksums.json"},
        )
        metrics: dict[str, Any] = {
            "microstates_total": total,
            "microstates_failed": len(failed),
            "microstates_without_valid_pose": sum(1 for row in microstate_rows if row["status"] == "no_valid_pose"),
            "coverage": coverage,
            "hypotheses": len(hypotheses),
            "hypotheses_cofolded": sum(1 for row in hypotheses if row["source"] != "gnina"),
            "hypotheses_docked": sum(1 for row in hypotheses if row["source"] == "gnina"),
            "hypotheses_minimized": sum(1 for row in all_hypotheses if row["minimization_status"] == "minimized"),
            "hypotheses_minimization_failed": sum(
                1 for row in all_hypotheses if row["minimization_status"] in {"failed", "quality_rejected"}
            ),
            "hypotheses_minimization_flagged": sum(1 for row in all_hypotheses if row["minimization_flags"]),
        }
        if clustered:
            metrics["hypotheses_before_post_minimization_clustering"] = len(all_hypotheses)
        status = JobStatus.COMPLETED
        if coverage < self.config.campaign.min_coverage:
            status = JobStatus.FAILED
            metrics["error"] = (
                f"Coverage {coverage:.3f} below min_coverage {self.config.campaign.min_coverage}: "
                f"{len(failed)} microstates failed; completed microstates are committed; resume to retry"
            )
        elif not hypotheses:
            status = JobStatus.FAILED
            metrics["error"] = "No usable hypothesis; see microstates.csv and the phase records"
        return Result(
            self.job.id,
            self.tool_name,
            status,
            metrics=metrics,
            paths={
                "hypotheses": output / "hypotheses.csv",
                **({"minimized_hypotheses": output / "minimized_hypotheses.csv"} if clustered else {}),
                "microstates": output / "microstates.csv",
                "manifest_checksums": output / "manifest_checksums.json",
                "state": self.root / STATE_FILE,
            },
            extra={"failed_microstates": [{"microstate_id": m, "reason": failures[m]} for m in failed]},
        )


def resume_inspect(job: Job, config: CofoldiaConfig) -> list:
    """Recovery actions from the persisted phase ledger (no scientific work)."""
    from caddforge.core.job_resume import ResumeTask

    state_path = Path(job.run_directory) / STATE_FILE
    if state_path.is_symlink() or state_path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Cofoldia state exceeds the resume inspection budget")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    evidence = file_sha256(state_path)
    tasks = [ResumeTask(job.id, "coordinator", "continue remaining phases", evidence=evidence)]
    for name, entry in state["phases"].items():
        parent = Job.from_metadata_dict(json.loads((Path(entry["run_directory"]) / "metadata.json").read_text()))
        result = read_task_result(parent)
        action = "reuse completed phase" if result and result.status == JobStatus.COMPLETED else "resubmit incomplete children"
        tasks.append(ResumeTask(parent.id, name, action, evidence=evidence))
    return tasks


def _pose_inputs(manifests: list[str] | list[Path]) -> set[Path]:
    """Files consumed by a phase, including coordinates referenced by its manifests."""
    inputs: set[Path] = set()
    for manifest in map(Path, manifests):
        inputs.add(manifest)
        if manifest.is_file():
            for row in _rows(manifest):
                for column in PATH_COLUMNS:
                    if row.get(column):
                        inputs.add(_resolve(manifest, row[column]))
    return inputs


def _fingerprint(paths: Any) -> str:
    """Identity of a phase's input files (path and content)."""
    resolved = {Path(path).resolve() for path in paths}
    entries = [(str(path), file_sha256(path) if path.is_file() else "missing") for path in sorted(resolved)]
    return hashlib.sha256(json.dumps(entries).encode()).hexdigest()


def _failed_cluster_microstates(membership: str | None) -> set[str] | None:
    """Microstates whose rows a clustering job could not process (None: unknown)."""
    if not membership or not Path(membership).is_file():
        return None
    return {
        row["microstate_id"]
        for row in _rows(Path(membership))
        if row.get("exclusion_kind") in {"group_failed", "unprocessable"} and row.get("microstate_id")
    }


def _terminated(record: str) -> str:
    text = record.rstrip("\r\n")
    return text + "\n" if text.endswith("$$$$") else text + "\n$$$$\n"


def _predict_phase_name(engine: str) -> str:
    """Phase (and directory) name of one engine's prediction graph."""
    return f"predict-{safe_identifier(engine)}"


def _has_rows(path: Path) -> bool:
    return path.is_file() and bool(_rows(path))


def _rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (Path(manifest).parent / path).resolve()


def _csv_text(columns: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    import io

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: "" if row.get(column) is None else row.get(column) for column in columns})
    return buffer.getvalue()


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(f".{path.name}.pending")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: "" if row.get(column) is None else row.get(column) for column in columns})
    temporary.replace(path)


def _minimization_outcome(child: dict[str, Any], results_dir: Path) -> dict[str, Any]:
    """Hypothesis columns from one committed md/minimize child record.

    A strict-quality rejection keeps its finite structures (``quality_rejected``);
    any other failure keeps only the error. Energies are diagnostics of the physical
    model, not affinities.
    """
    paths, metrics = child.get("paths", {}), child.get("metrics", {})
    flags: list[str] = []
    extra: dict[str, Any] = {}
    record_path = paths.get("result_record")
    if record_path and Path(record_path).is_file():
        try:
            extra = json.loads(Path(record_path).read_text(encoding="utf-8")).get("extra", {})
            flags = [str(item.get("code", item)) if isinstance(item, dict) else str(item)
                     for item in extra.get("quality_flags", [])]
        except (OSError, ValueError, AttributeError, TypeError):
            extra = {}
            logger.warning("Unreadable minimization result record %s", record_path, exc_info=True)
    files = {
        "minimized_pose_file": paths.get("minimized_ligand", ""),
        "minimized_receptor_file": paths.get("minimized_protein", ""),
        "minimized_complex_file": paths.get("minimized_complex", ""),
        "minimization_diagnostics_file": paths.get("diagnostics", ""),
    }
    completed = child.get("status") == JobStatus.COMPLETED.value
    rejected = child.get("status") == JobStatus.FAILED.value and extra.get("strict_quality_failed") is True
    if extra.get("retained_scratch") or not (completed or rejected):
        return {"status": "failed", "error": child.get("error") or f"md/minimize {child.get('status', 'MISSING')}"}
    published_root = results_dir.resolve()
    for column, value in files.items():
        if value:
            path = Path(value)
            try:
                if path.resolve().is_relative_to(published_root) and path.is_file() and path.stat().st_size:
                    continue
            except OSError:
                logger.warning("Cannot inspect minimized artifact %s", path, exc_info=True)
        return {"status": "failed", "error": f"Missing persistent minimization artifact: {column}"}

    def value(name: str) -> Any:
        return metrics.get(name, "")

    energy = ""
    if isinstance(value("final_physical_energy_kj_mol"), (int, float)) and isinstance(
        value("initial_physical_energy_kj_mol"), (int, float)
    ):
        energy = value("final_physical_energy_kj_mol") - value("initial_physical_energy_kj_mol")
    return {
        "status": "minimized" if completed else "quality_rejected",
        "error": "" if completed else child.get("error", ""),
        "minimization_convergence": value("convergence_status"),
        "minimization_flags": ";".join(flags),
        "minimization_ligand_rmsd_angstrom": value("ligand_heavy_atom_rmsd_angstrom"),
        "minimization_ligand_max_displacement_angstrom": value("ligand_maximum_displacement_angstrom"),
        "minimization_pocket_backbone_rmsd_angstrom": value("pocket_backbone_heavy_atom_rmsd_angstrom"),
        "minimization_physical_energy_change_kj_mol": energy,
        **files,
    }
