"""``fold/predict``: cofold one receptor with every microstate of a ligand library."""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from caddforge.core.artifact_sync import publish_closed_tree
from caddforge.core.env_cache import (
    PackedEnvironment,
    default_environment_cache_root,
    pack_digest,
    packed_environment,
)
from caddforge.core.execution import default_run_directory, persist_config
from caddforge.core.filesystem import atomic_write_json, copy_verified, file_sha256
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job
from caddforge.core.processes import run_streaming
from caddforge.core.reporting import (
    current_reporter,
    report_advance,
    report_stage,
    reported_workflow,
)
from caddforge.core.result import Result
from caddforge.core.runtime_context import RuntimeContext
from caddforge.core.workflow import Workflow

from ..chemistry import Microstate, load_microstates, map_prediction
from ..engines import (
    BaseEngine,
    ChainInput,
    ComplexRequest,
    EngineAsset,
    EngineError,
    EngineSettingsBase,
    RawPrediction,
    create_engine,
)
from ..manifest import (
    COMMIT_ORDER,
    MICROSTATE_COLUMNS,
    is_usable,
    referenced_files,
    write_csv,
    write_pose_manifests,
)
from ..msa import assign_from_manifest, validate_msa
from ..qc import QCOutcome, classify
from ..runtime import InputChangedError, pack_environment, stage_verified_file
from ..structures import StructureParseError, read_complex, write_receptor_pdb
from ..templates import (
    TEMPLATE_VARIANTS,
    PreparedTemplate,
    TemplateError,
    align_template,
    prepare_templates,
)
from .config import PredictConfig, ProteinChain

LOGGER_NAME = "cadd_fold.predict"
logger = logging.getLogger(LOGGER_NAME)
MAX_REPORTED_MISSING = 1000
MAX_REPORTED_UNASSIGNED = 3
PUBLICATION_ATTEMPTS = 2


@dataclass
class _EngineRun:
    engine: BaseEngine
    version: str
    environment: dict[str, str]
    returncode: int
    predictions: list[RawPrediction]
    expected: set[tuple[str, int, int]] = field(default_factory=set)
    invocations: list[dict[str, Any]] = field(default_factory=list)
    atom_names: dict[str, list[str]] = field(default_factory=dict)


class PredictWorkflow(Workflow):
    """Predict all microstates with each configured engine (one model load per engine)."""

    section = "fold"
    tool_name = "predict"

    def __init__(self, config: PredictConfig, **_compat: Any):
        self.config = config

    def _default_run_directory(self, job_id: str) -> Path:
        return Path(self.config.run_directory or default_run_directory("runs", job_id)).resolve()

    # ------------------------------------------------------------------ preflight
    def preflight(self) -> tuple[list[Microstate], dict[str, Any]]:
        """Validate every input and record the reviewed digests.

        Returns:
            tuple: Authoritative microstates and the reviewed-input record that
            workers enforce (ligand library, MSAs, engine packs, checkpoints).

        Raises:
            ValueError: With an actionable message for the first problem found.
        """
        microstates = load_microstates(self.config.ligands_path, id_property=self.config.ligand_id_property)
        chains, msa_manifest = self._resolve_chains()
        self._require_msas(chains)
        msas: dict[str, str] = {}
        for chain in chains:
            for path in (chain.unpaired_msa_path, chain.paired_msa_path):
                if path is not None:
                    msas[str(path)] = validate_msa(path, chain.sequence)
        templates = self._review_templates()
        engines = []
        for settings in self.config.enabled_engines():
            assets: dict[str, dict[str, Any]] = {}
            for asset in settings.assets():
                path = Path(asset.path)
                if not path.is_file():
                    raise ValueError(f"Engine {settings.engine}: {asset.name} not found: {path}")
                digest, source = _reviewed_asset_digest(asset)
                assets[asset.name] = {
                    "path": str(path),
                    "sha256": digest,
                    "digest_source": source,
                    "size_bytes": path.stat().st_size,
                    "consumed": asset.consumed,
                }
            record = {
                "engine": settings.engine,
                "env_pack_path": str(settings.pack_path),
                "env_pack_sha256": pack_digest(settings.pack_path),
                "assets": assets,
            }
            if "checkpoint" in assets:
                # Flat checkpoint fields keep earlier reviewed-input readers working.
                record.update(
                    checkpoint_path=assets["checkpoint"]["path"],
                    checkpoint_sha256=assets["checkpoint"]["sha256"],
                    checkpoint_digest_source=assets["checkpoint"]["digest_source"],
                )
            engines.append(record)
        reviewed = {
            "ligands": {"path": str(self.config.ligands_path), "sha256": file_sha256(Path(self.config.ligands_path))},
            "msas": msas,
            "msa_manifest": msa_manifest,
            "templates": templates,
            "engines": engines,
        }
        return microstates, reviewed

    def _resolve_chains(self) -> tuple[list[ProteinChain], dict[str, Any] | None]:
        """Resolve per-chain alignments from the MSA manifest, on copies of the chains.

        The configured chains are deliberately never modified. Resolved
        assignments have to survive persistence and rebuilding of the config
        (Cofoldia rebuilds every worker config from its recorded phase spec), so
        they are recovered from the manifest wherever they are needed instead of
        from mutated in-memory state.

        Returns:
            tuple: Resolved chain copies and the reviewed manifest record
            (``None`` when no manifest is configured).

        Raises:
            MSAError: If the manifest is unsupported or lacks a required MSA.
        """
        chains = [chain.model_copy(deep=True) for chain in self.config.protein_chains]
        if self.config.msa_manifest_path is None:
            return chains, None
        digest, assignments = assign_from_manifest(chains, self.config.msa_manifest_path)
        record = {"path": str(self.config.msa_manifest_path), "sha256": digest, "assignments": assignments}
        return chains, record

    def _require_msas(self, chains: list[ProteinChain]) -> None:
        """Enforce ``msa.on_missing`` wherever requests are built, not only at submission.

        Raises:
            ValueError: If ``fail`` is configured and a chain has no alignment.
        """
        if self.config.msa.on_missing != "fail":
            return
        for chain in chains:
            if chain.unpaired_msa_path is None:
                raise ValueError(
                    f"Chain {','.join(chain.chain_ids)} has no unpaired_msa_path; provide one "
                    "or set msa.on_missing: single_sequence"
                )

    def _verified_chains(self, reviewed: dict[str, Any]) -> list[ProteinChain]:
        """Recover the reviewed alignment assignments and check them before predicting.

        Returns:
            list: Chains whose alignments match the reviewed record.

        Raises:
            InputChangedError: If the manifest changed after review, or if a
                reviewed alignment reaches no chain.
            ValueError: If a required alignment is missing.
        """
        chains, manifest = self._resolve_chains()
        expected = reviewed.get("msa_manifest")
        if (manifest is None) != (expected is None):
            raise InputChangedError(
                "MSA manifest configuration differs from the reviewed record "
                f"(configured: {manifest is not None}, reviewed: {expected is not None})"
            )
        if manifest is not None and manifest["sha256"] != expected["sha256"]:
            raise InputChangedError(
                f"MSA manifest {manifest['path']} changed after review "
                f"(sha256 {manifest['sha256']}, reviewed {expected['sha256']})"
            )
        self._require_msas(chains)
        assigned = {str(path) for chain in chains
                    for path in (chain.unpaired_msa_path, chain.paired_msa_path) if path is not None}
        unassigned = sorted(set(reviewed.get("msas") or {}) - assigned)
        if unassigned:
            raise InputChangedError(
                f"{len(unassigned)} reviewed alignments are assigned to no chain and would be ignored: "
                f"{unassigned[:MAX_REPORTED_UNASSIGNED]}"
            )
        return chains

    def _review_templates(self) -> list[dict[str, Any]]:
        """Align every configured template to its chain and record its reviewed digest.

        Raises:
            ValueError: For a missing, unreadable or non-matching template.
        """
        records: list[dict[str, Any]] = []
        for index, chain in enumerate(self.config.protein_chains):
            for spec in chain.templates:
                if not spec.path.is_file():
                    raise ValueError(f"Template {spec.path} not found (chain {','.join(chain.chain_ids)})")
                try:
                    alignment = align_template(spec, chain.sequence)
                except TemplateError as error:
                    raise ValueError(f"Chain {','.join(chain.chain_ids)}: {error}") from error
                records.append(
                    {"entity_index": index, "path": str(spec.path), "sha256": file_sha256(spec.path),
                     **alignment.record()}
                )
        return records

    def _prepare_templates(self, reviewed: dict[str, Any], output: Path) -> dict[int, tuple[PreparedTemplate, ...]]:
        """Retain each reviewed template, verify its digest and write its normalized variants.

        Returns:
            dict: Entity index to its prepared templates, in configuration order.

        Raises:
            InputChangedError: If a template differs from the reviewed one.
        """
        configured = [(index, spec) for index, chain in enumerate(self.config.protein_chains)
                      for spec in chain.templates]
        records = reviewed.get("templates") or []
        if len(records) != len(configured):
            raise InputChangedError(
                f"{len(configured)} templates are configured but {len(records)} were reviewed at submission"
            )
        root = output / "inputs" / "templates"
        prepared: dict[int, list[PreparedTemplate]] = {}
        for (index, spec), record in zip(configured, records):
            if record["entity_index"] != index or record["path"] != str(spec.path):
                raise InputChangedError(f"Template {spec.path} does not match the reviewed template record")
            retained = root / "source" / f"{record['sha256'][:16]}_{spec.path.name}"
            retained.parent.mkdir(parents=True, exist_ok=True)
            copy_verified(spec.path, retained)
            digest = file_sha256(retained)
            if digest != record["sha256"]:
                raise InputChangedError(
                    f"Template {spec.path} changed after review (sha256 {digest}, reviewed {record['sha256']})"
                )
            chain = self.config.protein_chains[index]
            (template,) = prepare_templates(
                [spec.model_copy(update={"path": retained})], chain.sequence, chain.chain_ids[0],
                root / "normalized", variants=TEMPLATE_VARIANTS,
            )
            prepared.setdefault(index, []).append(template)
            logger.info(
                "Template %s for chain %s: identity %.3f over %.1f%% of the sequence",
                spec.path.name, ",".join(chain.chain_ids), template.alignment.identity,
                100 * template.alignment.coverage,
            )
        return {index: tuple(items) for index, items in prepared.items()}

    def prepare_job(self) -> Job:
        """Validate inputs, then create and register the job with reviewed digests."""
        microstates, reviewed = self.preflight()
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id)
        if (run_dir / "results" / "predict").exists():
            raise ValueError("Prediction outputs already exist in run_directory; choose a fresh directory")
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={
                "section": self.section,
                "job_name": self.config.job_name,
                "microstates": len(microstates),
                "engines": [engine.engine for engine in self.config.enabled_engines()],
                "reviewed_inputs": reviewed,
            },
        )
        persist_config(self.config, run_dir)
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    # ------------------------------------------------------------------ execution
    @reported_workflow(LOGGER_NAME)
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Run engines, map ligand chemistry, run QC and commit the pose manifest."""
        assert context is not None  # supplied by reported_workflow
        run_dir = Path(job.run_directory).resolve()
        published = run_dir / "results" / "predict"
        work = context.scratch_subdir(f"cadd_fold_predict_{job.id}")
        output, commit = work / "out", work / "commit"
        output.mkdir(parents=True, exist_ok=True)
        commit.mkdir(parents=True, exist_ok=True)
        metrics: dict[str, float | int | str] = {}
        extra: dict[str, Any] = {}
        status = JobStatus.FAILED
        rows: list[dict[str, Any]] = []

        try:
            report_stage("inputs", summary="Verifying reviewed inputs")
            reviewed = job.metadata.get("reviewed_inputs")
            if not reviewed:
                logger.warning("No reviewed-input record; reviewing inputs now")
                _, reviewed = self.preflight()
            microstates = self._retain_ligands(reviewed, output)
            chains = self._verified_chains(reviewed)
            templates = self._prepare_templates(reviewed, output)
            requests = self._requests(chains, microstates, reviewed, templates)
            cache_root = self.config.engine_env_cache_dir or default_environment_cache_root(
                context.scratch_dir if context.allocated_runtime else None
            )
            runs = [
                self._run_engine(settings, record, requests, work, output, cache_root, context, run_dir)
                for settings, record in zip(self.config.enabled_engines(), reviewed["engines"])
            ]
            workers = self.config.qc.workers or context.cpus_per_task
            rows = self._process(runs, requests, output, workers)
            microstate_rows, metrics, extra, status = self._outcome(runs, requests, rows)
            write_pose_manifests(commit, rows, allow_partial_ensemble=self.config.allow_partial_ensemble)
            write_csv(commit / "microstates.csv", MICROSTATE_COLUMNS, microstate_rows)
            atomic_write_json(commit / "provenance.json", self._provenance(chains, reviewed, runs))
        except Exception as error:
            logger.exception("Prediction failed")
            metrics["error"] = f"{type(error).__name__}: {error}"
            extra["error"] = metrics["error"]
            status = JobStatus.FAILED

        report_stage("publication", summary="Publishing verified prediction outputs")
        committed, publication_error = self._publish(output, commit, published, rows)
        if publication_error is not None:
            context.retain_scratch("Prediction outputs not fully published")
            extra["retained_scratch"] = str(work)
            extra["publication_error"] = publication_error
            metrics["error"] = f"Output publication incomplete ({publication_error}); recover from retained scratch"
            status = JobStatus.FAILED
        else:
            if not context.allocated_runtime:
                # Local scratch is the run directory; allocated scratch is
                # released by the framework after all persistence succeeds.
                shutil.rmtree(work, ignore_errors=True)
            context.request_scratch_cleanup()

        paths: dict[str, Path] = {"predictions_dir": published}
        for key, name in (
            ("pose_manifest", "pose_manifest.csv"),
            ("usable_pose_manifest", "usable_pose_manifest.csv"),
            ("pose_manifest_schema", "pose_manifest.schema.json"),
            ("manifest_checksums", "manifest_checksums.json"),
            ("microstates", "microstates.csv"),
            ("provenance", "provenance.json"),
        ):
            if name in committed:
                paths[key] = published / name
        return Result(job.id, self.tool_name, status, metrics=metrics, paths=paths, extra=extra)

    # ------------------------------------------------------------------ inputs
    def _retain_ligands(self, reviewed: dict[str, Any], output: Path) -> list[Microstate]:
        """Copy the library, verify the reviewed digest and parse the retained copy."""
        library = output / "inputs" / "ligands.sdf"
        library.parent.mkdir(parents=True, exist_ok=True)
        copy_verified(Path(self.config.ligands_path), library)
        digest = file_sha256(library)
        if digest != reviewed["ligands"]["sha256"]:
            raise InputChangedError(
                f"Ligand library {self.config.ligands_path} changed after review "
                f"(sha256 {digest}, reviewed {reviewed['ligands']['sha256']})"
            )
        return load_microstates(library, id_property=self.config.ligand_id_property)

    def _requests(
        self,
        chains: list[ProteinChain],
        microstates: list[Microstate],
        reviewed: dict[str, Any],
        templates: dict[int, tuple[PreparedTemplate, ...]] | None = None,
    ) -> list[ComplexRequest]:
        msas = reviewed["msas"]
        templates = templates or {}
        inputs = tuple(
            ChainInput(
                chain_ids=tuple(chain.chain_ids),
                sequence=chain.sequence,
                unpaired_msa=Path(chain.unpaired_msa_path) if chain.unpaired_msa_path else None,
                paired_msa=Path(chain.paired_msa_path) if chain.paired_msa_path else None,
                unpaired_msa_sha256=msas.get(str(chain.unpaired_msa_path)) if chain.unpaired_msa_path else None,
                paired_msa_sha256=msas.get(str(chain.paired_msa_path)) if chain.paired_msa_path else None,
                templates=templates.get(index, ()),
            )
            for index, chain in enumerate(chains)
        )
        # Chains without an MSA fall back to their query sequence; MSAs of the
        # other chains are still used. Only an all-missing set disables MSAs.
        use_msas = any(chain.unpaired_msa is not None for chain in inputs)
        ligand_chain = self.config.ligand_chain_id()
        return [
            ComplexRequest(
                query_id=f"q{index:05d}",
                microstate=microstate,
                chains=inputs,
                ligand_chain=ligand_chain,
                pocket=self.config.pocket(),
                use_msas=use_msas,
            )
            for index, microstate in enumerate(microstates, start=1)
        ]

    # ------------------------------------------------------------------ engine
    @staticmethod
    def _verify_staged_msas(engine: BaseEngine, requests: list[ComplexRequest]) -> None:
        """Fail before inference if a requested alignment reached no native input.

        Engines may decline cross-chain pairing (they record that as an
        unsupported input), so only the unpaired alignments that decide
        ``use_msas`` are required here.

        Raises:
            InputChangedError: If a requested unpaired alignment was not staged.
        """
        expected = {
            str(path)
            for request in requests if request.use_msas
            for chain in request.chains
            if (path := chain.unpaired_msa) is not None
        }
        missing = sorted(expected - {str(item.source) for item in engine.staged_msas})
        if missing:
            raise InputChangedError(
                f"Engine {engine.engine_id}: {len(missing)} requested alignments were not staged for "
                f"inference: {missing[:MAX_REPORTED_UNASSIGNED]}"
            )

    @staticmethod
    def _stage_assets(
        settings: EngineSettingsBase, record: dict[str, Any], cache_root: Path
    ) -> tuple[dict[str, Path], dict[str, str]]:
        """Stage consumed assets into the node-local cache and verify every reviewed digest."""
        reviewed = _asset_records(record)
        assets: dict[str, Path] = {}
        digests: dict[str, str] = {}
        for asset in settings.assets():
            entry = reviewed.get(asset.name)
            if entry is None:
                raise InputChangedError(f"Engine {settings.engine}: {asset.name} was not reviewed at submission")
            if asset.consumed:
                path = stage_verified_file(Path(asset.path), entry["sha256"], cache_root / "files")
            else:
                # Present for the engine's own checks but never loaded: link it in place.
                path = Path(asset.path)
                size = entry.get("size_bytes")
                if not path.is_file() or (size is not None and path.stat().st_size != size):
                    raise InputChangedError(
                        f"Engine {settings.engine}: {asset.name} {path} is missing or changed size after review"
                    )
            assets[asset.name] = path
            digests[asset.name] = entry["sha256"]
        return assets, digests

    def _run_engine(
        self,
        settings: EngineSettingsBase,
        record: dict[str, Any],
        requests: list[ComplexRequest],
        work: Path,
        output: Path,
        cache_root: Path,
        context: RuntimeContext,
        run_dir: Path,
    ) -> _EngineRun:
        engine_id = settings.engine  # type: ignore[attr-defined]
        report_stage(f"{engine_id}_assets", summary="Staging and verifying model parameters")
        assets, digests = self._stage_assets(settings, record, cache_root)
        engine = create_engine(settings, assets, digests)
        engine_root = output / "engine" / engine_id
        engine_work = work / "engine" / engine_id
        native_out = engine_root / "outputs" if self.config.keep_engine_outputs else engine_work / "outputs"
        # Live logs: written to persistent storage locally; synchronized from
        # scratch on allocated workers. Scratch is released by the framework.
        live_logs = (work / "logs") if context.allocated_runtime else (run_dir / "logs")
        live_logs.mkdir(parents=True, exist_ok=True)
        reporter = current_reporter()
        report_stage(f"{engine_id}_environment", summary="Acquiring verified engine environment")
        logs: list[tuple[Path, Path]] = []
        invocation_records: list[dict[str, Any]] = []
        returncode = 0
        with packed_environment(
            Path(settings.pack_path), cache_root, expected_sha256=record["env_pack_sha256"]
        ) as environment:
            engine.prepare(engine_work, cache_root)
            env = self._engine_environment(environment, engine.environment_variables(engine_work), context)
            version = self._engine_version(engine, environment, env, engine_work)
            if any(not request.use_msas and any(chain.paired_msa is not None for chain in request.chains)
                   for request in requests):
                engine.note_unsupported(
                    "cross-chain MSA pairing: no unpaired alignments are available; single sequences are used"
                )
            if not engine.capabilities().templates and any(chain.templates for request in requests
                                                           for chain in request.chains):
                engine.note_unsupported("structural templates: the engine accepts none; predicted without them")
            inputs = engine.write_inputs(requests, engine_root / "inputs")
            self._verify_staged_msas(engine, requests)
            atom_names = self._engine_atom_names(engine_id, environment, env, engine_work, engine_root, requests)
            native_out.mkdir(parents=True, exist_ok=True)
            invocations = engine.invocations(environment, inputs, native_out)
            for invocation in invocations:
                suffix = f".{invocation.name}" if invocation.name else ""
                stdout_log = live_logs / f"{engine_id}{suffix}.stdout.log"
                stderr_log = live_logs / f"{engine_id}{suffix}.stderr.log"
                logs.append((stdout_log, stderr_log))
                if reporter is not None:
                    for stream, source in (("stdout", stdout_log), ("stderr", stderr_log)):
                        reporter.register_log(
                            run_dir / "logs" / source.name,
                            label=f"{engine_id}{' ' + invocation.name if invocation.name else ''} {stream}",
                            stream=stream,
                            source=source if context.allocated_runtime else None,
                        )
            report_stage(
                f"{engine_id}_inference",
                total=len(invocations),
                unit="model loads",
                summary=f"Predicting {len(requests)} complexes in {len(invocations)} model load(s)",
            )
            for done, (invocation, (stdout_log, stderr_log)) in enumerate(zip(invocations, logs), start=1):
                invocation.output_dir.mkdir(parents=True, exist_ok=True)
                completed = run_streaming(
                    invocation.command,
                    cwd=engine_work,
                    stdout_path=stdout_log,
                    stderr_path=stderr_log,
                    env=env,
                )
                if completed.returncode != 0:
                    # Later invocations (other seeds) are independent; their members are kept.
                    logger.error("%s %s exited with code %s", engine_id, invocation.name or "", completed.returncode)
                    returncode = returncode or completed.returncode
                invocation_records.append(
                    {"name": invocation.name, **invocation.metadata, "returncode": completed.returncode}
                )
                report_advance(done)
        (engine_root / "logs").mkdir(parents=True, exist_ok=True)
        for pair in logs:
            for log in pair:
                copy_verified(log, engine_root / "logs" / log.name)
        predictions = engine.parse(native_out, requests)
        expected = engine.expected_members(requests)
        logger.info("%s produced %d of %d requested structures", engine_id, len(predictions), len(expected))
        for note in engine.unsupported_inputs:
            logger.warning("%s did not receive: %s", engine_id, note)
        return _EngineRun(
            engine=engine,
            version=version,
            environment=environment.provenance(),
            returncode=returncode,
            predictions=predictions,
            expected=expected,
            invocations=invocation_records,
            atom_names=atom_names,
        )

    @staticmethod
    def _engine_atom_names(
        engine: str, environment: PackedEnvironment, env: dict[str, str], work: Path,
        output: Path, requests: list[ComplexRequest],
    ) -> dict[str, list[str]]:
        """Read labels with the RDKit version used for the engine's own feature generation."""
        if engine not in {"openfold3", "boltz", "rf3"}:
            return {}
        script = Path(__file__).resolve().parents[1] / "engines" / "atom_labels.py"
        source = work / "ligand_smiles.json"
        target = output / "inputs" / "ligand_atom_names.json"
        atomic_write_json(source, {request.query_id: request.microstate.smiles for request in requests})
        target.unlink(missing_ok=True)
        finished = run_streaming(
            [str(environment.python), str(script), engine, str(source), str(target)],
            cwd=work, env=env, stdout_path=work / "atom_labels.stdout.log", stderr_path=work / "atom_labels.stderr.log",
        )
        if finished.returncode or not target.is_file():
            logger.warning("%s native atom labels unavailable (exit %s)", engine, finished.returncode)
            return {}
        return json.loads(target.read_text(encoding="utf-8"))

    @staticmethod
    def _engine_environment(
        environment: PackedEnvironment, extra: dict[str, str], context: RuntimeContext
    ) -> dict[str, str]:
        """Isolated, offline-by-default environment for the engine subprocess."""
        # Best-effort: engines receive all inputs locally; block incidental downloads.
        return pack_environment(environment, threads=context.cpus_per_task, offline=True, extra=extra)

    @staticmethod
    def _engine_version(engine, environment: PackedEnvironment, env: dict[str, str], work: Path) -> str:
        work.mkdir(parents=True, exist_ok=True)
        probe = run_streaming(
            engine.version_command(environment),
            cwd=work,
            stdout_path=work / "version.stdout.log",
            stderr_path=work / "version.stderr.log",
            env=env,
        )
        version = probe.stdout.strip().splitlines()[-1] if probe.stdout.strip() else ""
        if probe.returncode != 0 or version not in engine.supported_versions:
            raise EngineError(
                f"{engine.engine_id} environment {environment.pack_path} reports version "
                f"{version or 'unknown'!r}; supported: {sorted(engine.supported_versions)}. "
                f"{probe.stderr.strip()[-500:]}"
            )
        return version

    # ------------------------------------------------------------------ poses
    def _process(
        self, runs: list[_EngineRun], requests: list[ComplexRequest], output: Path, workers: int
    ) -> list[dict[str, Any]]:
        """Map chemistry and run QC for every pose, in parallel processes when ``workers > 1``.

        Rows keep the engine/prediction order regardless of completion order. Poses are
        already on node-local scratch, so workers read local files only.
        """
        by_query = {request.query_id: request for request in requests}
        protein_ids = tuple(chain_id for chain in self.config.protein_chains for chain_id in chain.chain_ids)
        expected = {chain_id: chain.sequence for chain in self.config.protein_chains for chain_id in chain.chain_ids}
        tasks = [
            _PoseTask(run.engine.engine_id, run.version, prediction, by_query[prediction.query_id], protein_ids,
                      expected, output, self.config.qc.run_posebusters, run.atom_names.get(prediction.query_id))
            for run in runs
            for prediction in run.predictions
        ]
        workers = max(1, min(workers, len(tasks)))
        report_stage("poses", total=len(tasks), unit="poses",
                     summary=f"Mapping chemistry and running QC ({workers} process{'es' if workers > 1 else ''})")
        if workers == 1:
            rows = []
            for task in tasks:
                rows.append(_assess_pose(task))
                report_advance(len(rows))
            return rows
        results: list[dict[str, Any] | None] = [None] * len(tasks)
        # spawn: the job process runs logging/heartbeat threads that must not be forked.
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_pose_worker_init) as pool:
            futures = {pool.submit(_assess_pose, task): index for index, task in enumerate(tasks)}
            for done, future in enumerate(as_completed(futures), start=1):
                results[futures[future]] = future.result()
                report_advance(done)
        return [row for row in results if row is not None]

    @staticmethod
    def _write_pose(molecule, path: Path, pose_id: str, microstate: Microstate, engine_id: str, prediction: RawPrediction) -> None:
        from rdkit import Chem

        molecule.SetProp("_Name", pose_id)
        for key, value in (
            ("pose_id", pose_id),
            ("ligand_id", microstate.ligand_id),
            ("microstate_id", microstate.microstate_id),
            ("engine", engine_id),
            ("seed", prediction.seed),
            ("sample", prediction.sample),
        ):
            molecule.SetProp(key, str(value))
        if prediction.ranking_score is not None:
            molecule.SetProp(f"{engine_id}_{prediction.ranking_metric}", str(prediction.ranking_score))
        writer = Chem.SDWriter(str(path))
        try:
            writer.write(molecule)
        finally:
            writer.close()

    # ------------------------------------------------------------------ outcome
    def _outcome(
        self, runs: list[_EngineRun], requests: list[ComplexRequest], rows: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], dict[str, float | int | str], dict[str, Any], JobStatus]:
        """Compare produced members with the requested ensemble and decide status."""
        allow_partial = self.config.allow_partial_ensemble
        by_member = {(row["engine"], row["_query_id"], row["seed"], row["sample"]): row for row in rows}
        poses_per_group = Counter((row["engine"], row["_query_id"]) for row in rows)
        missing_records: list[dict[str, Any]] = []
        microstate_rows: list[dict[str, Any]] = []
        complete: dict[str, bool] = {}
        accepted: dict[str, bool] = {}
        for request in requests:
            microstate = request.microstate
            complete[microstate.microstate_id] = True
            accepted[microstate.microstate_id] = True
            for run in runs:
                expected = sorted(member for member in run.expected if member[0] == request.query_id)
                produced, missing, errors = [], [], 0
                for _, seed, sample in expected:
                    row = by_member.get((run.engine.engine_id, request.query_id, seed, sample))
                    if row is None:
                        missing.append((seed, sample, "no_engine_output"))
                    elif row["execution_error"]:
                        errors += 1
                        missing.append((seed, sample, row["execution_error"]))
                    else:
                        produced.append(row)
                for seed, sample, reason in missing:
                    missing_records.append(
                        {
                            "microstate_id": microstate.microstate_id,
                            "engine": run.engine.engine_id,
                            "seed": seed,
                            "sample": sample,
                            "reason": reason,
                        }
                    )
                engine_complete = not missing
                complete[microstate.microstate_id] &= engine_complete
                accepted[microstate.microstate_id] &= engine_complete or (allow_partial and bool(produced))
                microstate_rows.append(
                    {
                        "microstate_id": microstate.microstate_id,
                        "ligand_id": microstate.ligand_id,
                        "authoritative_record_index": microstate.record_index,
                        "engine": run.engine.engine_id,
                        "expected_members": len(expected),
                        "produced_members": len(produced),
                        "missing_members": len(missing),
                        "execution_errors": errors,
                        "execution_complete": engine_complete,
                        "poses": poses_per_group[(run.engine.engine_id, request.query_id)],
                    }
                )
        for row in rows:
            row["ensemble_complete"] = complete[row["microstate_id"]]
        usable_rows = [row for row in rows if is_usable(row, allow_partial_ensemble=allow_partial)]
        usable_per_group = Counter((row["engine"], row["microstate_id"]) for row in usable_rows)
        for record in microstate_rows:
            usable = usable_per_group[(record["engine"], record["microstate_id"])]
            record["usable_poses"] = usable
            assessed = record["produced_members"] > 0
            record["status"] = "usable" if usable else ("no_valid_pose" if assessed else "no_output")
        covered = [mid for mid, ok in accepted.items() if ok]
        usable_microstates = {row["microstate_id"] for row in usable_rows}
        failed = sorted(mid for mid, ok in accepted.items() if not ok)
        coverage = len(covered) / len(requests) if requests else 0.0
        counts = {name: sum(1 for row in rows if row["qc_class"] == name)
                  for name in ("fatal", "repairable", "plausible", "not_assessed")}
        metrics: dict[str, float | int | str] = {
            "microstates_total": len(requests),
            "microstates_executed": len(covered),
            "microstates_complete": sum(complete.values()),
            "microstates_with_usable_pose": len(usable_microstates),
            "microstates_without_valid_pose": len(set(covered) - usable_microstates),
            "coverage": coverage,
            "members_expected": sum(len(run.expected) for run in runs),
            "members_missing": len(missing_records),
            "poses_total": len(rows),
            "poses_fatal": counts["fatal"],
            "poses_repairable": counts["repairable"],
            "poses_plausible": counts["plausible"],
            "poses_not_assessed": counts["not_assessed"],
        }
        extra: dict[str, Any] = {
            "failed_microstates": failed,
            "incomplete_microstates": sorted(mid for mid, ok in complete.items() if not ok),
            "microstates_without_valid_pose": sorted(set(covered) - usable_microstates),
            "missing_members": missing_records[:MAX_REPORTED_MISSING],
            "missing_members_truncated": len(missing_records) > MAX_REPORTED_MISSING,
            "allow_partial_ensemble": allow_partial,
            "engine_returncodes": {run.engine.engine_id: run.returncode for run in runs},
        }
        status = JobStatus.COMPLETED
        if any(run.returncode != 0 for run in runs) or coverage < 1.0:
            status = JobStatus.FAILED
            metrics["error"] = (
                f"Execution incomplete: {len(missing_records)} requested members missing; "
                f"{len(failed)} of {len(requests)} microstates not covered. Completed microstates are committed"
            )
        elif not usable_microstates and self.config.fail_without_usable_pose:
            status = JobStatus.FAILED
            metrics["error"] = "No usable hypothesis; see pose_manifest.csv and per-pose qc.json"
        for row in rows:
            row.pop("_query_id", None)
        return microstate_rows, metrics, extra, status

    def _provenance(self, chains: list[ProteinChain], reviewed: dict[str, Any],
                    runs: list[_EngineRun]) -> dict[str, Any]:
        return {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "reviewed_inputs": reviewed,
            "msa_policy": self.config.msa.on_missing,
            "msa_chains": {
                ",".join(chain.chain_ids): {
                    "unpaired_msa": str(chain.unpaired_msa_path) if chain.unpaired_msa_path else None,
                    "paired_msa": str(chain.paired_msa_path) if chain.paired_msa_path else None,
                }
                for chain in chains
            },
            "pocket_residues": self.config.pocket_residues,
            "allow_partial_ensemble": self.config.allow_partial_ensemble,
            "engines": [
                {**run.engine.provenance(), "version": run.version, "environment": run.environment,
                 "returncode": run.returncode, "invocations": run.invocations}
                for run in runs
            ],
        }

    # ------------------------------------------------------------------ publication
    @staticmethod
    def _publish(output: Path, commit: Path, published: Path, rows: list[dict[str, Any]]) -> tuple[set[str], str | None]:
        """Publish data, verify every referenced file, then commit the manifests.

        Returns:
            tuple: Names of committed manifest files and an error description
            (``None`` when publication is complete). Filesystem errors (for
            example ``PermissionError`` on a shared mount) are returned as an
            error, never raised, so the caller retains scratch for recovery.
        """
        try:
            checksums = {name: file_sha256(output / name) for name in sorted(referenced_files(rows))}
            if (commit / "pose_manifest.csv").is_file():
                atomic_write_json(commit / "manifest_checksums.json", {"algorithm": "sha256", "files": checksums})
            error = "not attempted"
            for attempt in range(1, PUBLICATION_ATTEMPTS + 1):
                report = publish_closed_tree(output, published)
                if not report.complete:
                    error = f"attempt {attempt}: {len(report.pending)} files pending"
                    continue
                mismatched = [
                    name for name, digest in checksums.items()
                    if not (published / name).is_file() or file_sha256(published / name) != digest
                ]
                if not mismatched:
                    error = None
                    break
                error = f"attempt {attempt}: {len(mismatched)} referenced files failed verification ({mismatched[0]})"
                for name in mismatched:
                    (published / name).unlink(missing_ok=True)
        except OSError as failure:
            logger.exception("Publication of prediction data failed")
            return set(), f"data publication failed: {type(failure).__name__}: {failure}"
        if error is not None:
            return set(), error
        committed: set[str] = set()
        try:
            for name in COMMIT_ORDER:
                if (commit / name).is_file():
                    copy_verified(commit / name, published / name)
                    committed.add(name)
        except OSError as failure:
            logger.exception("Manifest commit failed")
            for name in committed:
                try:
                    (published / name).unlink(missing_ok=True)
                except OSError:
                    logger.exception("Could not withdraw committed manifest %s", name)
            return set(), f"manifest commit failed: {type(failure).__name__}: {failure}"
        return committed, None


def _reviewed_asset_digest(asset: EngineAsset) -> tuple[str, str]:
    """Pinned digest, else the published sidecar, else hash the file now.

    Returns:
        tuple: Digest and its source (``config``, ``sidecar`` or ``computed``).
    """
    if asset.sha256:
        return asset.sha256, "config"
    sidecar = Path(f"{asset.path}.sha256")
    if sidecar.is_file():
        return sidecar.read_text(encoding="utf-8").split()[0].lower(), "sidecar"
    return file_sha256(Path(asset.path)), "computed"


def _asset_records(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Reviewed assets of one engine, including records written before multi-asset engines."""
    if "assets" in record:
        return record["assets"]
    return {"checkpoint": {"path": record["checkpoint_path"], "sha256": record["checkpoint_sha256"]}}


@dataclass(frozen=True)
class _PoseTask:
    """Picklable inputs for assessing one predicted pose in a worker process."""

    engine_id: str
    version: str
    prediction: RawPrediction
    request: ComplexRequest
    protein_ids: tuple[str, ...]
    expected: dict[str, str]
    output: Path
    run_posebusters: bool
    expected_atom_names: list[str] | None = None


def _pose_worker_init() -> None:
    """Keep each QC process single-threaded; the pool provides the parallelism."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"


def _assess_pose(task: _PoseTask) -> dict[str, Any]:
    """Assess one pose.

    Scientific rejections (identity mismatches) become ``fatal`` QC results.
    Infrastructure failures (copy, unreadable engine output, export, QC
    invocation) are execution errors: the pose is ``not_assessed`` and the
    member counts as missing for execution coverage.
    """
    prediction, request, output = task.prediction, task.request, task.output
    microstate = request.microstate
    engine_id = task.engine_id
    pose_id = f"{microstate.microstate_id}__{engine_id}__seed{prediction.seed}__sample{prediction.sample}"
    directory = output / "poses" / engine_id / microstate.microstate_id / pose_id
    directory.mkdir(parents=True, exist_ok=True)
    complex_file, receptor_file = directory / "complex.cif", directory / "receptor.pdb"
    pose_file = directory / "ligand.sdf"
    fatal: list[str] = []
    atom_map: dict[int, int] = {}
    notes: dict[str, Any] = {}
    execution_error = ""
    qc: QCOutcome | None = None
    stage = "copy"
    try:
        copy_verified(prediction.structure_path, complex_file)
        stage = "read"
        predicted = read_complex(complex_file, protein_chains=list(task.protein_ids), ligand_chain=request.ligand_chain)
        fatal.extend(
            f"receptor_sequence_mismatch:{chain_id}"
            for chain_id, sequence in task.expected.items()
            if predicted.protein_sequences.get(chain_id) != sequence
        )
        stage = "receptor_export"
        write_receptor_pdb(complex_file, receptor_file, ligand_chain=request.ligand_chain)
        stage = "mapping"
        mapping = map_prediction(
            microstate, predicted.ligand_elements, predicted.ligand_coordinates,
            observed_names=predicted.ligand_atom_names,
            expected_names=task.expected_atom_names,
        )
        fatal.extend(mapping.fatal)
        atom_map, notes = mapping.atom_map, mapping.notes
        if mapping.molecule is not None:
            stage = "pose_export"
            PredictWorkflow._write_pose(mapping.molecule, pose_file, pose_id, microstate, engine_id, prediction)
        stage = "qc"
        qc = classify(
            fatal=fatal,
            pose_path=pose_file if pose_file.is_file() else None,
            receptor_path=receptor_file,
            run_posebusters=task.run_posebusters,
        )
    except StructureParseError as error:
        execution_error = f"engine_output_unreadable: {error}"
    except Exception as error:
        logger.exception("Execution error in stage %s for pose %s", stage, pose_id)
        execution_error = f"{stage}: {type(error).__name__}: {error}"
    if execution_error:
        pose_file.unlink(missing_ok=True)
        qc = QCOutcome("not_assessed")
    assert qc is not None
    atomic_write_json(
        directory / "atom_map.json",
        {"authoritative_heavy_atom_to_predicted_atom": {str(k): v for k, v in atom_map.items()}, "chemistry": notes},
    )
    atomic_write_json(directory / "confidence.json", {"engine": engine_id, "native": prediction.confidence})
    atomic_write_json(
        directory / "qc.json",
        {"qc_class": qc.qc_class, "flags": qc.flags, "checks": qc.checks,
         "geometry_qc": qc.geometry_qc, "execution_error": execution_error},
        default=str,
    )

    def relative(path: Path) -> str:
        return str(path.relative_to(output)) if path.is_file() else ""

    return {
        "pose_id": pose_id,
        "parent_id": "",
        "ligand_id": microstate.ligand_id,
        "microstate_id": microstate.microstate_id,
        "source": "cofold",
        "engine": engine_id,
        "engine_version": task.version,
        "seed": prediction.seed,
        "sample": prediction.sample,
        "qc_class": qc.qc_class,
        "qc_flags": qc.flags,
        "execution_error": execution_error,
        "ensemble_complete": False,
        "native_ranking_metric": f"{engine_id}_{prediction.ranking_metric}" if prediction.ranking_metric else "",
        "native_ranking_score": prediction.ranking_score,
        "native_confidence_file": relative(directory / "confidence.json"),
        "pose_file": relative(pose_file),
        "source_record_index": 1 if pose_file.is_file() else "",
        "receptor_file": relative(receptor_file),
        "complex_file": relative(complex_file),
        "atom_map_file": relative(directory / "atom_map.json"),
        "qc_file": relative(directory / "qc.json"),
        "authoritative_ligand_file": "inputs/ligands.sdf",
        "authoritative_record_index": microstate.record_index,
        "_query_id": prediction.query_id,
    }
