"""``fold/colabfold-search``: per-chain MSAs with an immutable shared cache."""

from __future__ import annotations

import contextlib
import json
import logging
import shutil
import time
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
from caddforge.core.reporting import current_reporter, report_stage, reported_workflow
from caddforge.core.result import Result
from caddforge.core.runtime_context import RuntimeContext
from caddforge.core.workflow import Workflow

from ..databases.install import resolve_installed
from ..locks import LockedError, exclusive_lock
from ..msa import MSAError, validate_msa
from ..runtime import InputChangedError, pack_environment
from ..sequences import sequence_sha256
from .cache import CacheEntry, MSACache, cache_key
from .config import ColabFoldSearchConfig, SearchQuery

LOGGER_NAME = "cadd_fold.colabfold"
logger = logging.getLogger(LOGGER_NAME)
DRIVER = Path(__file__).with_name("driver.py")
#: Bump when the driver or the canonical alignment representation changes.
PIPELINE_VERSION = "1"
MANIFEST_NAME = "msa_manifest.json"
MANIFEST_SCHEMA_VERSION = 1
POLL_SECONDS = 30.0


@dataclass
class _Target:
    """One cache key to produce: an unpaired sequence or a paired composition."""

    kind: str
    key: str
    sequences: tuple[str, ...]
    identity: dict[str, Any]
    entry: CacheEntry | None = None
    files: dict[str, Path] = field(default_factory=dict)  # uncached results


class ColabFoldSearchWorkflow(Workflow):
    """Search every distinct chain once; pair chains of heteromeric queries."""

    section = "fold"
    tool_name = "colabfold-search"

    def __init__(self, config: ColabFoldSearchConfig, **_compat: Any):
        self.config = config
        self._query_cache: list[SearchQuery] | None = None

    @property
    def queries(self) -> list[SearchQuery]:
        """Inline and FASTA queries (FASTA files are read once per workflow object)."""
        if self._query_cache is None:
            self._query_cache = self.config.search_queries()
        return self._query_cache

    def _review_fasta(self) -> list[dict[str, Any]]:
        """Digest of every FASTA file, so execution reads the reviewed queries.

        Raises:
            ValueError: If a FASTA file is missing.
        """
        missing = [str(path) for path in self.config.fasta_paths if not path.is_file()]
        if missing:
            raise ValueError(f"FASTA file not found: {', '.join(missing)}")
        return [{"path": str(path), "sha256": file_sha256(path)} for path in self.config.fasta_paths]

    def _verify_fasta(self, reviewed: dict[str, Any]) -> None:
        """Re-read the FASTA queries and require the reviewed file contents.

        Raises:
            InputChangedError: If a FASTA file differs from the one reviewed at submission.
        """
        records = reviewed.get("fasta")
        if records is None:
            if self.config.fasta_paths:
                raise InputChangedError("FASTA inputs were not reviewed at submission")
            return
        before = self._review_fasta()
        self._query_cache = None
        queries = self.queries
        if before != records or self._review_fasta() != records:
            raise InputChangedError("A FASTA file of fasta_paths changed after review")
        names = [query.name for query in queries]
        if reviewed.get("queries") is not None and names != reviewed["queries"]:
            raise InputChangedError("The query set differs from the one reviewed at submission")

    def _default_run_directory(self, job_id: str) -> Path:
        return Path(self.config.run_directory or default_run_directory("runs", job_id)).resolve()

    # ------------------------------------------------------------------ preflight
    def preflight(self) -> dict[str, Any]:
        """Read the queries, resolve databases and record the reviewed identities.

        Raises:
            ValueError: For malformed FASTA inputs and missing, modified or incompatible databases.
        """
        fasta = self._review_fasta()
        self._query_cache = None
        queries = self.queries
        if self._review_fasta() != fasta:
            raise ValueError("A FASTA file of fasta_paths changed while it was read; resubmit")
        reviewed: dict[str, Any] = {
            "colabfold_env_pack_sha256": pack_digest(self.config.colabfold_env_pack_path),
            "fasta": fasta,
            "queries": [query.name for query in queries],
        }
        if self.config.msa.mode == "server":
            logger.warning(
                "msa.mode server: %d protein sequences will be sent to %s",
                len(self._unique_sequences()),
                self.config.msa.server_url,
            )
            reviewed["databases"] = {}
            return reviewed
        assert self.config.databases_dir is not None
        selections = {"uniref": self.config.databases.uniref}
        if self.config.search.use_env:
            assert self.config.databases.environmental is not None
            selections["environmental"] = self.config.databases.environmental
        databases = {}
        for role, selection in selections.items():
            try:
                resolved = resolve_installed(self.config.databases_dir, selection.name, selection.version)
            except Exception as error:
                raise ValueError(str(error)) from error
            if self.config.search.gpu and not resolved["gpu_compatible"]:
                raise ValueError(f"{resolved['entry_id']} is not GPU-compatible; set search.gpu: false")
            databases[role] = resolved
        indexed = {role: record["index"] != "none" for role, record in databases.items()}
        if len(set(indexed.values())) > 1:
            # ColabFold 1.6.3 chooses .idx or _seq/_aln suffixes for all databases at once.
            states = ", ".join(f"{record['entry_id']}: {record['index']}" for record in databases.values())
            raise ValueError(
                f"The UniRef and environmental databases must both have a precomputed index or both have none ({states})"
            )
        reviewed["databases"] = databases
        return reviewed

    def prepare_job(self) -> Job:
        """Validate, then register the job with the reviewed database identities."""
        reviewed = self.preflight()
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={
                "section": "fold",
                "job_name": self.config.job_name,
                "queries": [query.name for query in self.queries],
                "msa_mode": self.config.msa.mode,
                "reviewed_inputs": reviewed,
            },
        )
        persist_config(self.config, run_dir)
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    def _unique_sequences(self) -> list[str]:
        seen: dict[str, None] = {}
        for query in self.queries:
            for chain in query.chains:
                seen.setdefault(chain.sequence, None)
        return list(seen)

    def uncached_alignments(self, cache_root: Path | None = None) -> int:
        """Number of alignments the cache lacks (no search runs).

        Acquires the verified environment pack to compute the producer identity, so
        a caller (for example the Cofoldia coordinator) can decide that a fully
        cached request needs no search job.
        """
        if self.config.msa_cache_dir is None:
            return len(self._unique_sequences()) + sum(1 for q in self.queries if q.heteromer)
        reviewed = self.preflight()
        databases = reviewed.get("databases", {})
        root = cache_root or self.config.environment_cache_dir or default_environment_cache_root(None)
        with packed_environment(
            self.config.colabfold_env_pack_path, root, expected_sha256=reviewed["colabfold_env_pack_sha256"]
        ) as environment:
            producer = self._producer(environment, reviewed["colabfold_env_pack_sha256"])
        cache = MSACache(self.config.msa_cache_dir)
        targets = self._targets(self._identity(databases, producer))
        return sum(1 for target in targets if cache.lookup(target.kind, target.key) is None)

    # ------------------------------------------------------------------ execution
    @reported_workflow(LOGGER_NAME)
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Look up the cache, search the misses, then publish per-query MSAs."""
        assert context is not None
        run_dir = Path(job.run_directory).resolve()
        published = run_dir / "results" / "colabfold_search"
        work = context.scratch_subdir(f"cadd_fold_colabfold_{job.id}")
        output = work / "out"
        output.mkdir(parents=True, exist_ok=True)
        metrics: dict[str, float | int | str] = {}
        extra: dict[str, Any] = {}
        status = JobStatus.FAILED
        manifest: dict[str, Any] | None = None
        try:
            reviewed = job.metadata.get("reviewed_inputs") or self.preflight()
            self._verify_fasta(reviewed)
            databases = self._verify_databases(reviewed)
            with self._environment(reviewed, context) as (environment, producer):
                identity = self._identity(databases, producer)
                targets = self._targets(identity)
                cached = self._search(targets, databases, environment, work, context, run_dir, job)
            manifest = self._materialize(targets, output, identity)
            metrics.update(
                {
                    "queries": len(self.queries),
                    "sequences": len({s for t in targets if t.kind == "unpaired" for s in t.sequences}),
                    "paired_compositions": sum(1 for t in targets if t.kind == "paired"),
                    "cache_hits": cached,
                    "searched": len(targets) - cached,
                    "msa_mode": self.config.msa.mode,
                }
            )
            status = JobStatus.COMPLETED
        except Exception as error:
            logger.exception("MSA search failed")
            metrics["error"] = f"{type(error).__name__}: {error}"
            status = JobStatus.FAILED
        report_stage("publication", summary="Publishing verified MSAs")
        paths: dict[str, Path] = {}
        if manifest is not None:
            error = self._publish(output, published, manifest)
            if error is None:
                paths = {"msa_manifest": published / MANIFEST_NAME, "msas_dir": published / "msas"}
            else:
                status = JobStatus.FAILED
                metrics["error"] = f"Publication incomplete ({error}); recover from retained scratch"
                extra["retained_scratch"] = str(work)
                context.retain_scratch("MSA outputs not fully published")
        if status == JobStatus.COMPLETED:
            if not context.allocated_runtime:
                shutil.rmtree(work, ignore_errors=True)
            context.request_scratch_cleanup()
        return Result(job.id, self.tool_name, status, metrics=metrics, paths=paths, extra=extra)

    def _verify_databases(self, reviewed: dict[str, Any]) -> dict[str, Any]:
        """Re-resolve each reviewed database and require the same manifest digest."""
        databases = reviewed.get("databases", {})
        if self.config.msa.mode == "server":
            return {}
        assert self.config.databases_dir is not None
        for record in databases.values():
            current = resolve_installed(self.config.databases_dir, record["name"], record["version"])
            if current["manifest_sha256"] != record["manifest_sha256"]:
                raise InputChangedError(f"{record['entry_id']} changed after review")
        report_stage("databases", summary=", ".join(r["entry_id"] for r in databases.values()))
        return databases

    @contextlib.contextmanager
    def _environment(self, reviewed: dict[str, Any], context: RuntimeContext):
        cache_root = self.config.environment_cache_dir or default_environment_cache_root(
            context.scratch_dir if context.allocated_runtime else None
        )
        report_stage("environment", summary="Acquiring verified ColabFold environment")
        with packed_environment(
            self.config.colabfold_env_pack_path, cache_root, expected_sha256=reviewed["colabfold_env_pack_sha256"]
        ) as environment:
            yield environment, self._producer(environment, reviewed["colabfold_env_pack_sha256"])

    @staticmethod
    def _producer(environment: PackedEnvironment, pack_sha256: str) -> dict[str, Any]:
        version_file = environment.root / "share" / "mmseqs2" / "RELEASE"
        release = {}
        if version_file.is_file():
            release = dict(line.split("=", 1) for line in version_file.read_text().splitlines() if "=" in line)
        return {
            "pipeline_version": PIPELINE_VERSION,
            "colabfold": "1.6.3",
            "mmseqs_release": release.get("release"),
            "environment_pack_sha256": pack_sha256,
        }

    def _identity(self, databases: dict[str, Any], producer: dict[str, Any]) -> dict[str, Any]:
        msa = self.config.msa
        identity: dict[str, Any] = {
            "pipeline_version": producer["pipeline_version"],
            "colabfold": producer["colabfold"],
            "mmseqs_release": producer["mmseqs_release"],
            "mode": msa.mode,
        }
        if msa.mode == "server":
            # Server results are never mixed with local ones.
            identity["server_url"] = msa.server_url
        else:
            identity["databases"] = {
                role: {"entry_id": record["entry_id"], "manifest_sha256": record["manifest_sha256"]}
                for role, record in databases.items()
            }
        return identity

    def _targets(self, identity: dict[str, Any]) -> list[_Target]:
        settings = self.config.search
        targets: list[_Target] = []
        for sequence in self._unique_sequences():
            key_identity = {**identity, "sequence": sequence, "settings": settings.cache_identity()}
            targets.append(_Target("unpaired", cache_key("unpaired", key_identity), (sequence,), key_identity))
        seen: set[str] = set()
        uniref_only = {k: v for k, v in identity.items() if k != "databases"}
        if "databases" in identity:
            uniref_only["databases"] = {"uniref": identity["databases"]["uniref"]}
        for query in self.queries:
            if not query.heteromer:
                continue
            composition = canonical_composition(query)
            key_identity = {**uniref_only, "sequences": list(composition), "settings": settings.paired_identity()}
            key = cache_key("paired", key_identity)
            if key not in seen:
                seen.add(key)
                targets.append(_Target("paired", key, composition, key_identity))
        return targets

    # ------------------------------------------------------------------ search
    def _search(
        self,
        targets: list[_Target],
        databases: dict[str, Any],
        environment: PackedEnvironment,
        work: Path,
        context: RuntimeContext,
        run_dir: Path,
        job: Job,
    ) -> int:
        """Fill ``target.entry`` (cached) or ``target.files`` (uncached); return cache hits."""
        report_stage("cache", total=len(targets), unit="alignments", summary="Looking up the MSA cache")
        cache = MSACache(self.config.msa_cache_dir) if self.config.msa_cache_dir else None
        hits = 0
        if cache is not None:
            for target in targets:
                target.entry = cache.lookup(target.kind, target.key)
                hits += target.entry is not None
        logger.info("MSA cache: %d of %d alignments cached", hits, len(targets))
        # The wait budget starts when this job first has to wait for others.
        deadline: float | None = None
        owner = {"job_id": job.id, "tool": "fold/colabfold-search"}
        round_number = 0
        while True:
            pending = [t for t in targets if t.entry is None and not t.files]
            if not pending:
                return hits
            round_number += 1
            with contextlib.ExitStack() as locks:
                mine: list[_Target] = []
                for target in pending:
                    if cache is None:
                        mine.append(target)
                        continue
                    try:
                        # Stale or expired locks are reclaimed here.
                        locks.enter_context(exclusive_lock(cache.lock_path(target.kind, target.key), owner))
                    except LockedError:
                        continue
                    # Another job may have committed between lookup and lock.
                    target.entry = cache.lookup(target.kind, target.key)
                    if target.entry is None:
                        mine.append(target)
                if mine:
                    # Publish each kind as soon as it is validated, so a later
                    # failure (for example of the paired search) keeps earlier work.
                    for kind in ("unpaired", "paired"):
                        batch = [t for t in mine if t.kind == kind]
                        if not batch:
                            continue
                        self._run_driver(batch, databases, environment, work / f"round{round_number}", context, run_dir)
                        if cache is not None:
                            for target in batch:
                                target.entry = cache.publish(
                                    target.kind,
                                    target.key,
                                    target.files,
                                    {"identity": target.identity, "job_id": job.id},
                                )
                                target.files = {}
            waiting = [t for t in targets if t.entry is None and not t.files]
            if not waiting:
                return hits
            assert cache is not None
            if deadline is None:
                deadline = time.monotonic() + self.config.lock_wait_minutes * 60
            if time.monotonic() > deadline:
                raise LockedError(
                    f"{len(waiting)} alignments are still being computed by other jobs after "
                    f"{self.config.lock_wait_minutes} minutes"
                )
            report_stage("waiting", summary=f"Waiting for {len(waiting)} alignments computed by other jobs")
            time.sleep(POLL_SECONDS)
            for target in waiting:
                target.entry = cache.lookup(target.kind, target.key)

    def _run_driver(
        self,
        targets: list[_Target],
        databases: dict[str, Any],
        environment: PackedEnvironment,
        work: Path,
        context: RuntimeContext,
        run_dir: Path,
    ) -> None:
        """Search ``targets`` against the reviewed databases and validate the alignments."""
        work.mkdir(parents=True, exist_ok=True)
        settings = self.config.search
        threads = self.config.threads or context.cpus_per_task
        server = self.config.msa.mode == "server"
        env = pack_environment(environment, threads=threads, offline=not server, extra={"MMSEQS_FORCE_MERGE": "1"})
        live_logs = (work / "logs") if context.allocated_runtime else (run_dir / "logs")
        live_logs.mkdir(parents=True, exist_ok=True)
        for kind in ("unpaired", "paired"):
            selected = [t for t in targets if t.kind == kind]
            if not selected:
                continue
            base = work / kind
            request = {
                "kind": kind,
                "mode": self.config.msa.mode,
                "base": str(base),
                "groups": [list(t.sequences) for t in selected],
                "settings": {
                    "use_env": settings.use_env,
                    "filter": settings.filter,
                    "filter_paired": settings.filter_paired,
                    "pairing_strategy": 1 if settings.pairing_strategy == "complete" else 0,
                    "prefilter_mode": settings.prefilter_mode,
                    "sensitivity": settings.sensitivity,
                    "gpu": settings.gpu,
                    "db_load_mode": settings.db_load_mode,
                },
                "mmseqs": str(environment.bin_dir / "mmseqs"),
                "uniref_db": databases["uniref"]["db_path"] if databases else None,
                "env_db": databases["environmental"]["db_path"] if settings.use_env and databases else None,
                "threads": threads,
                "server_url": self.config.msa.server_url,
                "user_agent": "caddforge-fold",
            }
            if server:
                logger.warning(
                    "Sending %d protein sequences (%s) to %s",
                    sum(len(t.sequences) for t in selected),
                    kind,
                    self.config.msa.server_url,
                )
            base.mkdir(parents=True, exist_ok=True)
            request_path = base.parent / f"{kind}_request.json"
            atomic_write_json(request_path, request)
            stdout_log = live_logs / f"colabfold_{kind}.stdout.log"
            stderr_log = live_logs / f"colabfold_{kind}.stderr.log"
            reporter = current_reporter()
            if reporter is not None:
                for stream, source in (("stdout", stdout_log), ("stderr", stderr_log)):
                    reporter.register_log(
                        run_dir / "logs" / source.name,
                        label=f"colabfold {kind} {stream}",
                        stream=stream,
                        source=source if context.allocated_runtime else None,
                    )
            report_stage(
                f"search_{kind}",
                summary=f"ColabFold {kind} search of {len(selected)} alignments (no measurable ETA)",
            )
            completed = run_streaming(
                [str(environment.bin_dir / "python"), str(DRIVER), str(request_path)],
                cwd=base.parent,
                stdout_path=stdout_log,
                stderr_path=stderr_log,
                env=env,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"ColabFold {kind} search failed (exit {completed.returncode}): {completed.stderr.strip()[-1500:]}"
                )
            produced = json.loads((base / "driver_result.json").read_text(encoding="utf-8"))["files"]
            for target, files in zip(selected, produced):
                target.files = {}
                for slot, (sequence, raw) in enumerate(zip(target.sequences, files)):
                    name = "unpaired.a3m" if kind == "unpaired" else f"slot{slot}.paired.a3m"
                    clean = base / f"{target.key}.{name}"
                    canonicalize_a3m(Path(raw), clean)
                    try:
                        validate_msa(clean, sequence)
                    except MSAError as error:
                        raise MSAError(f"ColabFold {kind} output for {sequence_sha256(sequence)[:12]}: {error}") from error
                    target.files[name] = clean

    # ------------------------------------------------------------------ outputs
    def _materialize(self, targets: list[_Target], output: Path, identity: dict[str, Any]) -> dict[str, Any]:
        """Copy alignments per query and chain and build the manifest."""
        report_stage("materialize", summary="Writing per-chain MSAs")
        cache = MSACache(self.config.msa_cache_dir) if self.config.msa_cache_dir else None
        unpaired = {t.sequences[0]: t for t in targets if t.kind == "unpaired"}
        paired = {t.sequences: t for t in targets if t.kind == "paired"}

        def copy(target: _Target, name: str, destination: Path) -> str:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if target.entry is not None:
                assert cache is not None
                return cache.materialize(target.entry, name, destination)
            copy_verified(target.files[name], destination)
            return file_sha256(destination)

        queries = []
        for query in self.queries:
            composition = canonical_composition(query) if query.heteromer else ()
            pair = paired.get(composition)
            chains = []
            for chain in query.chains:
                label = "".join(chain.chain_ids)
                relative = Path("msas") / query.name / f"{label}.unpaired.a3m"
                target = unpaired[chain.sequence]
                record: dict[str, Any] = {
                    "chain_ids": chain.chain_ids,
                    "sequence": chain.sequence,
                    "sequence_sha256": sequence_sha256(chain.sequence),
                    "unpaired_msa": str(relative),
                    "unpaired_msa_sha256": copy(target, "unpaired.a3m", output / relative),
                    "unpaired_cache_key": target.key if target.entry is not None else None,
                    "paired_msa": None,
                    "paired_msa_sha256": None,
                    "paired_cache_key": None,
                    "paired_slot": None,
                }
                if pair is not None:
                    slot = composition.index(chain.sequence)
                    paired_relative = Path("msas") / query.name / f"{label}.paired.a3m"
                    record.update(
                        paired_msa=str(paired_relative),
                        paired_msa_sha256=copy(pair, f"slot{slot}.paired.a3m", output / paired_relative),
                        paired_cache_key=pair.key if pair.entry is not None else None,
                        paired_slot=slot,
                    )
                chains.append(record)
            queries.append({"name": query.name, "heteromer": query.heteromer, "chains": chains})
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "kind": "cadd_fold.msa_manifest",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "mode": self.config.msa.mode,
            "server_url": self.config.msa.server_url,
            "identity": identity,
            "settings": self.config.search.model_dump(mode="json"),
            "cache_dir": str(self.config.msa_cache_dir) if self.config.msa_cache_dir else None,
            "queries": queries,
        }
        if self.config.msa.mode == "server":
            manifest["disclosed_sequence_sha256"] = sorted({sequence_sha256(s) for s in self._unique_sequences()})
        return manifest

    @staticmethod
    def _publish(output: Path, published: Path, manifest: dict[str, Any]) -> str | None:
        """Publish alignments, verify them, then commit the manifest."""
        expected = {
            chain[key]: chain[f"{key}_sha256"]
            for query in manifest["queries"]
            for chain in query["chains"]
            for key in ("unpaired_msa", "paired_msa")
            if chain[key]
        }
        report = publish_closed_tree(output, published)
        if not report.complete:
            return f"{len(report.pending)} files pending"
        for name, digest in expected.items():
            if not (published / name).is_file() or file_sha256(published / name) != digest:
                return f"{name} failed verification"
        atomic_write_json(published / MANIFEST_NAME, manifest)
        return None


def canonical_composition(query: SearchQuery) -> tuple[str, ...]:
    """Entity sequences of a heteromer in canonical (digest) order."""
    return tuple(sorted((chain.sequence for chain in query.chains), key=sequence_sha256))


def canonicalize_a3m(source: Path, destination: Path) -> None:
    """Copy ColabFold output without NUL separators (MMseqs2 database residue)."""
    destination.write_bytes(source.read_bytes().replace(b"\x00", b""))
