"""Installation, verification, publication and activation of databases.

Layout of ``databases_dir``::

    active.json                     # active version per database alias
    <name>_<version>/               # published, immutable installation
        <db files>
        install_manifest.json
        READY                       # SHA-256 of install_manifest.json
    .staging/<name>_<version>/      # resumable work area on the same volume
    .locks/<name>_<version>.lock    # exclusive installation lock

Publication renames the verified staging directory into place, so readers never
see a partial installation and a failed installation never touches the active
version. ``active.json`` is replaced atomically after verification.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from caddforge.core.filesystem import atomic_write_json, copy_verified, file_sha256
from caddforge.core.processes import run_streaming

from ..locks import exclusive_lock
from .catalog import Archive, CatalogEntry
from .download import (
    DownloadSettings,
    download,
    hash_file,
    probe,
    read_sidecar,
    record_verified,
)

logger = logging.getLogger(__name__)

ACTIVE_FILE = "active.json"
MANIFEST_FILE = "install_manifest.json"
READY_FILE = "READY"
ACTIVE_SCHEMA_VERSION = 1
MANIFEST_SCHEMA_VERSION = 1
_TAXONOMY_MAGIC = b"\x13\x00\x17\x0c"  # binary MMseqs2 taxonomy mapping ("0c170013")
_DBTYPE_EXTENDED_GPU = 8
_DBTYPE_NAMES = {0: "amino_acids", 1: "nucleotides", 2: "profile", 5: "alignment", 12: "generic"}
_PUMP_BYTES = 8 * 1024 * 1024
#: Below this much free space the databases volume counts as full.
_OUTPUT_FULL_BYTES = 64 * 1024 * 1024

Progress = Callable[[str, float | None, str], Callable[[float], None]]


class InstallError(RuntimeError):
    """A database could not be installed; the active version is unchanged."""


class SpaceExhausted(InstallError):
    """A volume ran out of space (or below its reserve) during a step."""


class ArchiveCorrupt(InstallError):
    """An archive failed decompression or tar integrity checks."""


_CORRUPTION_MARKERS = (
    "invalid compressed data",
    "crc error",
    "unexpected end of file",
    "unexpected eof",
    "premature end",
    "unrecognized format",
    "format violated",
    "trailing garbage",
    "does not look like a tar archive",
    "not in gzip format",
    "corrupt",
    "skipping to next header",
)


@dataclass
class Programs:
    """Programs from the verified ``colabfold`` environment pack.

    Attributes:
        mmseqs: MMseqs2 executable.
        pigz: Parallel gzip, if available.
        env: Subprocess environment.
        threads: Worker threads for MMseqs2.
        logs: Directory for subprocess logs.
        mmseqs_version: Reported MMseqs2 version.
    """

    mmseqs: Path | None
    pigz: Path | None
    env: dict[str, str]
    threads: int
    logs: Path
    mmseqs_version: str | None = None


@dataclass
class EntryReport:
    """Outcome for one requested database."""

    entry_id: str
    status: str
    path: str | None = None
    manifest_sha256: str | None = None
    gpu_compatible: bool | None = None
    archives: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "status": self.status,
            "path": self.path,
            "manifest_sha256": self.manifest_sha256,
            "gpu_compatible": self.gpu_compatible,
            "archives": self.archives,
            "error": self.error,
            **self.details,
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------- archives
def ensure_archive(
    archive: Archive,
    archive_dir: Path,
    settings: DownloadSettings,
    progress: Progress,
    owner: dict[str, Any],
    *,
    lock_dir: Path | None = None,
) -> dict[str, Any]:
    """Download (or reuse) and verify one archive.

    An existing file with a sidecar and the catalogue size is reused without
    rehashing; an existing file without a sidecar is hashed and adopted.

    Args:
        archive: Catalogue archive to obtain.
        archive_dir: Directory the file is downloaded into.
        settings: Transfer settings.
        progress: Stage factory for byte progress.
        owner: Lock owner identity.
        lock_dir: Directory holding the advisory lock; ``archive_dir`` by
            default. Downloads that target a staging directory keep their lock
            outside it, so no lock file is published with the installation.

    Returns:
        dict: Archive record (path, size, SHA-256, provenance).

    Raises:
        InstallError: On size or digest mismatch.
    """
    path = archive_dir / archive.filename
    with exclusive_lock((lock_dir or archive_dir) / ".locks" / f"{archive.filename}.lock", owner):
        record: dict[str, Any] = {"filename": archive.filename, "url": archive.url, "path": str(path)}
        digest = read_sidecar(path) if path.is_file() else None
        size_ok = path.is_file() and (archive.size_bytes is None or path.stat().st_size == archive.size_bytes)
        if path.is_file() and not size_ok:
            raise InstallError(
                f"{path} has {path.stat().st_size} bytes, the catalogue expects {archive.size_bytes}; "
                "move the file away to download it again"
            )
        if path.is_file() and digest is not None:
            record["source"] = "existing (sidecar)"
        else:
            if not path.is_file():
                advance = progress(f"download:{archive.filename}", archive.size_bytes, "bytes")
                provenance = download(
                    archive.url,
                    path,
                    expected_size=archive.size_bytes,
                    settings=settings,
                    progress=lambda done, _total: advance(done),
                )
                record["source"] = "downloaded"
            else:
                provenance = {"url": archive.url, "adopted_at": _now()}
                record["source"] = "existing (hashed)"
            advance = progress(f"checksum:{archive.filename}", float(path.stat().st_size), "bytes")
            digest = hash_file(path, advance)
            record_verified(path, digest, provenance)
        if archive.sha256 is not None and digest != archive.sha256:
            raise InstallError(
                f"{path} has SHA-256 {digest}, the catalogue pins {archive.sha256}; "
                "the file is corrupt or a different release"
            )
        record.update(size_bytes=path.stat().st_size, sha256=digest)
        return record


# ---------------------------------------------------------------------- extraction
def _free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def extract_archive(
    archive: Path,
    destination: Path,
    programs: Programs,
    progress: Progress,
    *,
    members: tuple[str, ...] = (),
    reserve_bytes: int = 0,
    log_name: str = "extract",
) -> None:
    """Extract a (gzip) tar archive with byte-level progress, content only.

    Ownership, permissions and timestamps are not restored (CIFS-safe). The
    archive is streamed through this process so progress and the free-space
    reserve are measured continuously.

    Raises:
        SpaceExhausted: If the destination falls below ``reserve_bytes`` or
            reports ENOSPC.
        InstallError: If tar fails otherwise.
    """
    destination.mkdir(parents=True, exist_ok=True)
    command = ["tar", "-x", "-f", "-", "-C", str(destination), "--no-same-owner", "--no-same-permissions", "-m"]
    if archive.name.endswith((".gz", ".tgz")):
        command += ["--use-compress-program", str(programs.pigz) if programs.pigz else "gzip"]
    if members:
        command += ["--wildcards", "--no-anchored", *members]
    stderr_path = programs.logs / f"{log_name}.stderr.log"
    stdout_path = programs.logs / f"{log_name}.stdout.log"
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    size = archive.stat().st_size
    advance = progress(f"extract:{archive.name}", float(size), "bytes")
    exhausted = False
    with stdout_path.open("ab") as out, stderr_path.open("ab") as err, archive.open("rb") as source:
        start = err.tell()
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=out, stderr=err, env=programs.env or None)
        assert process.stdin is not None
        done, last_check = 0, float("-inf")
        try:
            for block in iter(lambda: source.read(_PUMP_BYTES), b""):
                process.stdin.write(block)
                done += len(block)
                now = time.monotonic()
                if now - last_check > 5:
                    last_check = now
                    advance(done)
                    if reserve_bytes and _free_bytes(destination) < reserve_bytes:
                        exhausted = True
                        break
            process.stdin.close()
        except BrokenPipeError:
            pass
        finally:
            if exhausted:
                process.kill()
            returncode = process.wait()
    advance(done)
    if exhausted:
        raise SpaceExhausted(f"{destination} fell below the {reserve_bytes}-byte free-space reserve")
    if returncode != 0:
        with stderr_path.open("rb") as handle:
            handle.seek(start)
            tail = handle.read().decode("utf-8", errors="replace")[-2000:]
        if "No space left on device" in tail:
            raise SpaceExhausted(f"No space left on {destination} while extracting {archive.name}")
        if any(marker in tail.lower() for marker in _CORRUPTION_MARKERS):
            raise ArchiveCorrupt(f"{archive.name} is corrupt or truncated (exit {returncode}): {tail.strip()}")
        raise InstallError(f"tar failed for {archive.name} (exit {returncode}): {tail.strip()}")


def quarantine_archive(archive: Path) -> Path:
    """Move a corrupt archive and its verification records aside (never deleted).

    The next run downloads the archive again instead of trusting its sidecar.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = archive.with_name(f"{archive.name}.corrupt-{stamp}")
    os.replace(archive, target)
    for suffix in (".sha256", ".download.json"):
        record = Path(f"{archive}{suffix}")
        if record.exists():
            os.replace(record, Path(f"{target}{suffix}"))
    return target


def _flatten(staging: Path, db_name: str) -> None:
    """Move an extracted database into the staging root if it was nested."""
    if (staging / f"{db_name}.dbtype").is_file() or (staging / db_name).is_file():
        return
    candidates = [p for p in staging.rglob(f"{db_name}.dbtype") if p.parent != staging] or [
        p for p in staging.rglob(db_name) if p.is_file() and p.parent != staging
    ]
    if len(candidates) != 1:
        return
    nested = candidates[0].parent
    for item in nested.iterdir():
        os.replace(item, staging / item.name)


# ---------------------------------------------------------------------- MMseqs2
def _mmseqs(programs: Programs, arguments: list[str], *, cwd: Path, log_name: str, env: dict[str, str] | None = None,
            on_poll: Callable[[], object] | None = None) -> str:
    if programs.mmseqs is None:
        raise InstallError("MMseqs2 is required; set colabfold_env_pack_path")
    result = run_streaming(
        [str(programs.mmseqs), *arguments],
        cwd=cwd,
        stdout_path=programs.logs / f"{log_name}.stdout.log",
        stderr_path=programs.logs / f"{log_name}.stderr.log",
        env={**programs.env, **(env or {})},
        on_poll=on_poll,
        poll_interval_seconds=10.0,
    )
    if result.returncode != 0:
        tail = (result.stderr or result.stdout)[-2000:]
        if "No space left on device" in tail:
            raise SpaceExhausted(f"mmseqs {arguments[0]} ran out of space: {tail.strip()}")
        raise InstallError(f"mmseqs {arguments[0]} failed (exit {result.returncode}): {tail.strip()}")
    return result.stdout


def read_dbtype(path: Path) -> tuple[int, bool]:
    """Base type and GPU (padded) flag from an MMseqs2 ``.dbtype`` file."""
    value = int.from_bytes(path.read_bytes()[:4], "little", signed=False)
    extended = (value >> 16) & 0x7FFE
    return value & 0xFFFF, bool(extended & _DBTYPE_EXTENDED_GPU)


def _taxonomy(staging: Path, db_name: str, programs: Programs, scratch: Path) -> dict[str, Any]:
    mapping = staging / f"{db_name}_mapping"
    if not mapping.is_file():
        return {"taxonomy_mapping": None}
    with mapping.open("rb") as handle:
        binary = handle.read(4) == _TAXONOMY_MAGIC
    if not binary:
        converted = staging / f"{db_name}_mapping.bin"
        _mmseqs(programs, ["createbintaxmapping", mapping.name, converted.name], cwd=staging, log_name=f"{db_name}.taxonomy",
                env={"TMPDIR": str(scratch)})
        os.replace(converted, mapping)
    return {"taxonomy_mapping": mapping.name, "taxonomy_mapping_converted": not binary}


def _index(staging: Path, db_name: str, mode: str, programs: Programs, scratch: Path) -> dict[str, Any]:
    if mode == "none":
        return {"index": "none"}
    marker = staging / f".indexed-{db_name}-{mode}"
    if marker.is_file():
        logger.info("%s already indexed (%s)", db_name, mode)
        return {"index": mode}
    arguments = ["createindex", db_name, str(scratch / f"index_{db_name}"), "--remove-tmp-files", "1",
                 "--threads", str(programs.threads)]
    if mode == "gpu":
        help_text = _mmseqs(programs, ["indexdb", "--help"], cwd=staging, log_name=f"{db_name}.index_help")
        arguments += ["--split", "1", "--index-subset", "10" if "8: no sequence lookup" in help_text else "2"]
    _mmseqs(programs, arguments, cwd=staging, log_name=f"{db_name}.index", env={"TMPDIR": str(scratch)})
    for suffix in ("mapping", "taxonomy"):
        source = staging / f"{db_name}_{suffix}"
        link = staging / f"{db_name}.idx_{suffix}"
        if source.is_file() and not link.exists():
            try:
                link.symlink_to(source.name)
            except OSError:
                copy_verified(source, link)
    marker.write_text(_now(), encoding="utf-8")
    return {"index": mode}


def verify_mmseqs_database(staging: Path, db_name: str, *, profile: bool) -> dict[str, Any]:
    """Check that an MMseqs2 (profile) database is complete.

    Args:
        staging: Directory containing the database.
        db_name: Database basename.
        profile: Require the ColabFold profile layout (``_seq``, ``_aln``).

    Returns:
        dict: Database type and GPU compatibility.

    Raises:
        InstallError: Listing the missing components.
    """
    components = [db_name, f"{db_name}_h"]
    if profile:
        components += [f"{db_name}_seq", f"{db_name}_aln", f"{db_name}_seq_h"]
    missing = []
    for component in components:
        for suffix in (".dbtype", ".index"):
            if not (staging / f"{component}{suffix}").is_file():
                missing.append(f"{component}{suffix}")
        if not ((staging / component).is_file() or (staging / f"{component}.0").is_file()):
            missing.append(component)
    if missing:
        present = sorted(path.name for path in staging.iterdir())[:40]
        raise InstallError(
            f"Database {db_name} is incomplete: missing {', '.join(missing)}. Present: {', '.join(present)}"
        )
    base_type, gpu = read_dbtype(staging / f"{db_name}.dbtype")
    return {"dbtype": _DBTYPE_NAMES.get(base_type, str(base_type)), "gpu_compatible": gpu}


# ---------------------------------------------------------------------- recipes
@dataclass
class InstallRequest:
    """Resolved request for one catalogue entry."""

    entry: CatalogEntry
    require_gpu: bool
    index: str


def _obtain_parameters(
    entry: CatalogEntry,
    archive_dir: Path,
    staging: Path,
    target: Path,
    databases_dir: Path,
    settings: DownloadSettings,
    progress: Progress,
    owner: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Obtain the files of a ``file`` entry directly in the staging directory.

    The installed file of a ``file`` entry is the downloaded file, so it is
    fetched straight into staging and published by the usual rename: there is no
    separate archive and therefore nothing to retain, copy or verify twice. Its
    sidecar and download record are written beside it and published with it.

    A file already present in ``archive_dir`` (a manual provisioning, or a
    download from an earlier release) is verified and renamed into staging
    instead of being downloaded again; a rename across filesystems falls back to
    a verified copy.

    Args:
        entry: Catalogue entry being installed.
        archive_dir: Directory searched for an already-present file.
        staging: Staging directory of this entry.
        target: Published directory, recorded as the file's location.
        databases_dir: Root holding the advisory locks.
        settings: Transfer settings.
        progress: Stage factory for byte progress.
        owner: Lock owner identity.

    Returns:
        tuple: Archive records and, per filename, how the file was obtained
        (``downloaded``, ``adopted`` or ``staged``).
    """
    records: list[dict[str, Any]] = []
    sources: dict[str, str] = {}
    for archive in entry.archives:
        existing = archive_dir / archive.filename
        staged = staging / archive.filename
        if existing.is_file() and not staged.exists():
            record = ensure_archive(archive, archive_dir, settings, progress, owner)
            _move_verified(existing, staged)
            record["source"] = f"{record['source']} in {archive_dir}"
            sources[archive.filename] = "adopted"
        else:
            present = staged.is_file()
            record = ensure_archive(archive, staging, settings, progress, owner, lock_dir=databases_dir)
            sources[archive.filename] = "staged" if present else "downloaded"
        record["path"] = str(target / archive.filename)
        records.append(record)
    return records, sources


def _move_verified(source: Path, destination: Path) -> None:
    """Rename a verified file, falling back to a verified copy across filesystems."""
    for suffix in ("", ".sha256", ".download.json"):
        origin = Path(f"{source}{suffix}")
        if not origin.is_file():
            continue
        target = Path(f"{destination}{suffix}")
        try:
            os.replace(origin, target)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            copy_verified(origin, target)
            origin.unlink()
    logger.info("Took %s from the archive directory into the installation", source.name)


def install_entry(
    request: InstallRequest,
    *,
    archive_dir: Path,
    databases_dir: Path,
    work_dirs: list[Path],
    programs: Programs,
    settings: DownloadSettings,
    progress: Progress,
    owner: dict[str, Any],
    keep_archives: bool,
    reserve_bytes: int,
) -> EntryReport:
    """Download, build, verify and publish one database version.

    Archive-based recipes download into ``archive_dir`` and build a derived
    installation from it; ``keep_archives`` decides whether that archive
    survives. ``file`` entries (model parameters) are downloaded straight into
    the staging directory and published by the same rename, so they never
    occupy ``archive_dir`` and have no archive to retain.

    Returns:
        EntryReport: ``installed`` or ``present`` (already published).

    Raises:
        InstallError: With the staging area retained for resumption.
    """
    entry = request.entry
    target = databases_dir / entry.entry_id
    if (target / READY_FILE).is_file():
        return _present(entry, target)
    if target.exists():
        raise InstallError(f"{target} exists without {READY_FILE}; it was not published by this tool. Move it away")
    started = _now()
    with exclusive_lock(databases_dir / ".locks" / f"{entry.entry_id}.lock", owner):
        # Another job may have published while this one waited for the lock.
        if (target / READY_FILE).is_file():
            return _present(entry, target)
        staging = databases_dir / ".staging" / entry.entry_id
        staging.mkdir(parents=True, exist_ok=True)
        details: dict[str, Any] = {}
        if entry.recipe == "file":
            archives, sources = _obtain_parameters(
                entry, archive_dir, staging, target, databases_dir, settings, progress, owner
            )
            for archive in entry.archives:
                digest = next(a["sha256"] for a in archives if a["filename"] == archive.filename)
                (staging / f"{archive.filename}.sha256").write_text(f"{digest}  {archive.filename}\n", encoding="utf-8")
            details["obtained"] = sources
            database = {"gpu_compatible": None, "dbtype": "file"}
        else:
            archives = [ensure_archive(archive, archive_dir, settings, progress, owner) for archive in entry.archives]
            if entry.recipe == "mmseqs_prebuilt":
                for archive in entry.archives:
                    _extract_once(archive_dir / archive.filename, staging, programs, progress, archive.members,
                                  reserve_bytes, f"{entry.entry_id}.extract")
                _flatten(staging, entry.db_name)
                if entry.role == "uniref":
                    details.update(
                        _in_work_dir(work_dirs, entry.entry_id,
                                     lambda area: _taxonomy(staging, entry.db_name, programs, area),
                                     output_volume=staging, reserve_bytes=reserve_bytes)
                    )
            elif entry.recipe == "mmseqs_fasta":
                details.update(_fasta_database(entry, request, archive_dir, staging, programs, progress, reserve_bytes))
            else:  # pragma: no cover - validated by the catalogue
                raise InstallError(f"Unknown recipe {entry.recipe}")
            progress("verify", None, "steps")
            database = verify_mmseqs_database(staging, entry.db_name, profile=entry.role in {"uniref", "environmental"})
            if request.require_gpu and not database["gpu_compatible"]:
                raise InstallError(
                    f"{entry.entry_id} is not GPU-compatible (no padded layout); set gpu_compatible: false "
                    "to install it for CPU search only"
                )
            progress("index", None, "steps")
            details.update(
                _in_work_dir(work_dirs, entry.entry_id,
                             lambda area: _index(staging, entry.db_name, request.index, programs, area),
                             output_volume=staging, reserve_bytes=reserve_bytes)
            )
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            **entry.to_dict(),
            "entry_id": entry.entry_id,
            "gpu_compatible": database["gpu_compatible"],
            "dbtype": database["dbtype"],
            "archives": archives,
            "programs": {"mmseqs": programs.mmseqs_version},
            "installed_by": owner,
            "started_at": started,
            "finished_at": _now(),
            "details": details,
            "files": {
                path.name: path.stat().st_size
                for path in sorted(staging.iterdir())
                if path.is_file() and path.name not in {MANIFEST_FILE, READY_FILE} and not path.name.startswith(".")
            },
        }
        manifest["installed_bytes"] = sum(manifest["files"].values())
        progress("publish", None, "steps")
        atomic_write_json(staging / MANIFEST_FILE, manifest)
        digest = file_sha256(staging / MANIFEST_FILE)
        (staging / READY_FILE).write_text(f"{digest}\n", encoding="utf-8")
        os.rename(staging, target)
        if not keep_archives and entry.recipe != "file":
            for archive in entry.archives:
                (archive_dir / archive.filename).unlink(missing_ok=True)
    return EntryReport(
        entry.entry_id,
        "installed",
        path=str(target),
        manifest_sha256=digest,
        gpu_compatible=database["gpu_compatible"],
        archives=archives,
        details={"installed_bytes": manifest["installed_bytes"]},
    )


def _present(entry: CatalogEntry, target: Path) -> EntryReport:
    manifest = target / MANIFEST_FILE
    return EntryReport(
        entry.entry_id,
        "present",
        path=str(target),
        manifest_sha256=file_sha256(manifest),
        gpu_compatible=json.loads(manifest.read_text(encoding="utf-8")).get("gpu_compatible"),
    )


def _in_work_dir(
    work_dirs: list[Path],
    entry_id: str,
    step: Callable[[Path], dict[str, Any]],
    *,
    output_volume: Path,
    reserve_bytes: int,
) -> dict[str, Any]:
    """Run a step with temporary files in the first work directory that suffices.

    Work directories are tried in order; on exhausted space the partial
    temporary files are removed and the next directory is used. When the
    output (databases) volume itself is full, no fallback can help.

    Raises:
        InstallError: If no work directory is usable or the output volume is full.
    """
    errors = []
    for root in work_dirs:
        area = root / "cadd_fold_databases" / entry_id
        try:
            area.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            errors.append(f"{root}: {error}")
            continue
        try:
            result = step(area)
        except Exception as error:
            shutil.rmtree(area, ignore_errors=True)
            if not is_space_error(error):
                raise
            if _free_bytes(output_volume) < max(reserve_bytes, _OUTPUT_FULL_BYTES):
                raise InstallError(f"The databases volume {output_volume} is full: {error}") from error
            logger.warning("Work directory %s exhausted (%s); trying the next one", root, error)
            errors.append(f"{root}: {error}")
            continue
        shutil.rmtree(area, ignore_errors=True)
        return {**result, "work_dir": str(root)}
    raise InstallError(f"No usable work directory: {'; '.join(errors)}")


def _extract_once(archive: Path, staging: Path, programs: Programs, progress: Progress, members: tuple[str, ...],
                  reserve_bytes: int, log_name: str) -> None:
    marker = staging / f".extracted-{archive.name}"
    if marker.is_file():
        logger.info("%s already extracted into %s", archive.name, staging)
        return
    try:
        extract_archive(archive, staging, programs, progress, members=members, reserve_bytes=reserve_bytes,
                        log_name=log_name)
    except ArchiveCorrupt as error:
        moved = quarantine_archive(archive)
        raise InstallError(
            f"{error}. The archive was moved to {moved} (with its checksum records) and will be "
            "downloaded again on the next run"
        ) from error
    if members:
        for name in members:
            if not (staging / name).is_file():
                nested = [path for path in staging.rglob(name) if path.is_file()]
                if len(nested) != 1:
                    raise InstallError(f"Member {name} not found in {archive.name}")
                os.replace(nested[0], staging / name)
    marker.write_text(_now(), encoding="utf-8")


def _fasta_database(entry: CatalogEntry, request: InstallRequest, archive_dir: Path, staging: Path,
                    programs: Programs, progress: Progress, reserve_bytes: int) -> dict[str, Any]:
    fasta, *others = entry.archives
    db = entry.db_name
    built = staging / f".built-{db}"
    if not built.is_file():
        # Discard partial outputs of an interrupted build before starting over.
        for path in staging.glob(f"{db}*"):
            if path.is_file():
                path.unlink()
        progress("createdb", None, "steps")
        temporary = f"{db}_tmp"
        _mmseqs(programs, ["createdb", str(archive_dir / fasta.filename), temporary], cwd=staging,
                log_name=f"{entry.entry_id}.createdb")
        if request.require_gpu:
            _mmseqs(programs, ["makepaddedseqdb", temporary, db, "--threads", str(programs.threads)], cwd=staging,
                    log_name=f"{entry.entry_id}.pad")
            _mmseqs(programs, ["rmdb", temporary], cwd=staging, log_name=f"{entry.entry_id}.rmdb")
            _mmseqs(programs, ["rmdb", f"{temporary}_h"], cwd=staging, log_name=f"{entry.entry_id}.rmdb")
        else:
            _mmseqs(programs, ["mvdb", temporary, db], cwd=staging, log_name=f"{entry.entry_id}.mvdb")
        built.write_text(_now(), encoding="utf-8")
    for archive in others:
        _extract_once(archive_dir / archive.filename, staging, programs, progress, archive.members, reserve_bytes,
                      f"{entry.entry_id}.extract")
    return {"padded": request.require_gpu}


# ---------------------------------------------------------------------- activation
def read_active(databases_dir: Path) -> dict[str, Any]:
    """Current ``active.json`` (empty when nothing is active)."""
    path = databases_dir / ACTIVE_FILE
    if not path.is_file():
        return {"schema_version": ACTIVE_SCHEMA_VERSION, "databases": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def activate(databases_dir: Path, entries: list[CatalogEntry], owner: dict[str, Any]) -> dict[str, Any]:
    """Point each alias at a published, verified version.

    Raises:
        InstallError: If a version is not published or its manifest changed.
    """
    with exclusive_lock(databases_dir / ".locks" / "active.lock", owner):
        active = read_active(databases_dir)
        for entry in entries:
            target = databases_dir / entry.entry_id
            ready = target / READY_FILE
            if not ready.is_file():
                raise InstallError(f"Cannot activate {entry.entry_id}: not published")
            digest = file_sha256(target / MANIFEST_FILE)
            if ready.read_text(encoding="utf-8").strip() != digest:
                raise InstallError(f"Cannot activate {entry.entry_id}: manifest does not match {READY_FILE}")
            manifest = json.loads((target / MANIFEST_FILE).read_text(encoding="utf-8"))
            previous = active["databases"].get(entry.name)
            active["databases"][entry.name] = {
                "version": entry.version,
                "entry_id": entry.entry_id,
                "directory": entry.entry_id,
                "db_name": entry.db_name,
                "role": entry.role,
                "gpu_compatible": manifest.get("gpu_compatible"),
                "index": manifest.get("details", {}).get("index", "none"),
                "manifest_sha256": digest,
                "activated_at": _now(),
                "activated_by": owner.get("job_id"),
                "previous_version": previous.get("version") if previous else None,
            }
        active["schema_version"] = ACTIVE_SCHEMA_VERSION
        atomic_write_json(databases_dir / ACTIVE_FILE, active)
        return active


def resolve_installed(databases_dir: Path, name: str, version: str | None = None) -> dict[str, Any]:
    """Identity and path of an installed database version.

    Args:
        databases_dir: fold/databases installation directory.
        name: Database alias.
        version: Installed version; the active version when ``None``.

    Returns:
        dict: ``entry_id``, ``version``, ``db_path`` (absolute MMseqs2 database
        basename or file), ``manifest_sha256`` and ``gpu_compatible``.

    Raises:
        InstallError: If the version is not active/published or its manifest changed.
    """
    if version is None:
        active = read_active(databases_dir)["databases"].get(name)
        if active is None:
            raise InstallError(f"No active {name} database in {databases_dir / ACTIVE_FILE}; run fold/databases")
        version = active["version"]
    directory = databases_dir / f"{name}_{version}"
    ready = directory / READY_FILE
    if not ready.is_file():
        raise InstallError(f"{name} {version} is not installed in {databases_dir}")
    digest = file_sha256(directory / MANIFEST_FILE)
    if ready.read_text(encoding="utf-8").strip() != digest:
        raise InstallError(f"{directory / MANIFEST_FILE} does not match {READY_FILE}; the installation was modified")
    manifest = json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
    return {
        "name": name,
        "version": version,
        "entry_id": directory.name,
        "db_path": str(directory / manifest["db_name"]),
        "manifest_sha256": digest,
        "gpu_compatible": manifest.get("gpu_compatible"),
        "index": manifest.get("details", {}).get("index", "none"),
    }


def check_remote(archive: Archive, timeout: float) -> dict[str, Any]:
    """Dry-run check of one upstream archive (size and validators)."""
    try:
        remote = probe(archive.url, timeout=timeout, retries=1)
    except Exception as error:  # noqa: BLE001 - reported, not raised
        return {"reachable": False, "error": str(error)}
    return {
        "reachable": True,
        "size_bytes": remote.size,
        "size_matches_catalog": archive.size_bytes is None or remote.size == archive.size_bytes,
        "last_modified": remote.last_modified,
        "accepts_ranges": remote.accepts_ranges,
    }


def is_space_error(error: BaseException) -> bool:
    """Whether an exception reports exhausted storage."""
    return isinstance(error, SpaceExhausted) or (isinstance(error, OSError) and error.errno == errno.ENOSPC)
