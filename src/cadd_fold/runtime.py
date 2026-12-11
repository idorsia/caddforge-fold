"""Shared execution helpers for tools that run programs from engine environment packs."""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from caddforge.core.env_cache import PackedEnvironment
from caddforge.core.filesystem import file_sha256
from pydantic import AfterValidator, AliasChoices, Field

logger = logging.getLogger(__name__)

OFFLINE_PROXY = "http://127.0.0.1:9"
_STRIPPED_PREFIXES = ("PYTHON", "CONDA", "MAMBA", "VIRTUAL_ENV", "PIXI")
_PROXY_VARIABLES = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy")


class InputChangedError(RuntimeError):
    """An input no longer matches the digest reviewed at submission."""


def node_local_path(value: Path | str) -> Path:
    """Expand ``~``/``${VAR}`` and make a compute-node path absolute without resolving links.

    Node-local paths such as environment caches are interpreted on the worker. Resolving
    symbolic links on the submitting host (for example ``/scratch`` linked to a local data
    volume) would bind a path that does not exist on compute nodes.

    Args:
        value: Configured path.

    Returns:
        Path: Normalized absolute path.
    """
    return Path(os.path.abspath(os.path.expanduser(os.path.expandvars(str(value)))))


def _normalize_cache_path(value: Path | None) -> Path | None:
    return None if value is None else node_local_path(value)


EngineEnvCacheDir = Annotated[
    Path | None,
    AfterValidator(_normalize_cache_path),
    Field(validation_alias=AliasChoices("engine_env_cache_dir", "environment_cache_dir")),
]


def pack_environment(
    environment: PackedEnvironment,
    *,
    threads: int,
    offline: bool = True,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Isolated subprocess environment for programs from a verified pack.

    Args:
        environment: Acquired environment pack.
        threads: Thread count exported to OpenMP/MKL.
        offline: Block incidental downloads through proxy and hub variables.
            Best effort only; enforced isolation requires a site firewall.
        extra: Tool-specific variables applied last.

    Returns:
        dict[str, str]: Environment for ``subprocess``.
    """
    worker_prefix = str(Path(sys.prefix).resolve())
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(_STRIPPED_PREFIXES)
        and key != "LD_LIBRARY_PATH"
        # Activation variables of the worker environment (for example RDBASE)
        # would make the program load data belonging to another installation.
        and not (key != "PATH" and (value == worker_prefix or value.startswith(worker_prefix + os.sep)))
    }
    env["PATH"] = f"{environment.bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    env["CONDA_PREFIX"] = str(environment.root)
    # Only the verified pack may supply Python packages.
    env["PYTHONNOUSERSITE"] = "1"
    env.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    if offline:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
        for name in _PROXY_VARIABLES:
            env[name] = OFFLINE_PROXY
        env["no_proxy"] = env["NO_PROXY"] = "localhost,127.0.0.1"
    env.update(extra or {})
    return env


def stage_verified_file(source: Path, expected_sha256: str, cache_root: Path) -> Path:
    """Copy an immutable input into a node-local, digest-keyed cache and verify it.

    Args:
        source: Shared input (for example a model checkpoint).
        expected_sha256: Reviewed digest.
        cache_root: Node-local cache directory.

    Returns:
        Path: Verified local copy whose bytes are consumed by the engine.

    Raises:
        InputChangedError: If the copied bytes differ from the reviewed digest.

    A cached copy is re-hashed on every use: node-local disks are shared by
    jobs, and a marker file would only prove that the copy *was* correct.
    A damaged cached copy is replaced atomically, so concurrent readers of the
    old file keep a consistent (if damaged) inode and later readers get the
    restaged bytes.
    """
    destination = cache_root / expected_sha256 / source.name
    if destination.is_file():
        cached = file_sha256(destination)
        if cached == expected_sha256:
            return destination
        logger.warning(
            "Cached copy %s does not match its digest (sha256 %s, expected %s); restaging from %s",
            destination,
            cached,
            expected_sha256,
            source,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, temporary)
        digest = file_sha256(temporary)
        if digest != expected_sha256:
            raise InputChangedError(
                f"{source} does not match its reviewed digest (sha256 {digest}, reviewed {expected_sha256})"
            )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


EXTRACTION_MANIFEST = ".cadd_fold_extracted.json"


def _tree_sizes(root: Path) -> dict[str, int]:
    return {
        str(path.relative_to(root)): path.stat().st_size
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.is_symlink() and path.name != EXTRACTION_MANIFEST
    }


def extract_verified_archive(archive: Path, archive_sha256: str, cache_root: Path) -> Path:
    """Unpack a verified tar archive once per node into a digest-keyed directory.

    Args:
        archive: Staged archive whose digest was verified.
        archive_sha256: That digest; it names the extraction directory.
        cache_root: Node-local cache directory.

    Returns:
        Path: Extraction directory.

    Raises:
        InputChangedError: If the archive contains unsafe members.

    Extraction goes to a private temporary directory that is renamed into place,
    so concurrent jobs never see a partial tree; a job losing the race discards
    its copy. Every use compares the tree with the file sizes recorded at
    extraction and re-extracts a damaged tree. Unsafe members (absolute paths,
    links leaving the tree, devices) are rejected by the ``data`` filter.
    """
    import tarfile

    root = cache_root / "extracted"
    destination = root / archive_sha256
    manifest = destination / EXTRACTION_MANIFEST
    if manifest.is_file():
        try:
            recorded = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        except (OSError, ValueError, KeyError):
            recorded = None
        if recorded is not None and _tree_sizes(destination) == recorded:
            return destination
        logger.warning("Extracted tree %s does not match its manifest; re-extracting %s", destination, archive)
        damaged = root / f".{archive_sha256}.damaged.{uuid4().hex}"
        try:
            os.replace(destination, damaged)
        except OSError:
            logger.warning("Cannot move damaged tree %s aside", destination, exc_info=True)
        shutil.rmtree(damaged, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / f".{archive_sha256}.{uuid4().hex}.tmp"
    try:
        with tarfile.open(archive) as handle:
            try:
                handle.extractall(temporary, filter="data")
            except tarfile.FilterError as error:
                raise InputChangedError(f"{archive} contains an unsafe member: {error}") from error
        (temporary / EXTRACTION_MANIFEST).write_text(
            json.dumps({"archive_sha256": archive_sha256, "files": _tree_sizes(temporary)}), encoding="utf-8"
        )
        try:
            os.rename(temporary, destination)
        except OSError:
            if not (destination / EXTRACTION_MANIFEST).is_file():
                raise
            logger.info("Another job extracted %s first; using its tree", archive)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return destination
