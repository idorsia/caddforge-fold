"""Shared execution helpers for tools that run programs from engine environment packs."""

from __future__ import annotations

import logging
import os
import shutil
import sys
from pathlib import Path
from uuid import uuid4

from caddforge.core.env_cache import PackedEnvironment
from caddforge.core.filesystem import file_sha256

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
