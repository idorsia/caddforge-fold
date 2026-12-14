"""Immutable, content-addressed MSA cache.

Layout::

    <root>/v1/<kind>/<key[:2]>/<key>/
        entry.json      # identity, producer, files with SHA-256
        READY           # SHA-256 of entry.json (commit point)
        *.a3m
    <root>/.locks/<kind>-<key>.lock
    <root>/.tmp/<uuid>/

Keys hash the normalized query (sequence, or canonical chain composition for
paired MSAs) together with everything that changes the alignment: producer
versions, database identities (manifest digests) and search settings. Entries
are never modified; publication renames a verified temporary directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from caddforge.core.filesystem import atomic_write_json, copy_verified, file_sha256

CACHE_LAYOUT = "v1"
ENTRY_FILE = "entry.json"
READY_FILE = "READY"


class CacheError(RuntimeError):
    """A cache entry is corrupt or cannot be published."""


def cache_key(kind: str, identity: dict[str, Any]) -> str:
    """Deterministic key of a JSON-serializable identity."""
    encoded = json.dumps({"kind": kind, **identity}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CacheEntry:
    """A committed cache entry."""

    kind: str
    key: str
    directory: Path
    files: dict[str, str]
    metadata: dict[str, Any]

    def path(self, name: str) -> Path:
        return self.directory / name


class MSACache:
    """Content-addressed store with atomic publication."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def entry_dir(self, kind: str, key: str) -> Path:
        return self.root / CACHE_LAYOUT / kind / key[:2] / key

    def lock_path(self, kind: str, key: str) -> Path:
        return self.root / ".locks" / f"{kind}-{key}.lock"

    def lookup(self, kind: str, key: str) -> CacheEntry | None:
        """Committed entry, or ``None``. A corrupt committed entry is an error.

        Raises:
            CacheError: If ``READY`` does not match ``entry.json`` or a file is missing.
        """
        directory = self.entry_dir(kind, key)
        ready = directory / READY_FILE
        if not ready.is_file():
            return None
        record = directory / ENTRY_FILE
        if not record.is_file() or file_sha256(record) != ready.read_text(encoding="utf-8").strip():
            raise CacheError(f"Cache entry {directory} is corrupt ({ENTRY_FILE} does not match {READY_FILE})")
        metadata = json.loads(record.read_text(encoding="utf-8"))
        files = metadata["files"]
        missing = [name for name in files if not (directory / name).is_file()]
        if missing:
            raise CacheError(f"Cache entry {directory} is missing {', '.join(missing)}")
        return CacheEntry(kind, key, directory, files, metadata)

    def publish(self, kind: str, key: str, files: dict[str, Path], metadata: dict[str, Any]) -> CacheEntry:
        """Publish files under ``key``; an existing committed entry wins.

        Args:
            kind: ``unpaired`` or ``paired``.
            key: Cache key.
            files: Destination name to source file.
            metadata: Identity and provenance stored in ``entry.json``.

        Returns:
            CacheEntry: The committed entry (ours or a concurrent publisher's).
        """
        existing = self.lookup(kind, key)
        if existing is not None:
            return existing
        temporary = self.root / ".tmp" / uuid4().hex
        temporary.mkdir(parents=True)
        try:
            digests = {}
            for name, source in files.items():
                copy_verified(source, temporary / name)
                digests[name] = file_sha256(temporary / name)
            record = {
                **metadata,
                "kind": kind,
                "key": key,
                "files": digests,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            atomic_write_json(temporary / ENTRY_FILE, record)
            (temporary / READY_FILE).write_text(f"{file_sha256(temporary / ENTRY_FILE)}\n", encoding="utf-8")
            target = self.entry_dir(kind, key)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.rename(temporary, target)
            except OSError:
                if self.lookup(kind, key) is None:
                    raise
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
        entry = self.lookup(kind, key)
        if entry is None:  # pragma: no cover - defensive
            raise CacheError(f"Publication of {kind}/{key} did not commit")
        return entry

    def materialize(self, entry: CacheEntry, name: str, destination: Path) -> str:
        """Copy one file of an entry and verify it against the entry digest.

        Returns:
            str: SHA-256 of the copied file.

        Raises:
            CacheError: On a digest mismatch.
        """
        copy_verified(entry.path(name), destination)
        digest = file_sha256(destination)
        if digest != entry.files[name]:
            destination.unlink(missing_ok=True)
            raise CacheError(f"{entry.path(name)} does not match its cache digest")
        return digest
