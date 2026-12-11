"""Exclusive, leased lock files that work on shared filesystems without byte-range locks.

CIFS mounts with ``nobrl`` do not propagate ``flock`` between hosts, so a lock is
an ``O_EXCL`` file holding its owner. The holder refreshes ``heartbeat_at`` from a
background thread; a lock whose heartbeat is older than its lease is stale on
every host (for example after a Slurm time limit or ``scancel``). On the holder's
own host a lock of a dead process is stale immediately. Reclaiming is serialized
by a short-lived second lock so two processes cannot both take over one lock.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

logger = logging.getLogger(__name__)

#: A lock without a heartbeat for this long is stale on every host.
DEFAULT_LEASE_SECONDS = 900.0
#: Holders refresh their heartbeat at this interval.
HEARTBEAT_SECONDS = 60.0
#: Reclaim locks are held for a moment only; older ones are abandoned.
RECLAIM_LEASE_SECONDS = 120.0


class LockedError(RuntimeError):
    """Another live process holds the lock."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lock_holder(path: Path) -> dict[str, Any]:
    """Owner record of a lock file (empty if missing or unreadable)."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def lock_is_stale(holder: dict[str, Any], *, now: datetime | None = None) -> bool:
    """Whether a lock record belongs to a dead process or an expired lease.

    Records without a heartbeat (written by older versions) expire only through
    the same-host process check.
    """
    if not holder:
        return False
    if holder.get("host") == socket.gethostname() and not _pid_alive(int(holder.get("pid", 0) or 0)):
        return True
    heartbeat = holder.get("heartbeat_at")
    if not heartbeat:
        return False
    lease = float(holder.get("lease_seconds", DEFAULT_LEASE_SECONDS))
    try:
        age = ((now or _now()) - datetime.fromisoformat(heartbeat)).total_seconds()
    except ValueError:
        return False
    return age > lease


def _write_record(path: Path, record: dict[str, Any]) -> None:
    """Replace the content of a held lock atomically (same directory rename)."""
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(record), encoding="utf-8")
    os.replace(temporary, path)


def _create(path: Path, record: dict[str, Any]) -> bool:
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(record, handle)
    return True


def _reclaim(path: Path, judged: dict[str, Any]) -> None:
    """Remove a stale lock if it still has the judged owner (serialized)."""
    guard = path.with_name(f"{path.name}.reclaim")
    record = {"host": socket.gethostname(), "pid": os.getpid(), "heartbeat_at": _now().isoformat(),
              "lease_seconds": RECLAIM_LEASE_SECONDS}
    if not _create(guard, record):
        if lock_is_stale(lock_holder(guard)):
            guard.unlink(missing_ok=True)
        return
    try:
        current = lock_holder(path)
        same_owner = all(current.get(key) == judged.get(key) for key in ("host", "pid", "created_at", "token"))
        if current and same_owner and lock_is_stale(current):
            logger.warning(
                "Reclaiming stale lock %s of %s pid %s (job %s)",
                path, current.get("host"), current.get("pid"), current.get("job_id"),
            )
            path.unlink(missing_ok=True)
    finally:
        guard.unlink(missing_ok=True)


@contextmanager
def exclusive_lock(
    path: Path,
    owner: dict[str, Any],
    *,
    lease_seconds: float = DEFAULT_LEASE_SECONDS,
    heartbeat_seconds: float = HEARTBEAT_SECONDS,
) -> Iterator[None]:
    """Hold an exclusive, leased lock file for the duration of the block.

    Raises:
        LockedError: If another live owner holds the lock.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = _now().isoformat()
    record = {
        **owner,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "created_at": now,
        "heartbeat_at": now,
        "lease_seconds": lease_seconds,
        "token": uuid4().hex,
    }
    for _ in range(3):
        if _create(path, record):
            break
        holder = lock_holder(path)
        if lock_is_stale(holder):
            _reclaim(path, holder)
            continue
        raise LockedError(
            f"{path} is held by {holder.get('host', '?')} pid {holder.get('pid', '?')} "
            f"(job {holder.get('job_id', '?')}, heartbeat {holder.get('heartbeat_at', 'n/a')}); "
            f"it expires {lease_seconds:.0f}s after its last heartbeat"
        )
    else:
        raise LockedError(f"Cannot acquire {path}")

    stop = threading.Event()

    def refresh() -> None:
        while not stop.wait(heartbeat_seconds):
            if lock_holder(path).get("token") != record["token"]:
                logger.error("Lock %s was taken over; this process no longer holds it", path)
                return
            record["heartbeat_at"] = _now().isoformat()
            try:
                _write_record(path, record)
            except OSError:
                logger.warning("Cannot refresh lock %s; retrying", path, exc_info=True)

    thread = threading.Thread(target=refresh, name=f"lock-heartbeat-{path.name}", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)
        if lock_holder(path).get("token") == record["token"]:
            path.unlink(missing_ok=True)
