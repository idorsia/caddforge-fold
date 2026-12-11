"""Persist plans and preparation attempts for Cofoldia phase children."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from caddforge.core.execution import prepare_workflow_job
from caddforge.core.filesystem import atomic_write_json, file_sha256
from caddforge.core.execution_state import ExecutionUncertainError, read_state
from caddforge.core.job import Job
from caddforge.core.job_registry import record_job

if TYPE_CHECKING:
    from .workflow import ChildSpec

logger = logging.getLogger(__name__)
_IO_ERRORS = {"OSError", "FileNotFoundError", "PermissionError", "TimeoutError", "BlockingIOError"}


def _serialize_spec(spec: ChildSpec, directory: Path) -> dict[str, Any]:
    """Record the original config before attempting any child preparation."""
    config = spec.config.model_copy(update={"run_directory": directory / spec.key})
    return {"key": spec.key, "tool": spec.tool, "config": config.model_dump(mode="json"), "metadata": spec.metadata}


def store_specs(entry: dict[str, Any], specs: list[ChildSpec]) -> None:
    """Retain the original plan outside the repeatedly updated campaign ledger."""
    directory = Path(entry["run_directory"])
    path = directory / "phase_specs.json"
    if not path.exists():
        atomic_write_json(path, [_serialize_spec(spec, directory) for spec in specs])
    entry["specs_sha256"] = file_sha256(path)


def retryable_preparation(item: dict[str, Any]) -> bool:
    """Use an explicit flag or the error type persisted by legacy campaigns."""
    return bool(item.get("retryable", item.get("error", "").partition(":")[0] in _IO_ERRORS))


def _prepare_child(tool: Any, config: Any) -> Job:
    directory = Path(config.run_directory)
    metadata_path = directory / "metadata.json"
    if metadata_path.is_file():
        child = Job.from_metadata_dict(json.loads(metadata_path.read_text(encoding="utf-8")))
        prior = tool.config_cls.model_validate_json((directory / "config.json").read_text(encoding="utf-8"))
        if Path(child.run_directory).resolve() != directory.resolve() or prior != config or read_state(child):
            raise ExecutionUncertainError(f"Cannot adopt previously prepared child at {directory}")
        return child
    return prepare_workflow_job(tool.workflow_cls(config), config, backend_name=config.backend)


def prepare_children(
    entry: dict[str, Any], name: str, resolve_tool: Callable[[str], Any],
    registry_path: Path, save: Callable[[], None],
) -> None:
    """Attempt missing preparation once per coordinator invocation and retain evidence."""
    done = {item["key"] for item in entry["children"]}
    pending = {item["key"]: item for item in entry["preparation_failures"]}
    path = Path(entry["run_directory"]) / "phase_specs.json"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["specs_sha256"]:
        raise ValueError(f"Phase preparation plan changed after submission: {path}")
    specs = json.loads(data)
    for spec in specs:
        key = spec["key"]
        previous = pending.get(key)
        if key in done or (previous and not retryable_preparation(previous)):
            continue
        if previous:
            history = entry.setdefault("preparation_history", [])
            if previous not in history:
                history.append(previous)
            save()
        tool = resolve_tool(spec["tool"])
        config = tool.config_cls.model_validate(spec["config"])
        try:
            child = _prepare_child(tool, config)
        except ExecutionUncertainError:
            raise
        except (OSError, ValueError, RuntimeError) as error:
            logger.exception("Preparation of %s/%s failed", name, key)
            pending[key] = {
                "key": key, "error": f"{type(error).__name__}: {error}",
                "metadata": spec["metadata"], "retryable": isinstance(error, OSError),
                "attempt": int(previous.get("attempt", 1)) + 1 if previous else 1,
            }
        else:
            child.metadata["cofoldia"] = {**spec["metadata"], "key": key, "phase": name}
            child.save_metadata(Path(child.run_directory) / "metadata.json")
            record_job(child, registry_path=registry_path)
            entry["children"].append({**spec, "job_id": child.id, "run_directory": str(child.run_directory)})
            pending.pop(key, None)
        entry["preparation_failures"] = list(pending.values())
        save()
    order = {spec["key"]: index for index, spec in enumerate(specs)}
    ordered_children = sorted(entry["children"], key=lambda item: order.get(item["key"], len(order)))
    if not entry["planned"] or entry["children"] != ordered_children:
        entry["children"] = ordered_children
        entry["planned"] = True
        save()
