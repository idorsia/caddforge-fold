"""Combine committed prediction evidence into ligand-preserving chunk views."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from ..chemistry import safe_identifier
from ..manifest import PATH_COLUMNS as MANIFEST_PATH_COLUMNS
from ..manifest import csv_rows as _rows, csv_text as _csv_text, resolve_path as _resolve


def prediction_phase_name(engine: str) -> str:
    return f"predict-{safe_identifier(engine)}"


def prediction_outcomes(
    root: Path, state: dict[str, Any], records: dict[str, dict[str, Any]],
    failures: dict[str, str], *, allow_partial_ensemble: bool,
) -> list[dict[str, Any]]:
    """Check the entire ensemble before producing ordered downstream views."""
    chunks = state["chunks"]
    chunk_of = {member: chunk["index"] for chunk in chunks for member in chunk["microstates"]}
    views: dict[int, list[str]] = {chunk["index"]: [] for chunk in chunks}
    manifests: list[tuple[str, str, Path]] = []
    for engine, record in records.items():
        entry = state["phases"][prediction_phase_name(engine)]
        results = {child["key"]: child for child in record["children"]}
        owned: set[str] = set()
        # A chunk used library order to visit its prediction groups. Group
        # order remains the same across chunk views.
        planned = [*entry["children"], *entry.get("preparation_failures", [])]
        for item in planned:
            child = results.get(item["key"], {})
            paths = child.get("paths", {})
            executed = _executed_microstates(paths.get("microstates"), allow_partial_ensemble)
            for member in _job_microstates(item, chunks):
                owned.add(member)
                if not executed.get(member, False):
                    reason = item.get("error") or child.get("error") or "prediction job produced no result"
                    failures.setdefault(member, f"prediction ({engine}): {reason}")
            if usable := paths.get("usable_pose_manifest"):
                manifests.append((engine, item["key"], Path(usable)))
        for member in chunk_of.keys() - owned:
            failures.setdefault(member, f"prediction ({engine}): no prediction job was planned")

    eligible = chunk_of if allow_partial_ensemble else {
        member: chunk for member, chunk in chunk_of.items() if member not in failures
    }
    for engine, key, manifest in manifests:
        if not manifest.is_file():
            continue
        grouped: dict[int, list[dict[str, str]]] = {}
        rows = _rows(manifest)
        for row in rows:
            chunk = eligible.get(row["microstate_id"])
            if chunk is not None:
                grouped.setdefault(chunk, []).append(row)
        for chunk, selected in grouped.items():
            view = _chunk_view(root, manifest, selected, len(rows), engine, key, chunk)
            views[chunk].append(str(view))
    return [{**chunk, "usable_manifests": views[chunk["index"]]} for chunk in chunks]

def _job_microstates(item: dict[str, Any], chunks: list[dict[str, Any]]) -> list[str]:
    """Microstates one prediction job covers (earlier campaigns record only the chunk)."""
    metadata = item.get("metadata", {})
    if metadata.get("microstates"):
        return list(metadata["microstates"])
    chunk = next((c for c in chunks if c["index"] == metadata.get("chunk")), None)
    return list(chunk["microstates"]) if chunk else []

def _chunk_view(
    root: Path, manifest: Path, selected: list[dict[str, str]], total: int, engine: str, key: str, chunk: int,
) -> Path:
    """Use the original manifest when all rows belong to this view."""
    if len(selected) == total:
        return manifest

    for row in selected:
        for column in MANIFEST_PATH_COLUMNS:
            if row.get(column):
                row[column] = str(_resolve(manifest, row[column]))
    view = root / "views" / f"{safe_identifier(engine)}__{key}__chunk_{chunk:04d}.csv"
    view.parent.mkdir(parents=True, exist_ok=True)
    columns = tuple(selected[0])
    content = _csv_text(columns, selected)
    if not view.is_file() or view.read_text(encoding="utf-8") != content:
        temporary = view.with_name(f".{view.name}.pending")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(view)
    return view

def _executed_microstates(microstates_csv: str | None, allow_partial_ensemble: bool) -> dict[str, bool]:
    """Execution completeness per microstate from one prediction job's microstates.csv."""
    executed: dict[str, bool] = {}
    if not microstates_csv or not Path(microstates_csv).is_file():
        return executed
    with Path(microstates_csv).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            ok = row["execution_complete"] in {"1", "True", "true"} or (
                allow_partial_ensemble and int(row["produced_members"] or 0) > 0
            )
            executed[row["microstate_id"]] = executed.get(row["microstate_id"], True) and ok
    return executed

