"""Versioned pose manifest: the primary, downstream-bindable output.

Each row binds one coordinate-bearing pose SDF (one-based record index) to the
receptor and complex of the same prediction, its atom map and the authoritative
input chemistry. Paths are relative to the manifest directory. Manifests are the
commit point of a prediction: they are published only after every file they
reference has been published and verified against ``manifest_checksums.json``.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from caddforge.core.filesystem import atomic_write_json
from caddforge.core.molecule_files import iter_sdf_records

SCHEMA_NAME = "cadd_fold.pose_manifest"
SCHEMA_VERSION = 1
PATH_COLUMNS = (
    "native_confidence_file",
    "pose_file",
    "receptor_file",
    "complex_file",
    "atom_map_file",
    "qc_file",
    "authoritative_ligand_file",
)
POSE_COLUMNS = (
    "pose_id",
    "parent_id",
    "ligand_id",
    "microstate_id",
    "source",
    "engine",
    "engine_version",
    "seed",
    "sample",
    "qc_class",
    "qc_flags",
    "execution_error",
    "ensemble_complete",
    "native_ranking_metric",
    "native_ranking_score",
    "native_confidence_file",
    "pose_file",
    "source_record_index",
    "receptor_file",
    "complex_file",
    "atom_map_file",
    "qc_file",
    "authoritative_ligand_file",
    "authoritative_record_index",
)
MICROSTATE_COLUMNS = (
    "microstate_id",
    "ligand_id",
    "authoritative_record_index",
    "engine",
    "status",
    "expected_members",
    "produced_members",
    "missing_members",
    "execution_errors",
    "execution_complete",
    "poses",
    "usable_poses",
)
# Written last; the usable manifest is the downstream commit point.
COMMIT_ORDER = (
    "manifest_checksums.json",
    "provenance.json",
    "microstates.csv",
    "pose_manifest.schema.json",
    "pose_manifest.csv",
    "usable_pose_manifest.csv",
)


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    """Write rows with a fixed column order; missing values become empty."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.pending")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _cell(row.get(column)) for column in columns})
    temporary.replace(path)


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def csv_has_rows(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open(newline="", encoding="utf-8") as handle:
        return next(csv.DictReader(handle), None) is not None


def csv_text(columns: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    """Render a stable view that can be compared before replacing it."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows({column: _cell(row.get(column)) for column in columns} for row in rows)
    return buffer.getvalue()


def resolve_path(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def sdf_record(records: list[str], path: Path, index: int | str | None) -> str:
    """Resolve one authoritative record using a one-based index."""
    if index in (None, "") and len(records) != 1:
        raise ValueError(f"An explicit source_record_index is required for {path}")
    number = int(index) if index not in (None, "") else 1
    if not 1 <= number <= len(records):
        raise ValueError(f"source_record_index {number} is outside 1..{len(records)} for {path}")
    return records[number - 1]


def read_sdf_records(path: Path) -> list[str]:
    """Read normalized SDF records using Core's streaming parser."""
    return list(iter_sdf_records(path))


def is_usable(row: dict[str, Any], *, allow_partial_ensemble: bool) -> bool:
    """Assessed, non-fatal pose of a complete (or explicitly accepted) ensemble."""
    return (
        not row.get("execution_error")
        and row["qc_class"] in {"repairable", "plausible"}
        and (bool(row["ensemble_complete"]) or allow_partial_ensemble)
    )


def write_pose_manifests(
    directory: Path, rows: list[dict[str, Any]], *, allow_partial_ensemble: bool
) -> None:
    """Write the full audit manifest, the usable subset and the schema record."""
    write_csv(directory / "pose_manifest.csv", POSE_COLUMNS, rows)
    write_csv(
        directory / "usable_pose_manifest.csv",
        POSE_COLUMNS,
        [row for row in rows if is_usable(row, allow_partial_ensemble=allow_partial_ensemble)],
    )
    atomic_write_json(
        directory / "pose_manifest.schema.json",
        {
            "schema": SCHEMA_NAME,
            "version": SCHEMA_VERSION,
            "columns": list(POSE_COLUMNS),
            "paths": "relative to the manifest directory; checksums in manifest_checksums.json",
            "record_index": "one-based",
            "qc_class": {
                "fatal": "scientific identity rejection",
                "repairable": "identity intact, geometry checks fail",
                "plausible": "all executed checks pass",
                "not_assessed": "execution error; see execution_error",
            },
            "manifests": {
                "pose_manifest.csv": "all poses (audit)",
                "usable_pose_manifest.csv": "assessed, non-fatal poses of complete ensembles",
            },
        },
    )


def referenced_files(rows: list[dict[str, Any]]) -> set[str]:
    """Relative paths of every file a manifest row references."""
    return {str(row[column]) for row in rows for column in PATH_COLUMNS if row.get(column)}


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (list, tuple)):
        return ";".join(str(item) for item in value)
    return value
