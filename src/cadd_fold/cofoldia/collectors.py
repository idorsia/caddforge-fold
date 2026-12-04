"""Phase collectors of ``fold/cofoldia``.

Each phase is one core execution graph: independent child jobs plus a collector
that runs as the graph's finalizer on the phase's worker backend (never during
status refresh). Collectors read committed child results, perform the
phase's normalization and commit a small phase record. They are module-level
functions so Slurm workers can unpickle them.
"""

from __future__ import annotations

import csv
import logging
import os
from pathlib import Path
from typing import Any

from caddforge.core.filesystem import atomic_write_json, file_sha256
from caddforge.core.job import Job, JobStatus
from caddforge.core.result import Result
from caddforge.core.task_graph import read_task_result

logger = logging.getLogger(__name__)

PHASE_RECORD = "phase_record.json"
DOCKING_MANIFEST = "docking_pose_manifest.csv"
DOCKING_COLUMNS = (
    "pose_id",
    "parent_id",
    "ligand_id",
    "microstate_id",
    "source",
    "engine",
    "seed",
    "sample",
    "pose_rank",
    "qc_class",
    "qc_flags",
    "execution_error",
    "pose_file",
    "source_record_index",
    "receptor_file",
    "complex_file",
    "qc_file",
    "minimizedAffinity",
    "CNNscore",
    "CNNaffinity",
    "gnina_job_id",
)


def _roots(job: Job) -> tuple[Path, Path]:
    """Physical results directory and its published location (for relative paths)."""
    physical = Path(job.run_directory) / "results"
    published = Path(job.metadata.get("publication_root") or job.run_directory) / "results"
    physical.mkdir(parents=True, exist_ok=True)
    return physical, published


def _child_records(children: list[Job]) -> list[dict[str, Any]]:
    records = []
    for child in children:
        result = read_task_result(child)
        records.append(
            {
                "key": child.metadata.get("cofoldia", {}).get("key", child.id),
                "job_id": child.id,
                "status": result.status.value if result else "MISSING",
                "paths": {name: str(path) for name, path in (result.paths if result else {}).items()},
                "metrics": dict(result.metrics) if result else {},
                "error": (result.metrics.get("error") if result else "no committed result") or "",
            }
        )
    return records


def collect_children(job: Job, config: Any, children: list[Job]) -> Result:
    """Commit the outcome of every child (paths, status, error)."""
    physical, _ = _roots(job)
    records = _child_records(children)
    atomic_write_json(physical / PHASE_RECORD, {"phase": job.metadata.get("cofoldia_phase"), "children": records})
    failed = [record for record in records if record["status"] != JobStatus.COMPLETED.value]
    metrics: dict[str, Any] = {"children": len(records), "children_failed": len(failed)}
    if failed:
        metrics["error"] = f"{len(failed)} of {len(records)} child jobs did not complete"
    return Result(
        job.id,
        job.tool_name,
        JobStatus.FAILED if failed else JobStatus.COMPLETED,
        metrics=metrics,
        paths={"phase_record": physical / PHASE_RECORD},
    )


def collect_docking(job: Job, config: Any, children: list[Job]) -> Result:
    """Normalize GNINA poses onto the authoritative microstate chemistry and QC them.

    Each docked pose is mapped onto the authoritative record (bond orders, charges
    and hydrogens restored, stereochemistry checked) exactly like cofolded poses,
    so both sources share one ligand graph downstream. Identity failures are fatal
    QC results; GNINA crashes are execution errors of the representative.
    """
    from rdkit import Chem

    from ..chemistry import load_microstates, map_prediction
    from ..qc import classify

    physical, published = _roots(job)
    records = _child_records(children)
    rows: list[dict[str, Any]] = []
    for child, record in zip(children, records):
        meta = child.metadata.get("cofoldia", {})
        base = {
            "parent_id": meta.get("parent_pose_id", ""),
            "ligand_id": meta.get("ligand_id", ""),
            "microstate_id": meta.get("microstate_id", ""),
            "source": "gnina",
            "engine": "gnina",
            "seed": meta.get("seed", ""),
            "gnina_job_id": child.id,
        }
        if record["status"] != JobStatus.COMPLETED.value or "pose_manifest_csv" not in record["paths"]:
            record["normalized"] = 0
            continue
        microstates = {
            item.microstate_id: item
            for item in load_microstates(Path(meta["chunk_ligands_path"]), id_property=meta.get("ligand_id_property"))
        }
        microstate = microstates[meta["microstate_id"]]
        manifest = Path(record["paths"]["pose_manifest_csv"])
        with manifest.open(newline="", encoding="utf-8") as handle:
            produced = list(csv.DictReader(handle))
        normalized = 0
        for source in produced:
            rank = source.get("pose_rank") or "1"
            pose_id = f"{base['parent_id']}__gnina_p{int(rank):02d}"
            directory = physical / "poses" / pose_id
            directory.mkdir(parents=True, exist_ok=True)
            row = {**base, "pose_id": pose_id, "sample": rank, "pose_rank": rank, "source_record_index": 1,
                   "minimizedAffinity": source.get("minimizedAffinity", ""), "CNNscore": source.get("CNNscore", ""),
                   "CNNaffinity": source.get("CNNaffinity", "")}
            try:
                if source.get("scene_error"):
                    raise ValueError(source["scene_error"])
                pose_path = _resolve(manifest, source["pose_file"])
                receptor_path = _resolve(manifest, source["receptor_file"])
                index = int(source["source_record_index"])
                from caddforge.core.molecule_files import iter_sdf_records

                records_text = list(iter_sdf_records(pose_path))
                docked = Chem.MolFromMolBlock(records_text[index - 1], sanitize=False, removeHs=False)
                if docked is None:
                    raise ValueError(f"unreadable GNINA record {pose_path}#{index}")
                elements = [atom.GetAtomicNum() for atom in docked.GetAtoms()]
                coordinates = docked.GetConformer().GetPositions()
                mapping = map_prediction(microstate, elements, coordinates)
                pose_file = directory / "ligand.sdf"
                if mapping.molecule is not None:
                    molecule = mapping.molecule
                    molecule.SetProp("_Name", pose_id)
                    for key in ("pose_id", "microstate_id", "ligand_id"):
                        molecule.SetProp(key, str(row[key]))
                    for key in ("minimizedAffinity", "CNNscore", "CNNaffinity"):
                        if row[key]:
                            molecule.SetProp(key, str(row[key]))
                    writer = Chem.SDWriter(str(pose_file))
                    try:
                        writer.write(molecule)
                    finally:
                        writer.close()
                qc = classify(
                    fatal=list(mapping.fatal),
                    pose_path=pose_file if pose_file.is_file() else None,
                    receptor_path=receptor_path,
                    run_posebusters=bool(job.metadata.get("cofoldia_options", {}).get("run_posebusters", True)),
                )
                atomic_write_json(
                    directory / "qc.json",
                    {"qc_class": qc.qc_class, "flags": qc.flags, "checks": qc.checks,
                     "atom_map": {str(k): v for k, v in mapping.atom_map.items()}, "chemistry": mapping.notes},
                    default=str,
                )
                row.update(
                    qc_class=qc.qc_class,
                    qc_flags=";".join(qc.flags),
                    execution_error="",
                    pose_file=_relative(pose_file, physical, published) if pose_file.is_file() else "",
                    receptor_file=_relative_external(receptor_path, published),
                    complex_file="",
                    qc_file=_relative(directory / "qc.json", physical, published),
                )
                normalized += 1
            except Exception as error:  # an unusable docked pose is reported, not fatal to the phase
                logger.exception("Docked pose %s could not be normalized", pose_id)
                row.update(qc_class="not_assessed", qc_flags="", execution_error=f"{type(error).__name__}: {error}",
                           pose_file="", receptor_file="", complex_file="", qc_file="")
            rows.append(row)
        record["normalized"] = normalized
    _write_csv(physical / DOCKING_MANIFEST, DOCKING_COLUMNS, rows)
    checksums = {
        name: file_sha256(physical / name)
        for row in rows
        for name in (row.get("pose_file"), row.get("qc_file"))
        if name and (physical / name).is_file()
    }
    atomic_write_json(physical / "docking_checksums.json", {"algorithm": "sha256", "files": checksums})
    atomic_write_json(physical / PHASE_RECORD, {"phase": job.metadata.get("cofoldia_phase"), "children": records})
    failed = [record for record in records if record["status"] != JobStatus.COMPLETED.value]
    metrics: dict[str, Any] = {
        "representatives": len(records),
        "representatives_failed": len(failed),
        "docked_poses": len(rows),
        "docked_poses_usable": sum(1 for row in rows if row["qc_class"] in {"plausible", "repairable"}),
    }
    if failed:
        metrics["error"] = f"GNINA failed for {len(failed)} of {len(records)} representatives"
    return Result(
        job.id,
        job.tool_name,
        JobStatus.FAILED if failed else JobStatus.COMPLETED,
        metrics=metrics,
        paths={"phase_record": physical / PHASE_RECORD, "docking_pose_manifest": physical / DOCKING_MANIFEST},
    )


def _resolve(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def _relative(path: Path, physical: Path, published: Path) -> str:
    return str(Path(path).resolve().relative_to(physical.resolve()))


def _relative_external(path: Path, published: Path) -> str:
    """Path of a published file relative to the published manifest directory."""
    return os.path.relpath(Path(path).resolve(), published.resolve())


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.pending")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: "" if row.get(column) is None else row.get(column) for column in columns})
    temporary.replace(path)
