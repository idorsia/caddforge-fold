"""Stand-in for md/minimize in Cofoldia tests (the fake receptors are backbone-only).

The real tool needs AmberTools and full-atom receptors. This replacement keeps the
md/minimize result contract (paths, metrics, ``extra.quality_flags`` and
``results/result_record.json``) and records each received config.

- FAKE_MINIMIZE_FAIL: pose-id substring whose minimization fails.
- FAKE_MINIMIZE_LOG: JSON-lines file receiving every received config.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from caddforge.core.job import Job, JobStatus
from caddforge.core.result import Result


def fake_minimize_run(self, job: Job, context=None) -> Result:
    run = Path(job.run_directory)
    pose_id = job.metadata.get("cofoldia", {}).get("pose_id", "")
    log = os.environ.get("FAKE_MINIMIZE_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"pose_id": pose_id, **self.config.model_dump(mode="json")}) + "\n")
    output = run / "results" / "minimize"
    record = run / "results" / "result_record.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    fail = os.environ.get("FAKE_MINIMIZE_FAIL")
    if fail and fail in pose_id:
        result = Result(job.id, "minimize", JobStatus.FAILED, metrics={"error": "ValueError: injected"},
                        paths={"result_record": record})
        result.save(record)
        return result
    structures = output / "structures"
    structures.mkdir(parents=True, exist_ok=True)
    paths = {
        "minimized_ligand": structures / "minimized_ligand.sdf",
        "minimized_protein": structures / "minimized_protein.pdb",
        "minimized_complex": structures / "minimized_complex.pdb",
        "diagnostics": output / "minimization" / "diagnostics.json",
    }
    shutil.copyfile(self.config.ligand_path, paths["minimized_ligand"])
    shutil.copyfile(self.config.protein_pdb_path, paths["minimized_protein"])
    shutil.copyfile(self.config.protein_pdb_path, paths["minimized_complex"])
    paths["diagnostics"].parent.mkdir(parents=True, exist_ok=True)
    paths["diagnostics"].write_text(json.dumps({"fake": True}), encoding="utf-8")
    result = Result(
        job.id,
        "minimize",
        JobStatus.COMPLETED,
        metrics={
            "convergence_status": "verified_converged",
            "ligand_heavy_atom_rmsd_angstrom": 0.25,
            "ligand_maximum_displacement_angstrom": 0.6,
            "pocket_backbone_heavy_atom_rmsd_angstrom": 0.1,
            "initial_physical_energy_kj_mol": -100.0,
            "final_physical_energy_kj_mol": -150.0,
        },
        paths={**paths, "result_record": record},
        extra={"quality_flags": [{"code": "residual_one_four_overlaps", "observed": 2, "threshold": 0}]},
    )
    result.save(record)
    return result
