"""Derive a Slurm smoke-test configuration from the local smoke inputs.

Copies the ligand library to shared storage (workers cannot see local disks) and
writes a fold/predict config with a GPU worker profile and a shared run directory.

Usage:
    python prepare_slurm_smoke.py <local-smoke-dir> <shared-dir> --worker-pack <pack> [--gres gpu:1]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml
from caddforge.core.filesystem import copy_verified

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("local_dir", type=Path)
    parser.add_argument("shared_dir", type=Path)
    parser.add_argument("--worker-pack", type=Path, required=True)
    parser.add_argument("--gres", default="gpu:1")
    parser.add_argument("--partition", required=True, help="Slurm GPU partition")
    parser.add_argument("--registry", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    config = yaml.safe_load((args.local_dir / "predict.yaml").read_text())
    shared = args.shared_dir.resolve()
    shared.mkdir(parents=True, exist_ok=True)
    copy_verified(args.local_dir / "ligands.sdf", shared / "ligands.sdf")
    config.update(
        {
            "ligands_path": str(shared / "ligands.sdf"),
            "run_directory": str(shared / "run"),
            "registry_path": str(args.registry),
            "environment_cache_dir": None,
            "job_name": "t4l-l99a-slurm-smoke",
            "backend": "slurm",
            "slurm_partition": args.partition,
            "slurm_time": "01:00:00",
            "slurm_cpus_per_task": 8,
            "sbatch_options": [f"--gres={args.gres}", "--mem=32G"],
            "slurm_env_pack_path": str(args.worker_pack),
        }
    )
    (shared / "predict.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    logger.info("Wrote %s", shared / "predict.yaml")


if __name__ == "__main__":
    main()
