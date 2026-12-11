"""Prepare the public T4 lysozyme L99A smoke-test inputs for fold/predict.

The smoke test checks mechanics only (engine environment, weights, one model load,
chemistry mapping, QC and publication). It runs in explicit single-sequence mode
because no local MSA databases are installed yet, so prediction accuracy is not
assessed.

Usage:
    python prepare_inputs.py <output-dir> --env-pack <pack> --checkpoint <pt>
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

# T4 lysozyme (UniProt P00720) with the L99A cavity mutation.
WILD_TYPE = (
    "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILRNAKLKPVYDSLDAVRRCALINMVFQMGETGVAGFTNSLRMLQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTGTWDAYKNL"
)
LIGANDS = {"toluene": "Cc1ccccc1", "n_butylbenzene": "CCCCc1ccccc1", "s_2_phenylbutane": "CC[C@H](C)c1ccccc1"}
POCKET = [84, 87, 88, 99, 102, 111, 118, 121, 153]

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--env-pack", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--diffusion-samples", type=int, default=2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if WILD_TYPE[98] != "L":
        raise SystemExit("Unexpected residue at position 99")
    sequence = WILD_TYPE[:98] + "A" + WILD_TYPE[99:]
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(out / "ligands.sdf"))
    for index, (name, smiles) in enumerate(LIGANDS.items()):
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(molecule, randomSeed=11 + index)
        AllChem.MMFFOptimizeMolecule(molecule)
        molecule.SetProp("_Name", name)
        writer.write(molecule)
    writer.close()
    config = {
        "protein_chains": [{"chain_ids": ["A"], "sequence": sequence}],
        "ligands_path": str(out / "ligands.sdf"),
        "pocket_residues": [f"A:{position}" for position in POCKET],
        "msa": {"on_missing": "single_sequence"},
        "engines": [
            {
                "engine": "openfold3",
                "env_pack_path": str(args.env_pack),
                "checkpoint_path": str(args.checkpoint),
                "seeds": [42],
                "diffusion_samples": args.diffusion_samples,
            }
        ],
        "run_directory": str(out / "run"),
        "job_name": "t4l-l99a-smoke",
    }
    (out / "predict.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    logger.info("Wrote %s", out / "predict.yaml")


if __name__ == "__main__":
    main()
