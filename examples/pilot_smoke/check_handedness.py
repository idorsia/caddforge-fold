"""Check that a predicted protein has L-amino-acid handedness.

Compares the sign of the CA chiral volume (N, C, CB) in the predicted complex
with an RDKit conformer of L-alanine, so a globally mirrored prediction is
distinguished from a ligand-only stereochemistry error.

Usage:
    python check_handedness.py <complex.cif>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


def volume(center, a, b, c) -> float:
    return float(np.dot(np.subtract(a, center), np.cross(np.subtract(b, center), np.subtract(c, center))))


def l_alanine_sign() -> float:
    molecule = Chem.AddHs(Chem.MolFromSmiles("N[C@@H](C)C(=O)O"))
    AllChem.EmbedMolecule(molecule, randomSeed=1)
    xyz = molecule.GetConformer().GetPositions()
    # atom indices: N0, CA1, CB2, C3
    return np.sign(volume(xyz[1], xyz[0], xyz[3], xyz[2]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("complex_file", type=Path)
    args = parser.parse_args()
    reference = l_alanine_sign()
    structure = gemmi.read_structure(str(args.complex_file))
    signs = []
    for residue in structure[0]["A"]:
        atoms = {atom.name: atom.pos for atom in residue}
        if {"N", "CA", "C", "CB"} <= atoms.keys():
            pos = {k: (v.x, v.y, v.z) for k, v in atoms.items()}
            signs.append(np.sign(volume(pos["CA"], pos["N"], pos["C"], pos["CB"])))
    signs = np.array(signs)
    print(f"L-alanine reference sign: {reference:+.0f}")
    print(f"residues matching L handedness: {int((signs == reference).sum())} / {len(signs)}")


if __name__ == "__main__":
    main()
