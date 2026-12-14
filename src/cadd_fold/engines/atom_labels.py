"""Recover labels for existing SMILES inputs in the pinned engine's RDKit runtime."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def native_smiles_atom_names(engine: str, smiles: str) -> list[str]:
    """Reproduce atom labels from the pinned adapters' existing SMILES input."""
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("Cannot reconstruct atom names from the engine SMILES")
    first = 0 if engine == "rf3" else 1
    indices = range(molecule.GetNumAtoms())
    if engine == "boltz":
        # boltz-community 2.15.2 ranks explicit-H atoms before labelling.
        ranks = Chem.CanonicalRankAtoms(Chem.AddHs(molecule))
        indices = sorted(indices, key=ranks.__getitem__)
    names = [""] * molecule.GetNumAtoms()
    counts: Counter[str] = Counter()
    for index in indices:
        symbol = molecule.GetAtomWithIdx(index).GetSymbol().upper()
        names[index] = f"{symbol}{counts[symbol] + first}"
        counts[symbol] += 1
    return names



def main(engine: str, inputs: Path, output: Path) -> None:
    names = {}
    for query, smiles in json.loads(inputs.read_text(encoding="utf-8")).items():
        names[query] = native_smiles_atom_names(engine, smiles)
    output.write_text(json.dumps(names, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
