"""Read predicted complexes and split them into receptor and ligand coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


class StructureParseError(ValueError):
    """A predicted complex cannot be read or lacks a declared chain."""


@dataclass(frozen=True)
class PredictedComplex:
    """Coordinates and identities extracted from one predicted complex.

    Attributes:
        protein_sequences: One-letter sequence per protein chain id.
        ligand_elements: Atomic numbers of the ligand chain atoms.
        ligand_coordinates: Ligand coordinates in Å, shape (N, 3).
    """

    protein_sequences: dict[str, str]
    ligand_elements: list[int]
    ligand_coordinates: np.ndarray


def read_complex(path: Path, *, protein_chains: list[str], ligand_chain: str) -> PredictedComplex:
    """Extract protein sequences and ligand atoms from a predicted mmCIF/PDB file.

    Args:
        path: Predicted complex.
        protein_chains: Expected protein chain ids.
        ligand_chain: Ligand chain id.

    Returns:
        PredictedComplex: Extracted coordinates and identities.

    Raises:
        StructureParseError: If the file is unreadable or a chain is missing.
    """
    import gemmi

    try:
        structure = gemmi.read_structure(str(path))
    except (RuntimeError, ValueError) as error:
        raise StructureParseError(f"Cannot read predicted complex {path}: {error}") from error
    if len(structure) == 0:
        raise StructureParseError(f"Predicted complex {path} contains no model")
    model = structure[0]
    names = {chain.name for chain in model}
    missing = [name for name in [*protein_chains, ligand_chain] if name not in names]
    if missing:
        raise StructureParseError(f"Predicted complex {path} lacks chains {missing}")
    sequences: dict[str, str] = {}
    for name in protein_chains:
        residues = [residue.name for residue in model[name]]
        sequences[name] = gemmi.one_letter_code(residues).upper()
    elements: list[int] = []
    coordinates: list[tuple[float, float, float]] = []
    for residue in model[ligand_chain]:
        for atom in residue:
            elements.append(atom.element.atomic_number)
            coordinates.append((atom.pos.x, atom.pos.y, atom.pos.z))
    if not elements:
        raise StructureParseError(f"Ligand chain {ligand_chain} in {path} has no atoms")
    return PredictedComplex(sequences, elements, np.asarray(coordinates, dtype=float))


def write_receptor_pdb(source: Path, destination: Path, *, ligand_chain: str) -> None:
    """Write the protein-only receptor of a predicted complex as PDB.

    Args:
        source: Predicted complex.
        destination: Receptor PDB path.
        ligand_chain: Chain removed from the receptor.
    """
    import gemmi

    structure = gemmi.read_structure(str(source))
    for model in structure:
        if model.find_chain(ligand_chain) is not None:
            model.remove_chain(ligand_chain)
    structure.remove_empty_chains()
    structure.setup_entities()
    destination.parent.mkdir(parents=True, exist_ok=True)
    structure.write_pdb(str(destination))
