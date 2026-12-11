"""Synthetic complexes for the fake engine executables.

A straight backbone per protein chain and an RDKit conformer of the ligand
SMILES placed away from the protein. Environment variables with an
engine-specific prefix (for example ``FAKE_OF3``) inject failures:

- ``<PREFIX>_SCRAMBLE_QUERY``: comma-separated queries whose ligand atoms are scattered.
- ``<PREFIX>_MIRROR_QUERY``: queries whose ligand coordinates are mirrored.
- ``<PREFIX>_LIGAND_CENTER``: "x,y,z" of the ligand centroid (default 20,-12,0).
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

THREE = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS",
    "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN",
    "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}


def env_set(name: str) -> set[str]:
    """Comma-separated values of an environment variable."""
    return {value for value in os.environ.get(name, "").split(",") if value}


def template_record(path: Path) -> dict:
    """What a fake engine checks of a normalized template: a single-chain mmCIF numbered
    on the declared sequence, with an entity sequence and a release date."""
    assert path.is_file(), f"missing template {path}"
    assert path.suffix == ".cif", path
    block = gemmi.cif.read(str(path)).sole_block()
    canonical = block.find_value("_entity_poly.pdbx_seq_one_letter_code_can")
    assert canonical, f"{path} lacks _entity_poly.pdbx_seq_one_letter_code_can"
    assert block.find_values("_pdbx_poly_seq_scheme.asym_id"), f"{path} lacks _pdbx_poly_seq_scheme"
    assert block.find_value("_pdbx_audit_revision_history.revision_date"), f"{path} lacks a release date"
    structure = gemmi.read_structure(str(path))
    chains = [chain.name for chain in structure[0]]
    numbers = [residue.seqid.num for residue in structure[0][0]]
    assert numbers == sorted(set(numbers)) and numbers[0] >= 1 and numbers[-1] <= len(canonical), path
    return {"name": path.name, "chains": chains, "sequence": gemmi.cif.as_string(canonical),
            "residues": len(numbers)}


def build_complex(
    query_id: str,
    proteins: list[tuple[str, str]],
    ligand_chain: str,
    smiles: str,
    seed: int,
    sample: int,
    prefix: str,
    ligand_name: str = "LIG",
) -> gemmi.Structure:
    """Synthetic predicted complex.

    Args:
        query_id: Query (structure) name.
        proteins: (chain id, sequence) per protein chain copy.
        ligand_chain: Ligand chain id.
        smiles: Ligand SMILES.
        seed: Model seed (varies the conformer).
        sample: Sample index (varies the conformer).
        prefix: Environment-variable prefix for injected failures.
        ligand_name: Ligand residue name.
    """
    structure = gemmi.Structure()
    structure.name = query_id
    model = gemmi.Model(1)
    offset = 0.0
    for chain_id, sequence in proteins:
        chain = gemmi.Chain(chain_id)
        for position, letter in enumerate(sequence, start=1):
            residue = gemmi.Residue()
            residue.name = THREE[letter]
            residue.seqid = gemmi.SeqId(position, " ")
            residue.entity_type = gemmi.EntityType.Polymer
            for index, (name, element) in enumerate((("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"))):
                atom = gemmi.Atom()
                atom.name, atom.element = name, gemmi.Element(element)
                atom.pos = gemmi.Position(3.8 * position + 0.9 * index, offset, 0.0)
                residue.add_atom(atom)
            chain.add_residue(residue)
        model.add_chain(chain)
        offset += 30.0
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    atom_names = {}
    atom_order = range(molecule.GetNumAtoms())
    if prefix == "FAKE_BOLTZ":
        ranks = list(Chem.CanonicalRankAtoms(molecule))
        atom_order = sorted(atom_order, key=ranks.__getitem__)
    next_number = 0 if prefix == "FAKE_RF3" else 1
    counts: Counter[str] = Counter()
    for index in atom_order:
        symbol = molecule.GetAtomWithIdx(index).GetSymbol().upper()
        atom_names[index] = f"{symbol}{counts[symbol] + next_number}"
        counts[symbol] += 1
    AllChem.EmbedMolecule(molecule, randomSeed=seed * 100 + sample)
    molecule = Chem.RemoveHs(molecule)
    xyz = molecule.GetConformer().GetPositions()
    center = [float(v) for v in os.environ.get(f"{prefix}_LIGAND_CENTER", "20,-12,0").split(",")]
    xyz = xyz - xyz.mean(axis=0) + np.array(center)
    if query_id in env_set(f"{prefix}_SCRAMBLE_QUERY"):
        xyz = xyz + np.random.default_rng(0).normal(scale=4.0, size=xyz.shape)
    if query_id in env_set(f"{prefix}_MIRROR_QUERY"):
        xyz[:, 0] = 40.0 - xyz[:, 0]
    chain = gemmi.Chain(ligand_chain)
    residue = gemmi.Residue()
    residue.name = ligand_name
    residue.seqid = gemmi.SeqId(1, " ")
    residue.entity_type = gemmi.EntityType.NonPolymer
    for index, atom_record in enumerate(molecule.GetAtoms()):
        atom = gemmi.Atom()
        atom.name = atom_names[index]
        atom.element = gemmi.Element(atom_record.GetSymbol())
        atom.pos = gemmi.Position(*map(float, xyz[index]))
        residue.add_atom(atom)
    chain.add_residue(residue)
    model.add_chain(chain)
    structure.add_model(model)
    structure.setup_entities()
    return structure
