"""Mapping predicted coordinates onto authoritative ligand chemistry."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import write_ligands
from rdkit import Chem
from rdkit.Chem import AllChem

from cadd_fold.chemistry import LigandInputError, load_microstates, map_prediction


def _heavy_coordinates(smiles: str, seed: int = 1):
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(molecule, randomSeed=seed)
    molecule = Chem.RemoveHs(molecule)
    return [atom.GetAtomicNum() for atom in molecule.GetAtoms()], molecule.GetConformer().GetPositions()


def test_microstate_ids_and_charges(tmp_path):
    path = write_ligands(tmp_path / "lib.sdf", {"a": "CC(=O)[O-]", "a ": "CC(=O)O", "b": "c1ccccc1"})
    microstates = load_microstates(path)
    assert [m.microstate_id for m in microstates] == ["a_m1", "a_m2", "b"]
    assert [m.formal_charge for m in microstates] == [-1, 0, 0]
    assert [m.record_index for m in microstates] == [1, 2, 3]


def test_unreadable_library_fails(tmp_path):
    path = tmp_path / "bad.sdf"
    path.write_text("not a molfile\n$$$$\n")
    with pytest.raises(LigandInputError):
        load_microstates(path)


def test_mapping_restores_chemistry_in_shuffled_order(tmp_path):
    path = write_ligands(tmp_path / "lib.sdf", {"amide": "CC(=O)NCC[NH3+]"})
    microstate = load_microstates(path)[0]
    elements, xyz = _heavy_coordinates("CC(=O)NCC[NH3+]")
    order = np.random.default_rng(3).permutation(len(elements))
    outcome = map_prediction(microstate, [elements[i] for i in order], xyz[order])
    assert not outcome.fatal
    pose = outcome.molecule
    assert Chem.GetFormalCharge(pose) == 1
    assert Chem.MolToSmiles(Chem.RemoveHs(pose)) == Chem.MolToSmiles(Chem.MolFromSmiles("CC(=O)NCC[NH3+]"))
    assert outcome.notes["tautomer_and_protonation"].startswith("restored_from_authoritative_template")
    heavy = Chem.RemoveHs(pose).GetConformer().GetPositions()
    shuffled = xyz[order]
    for reference_index, predicted_index in outcome.atom_map.items():
        assert np.allclose(heavy[reference_index], shuffled[predicted_index])


def test_symmetric_mapping_is_deterministic(tmp_path):
    path = write_ligands(tmp_path / "lib.sdf", {"tfa": "FC(F)(F)c1ccccc1"})
    microstate = load_microstates(path)[0]
    elements, xyz = _heavy_coordinates("FC(F)(F)c1ccccc1")
    first = map_prediction(microstate, elements, xyz)
    second = map_prediction(microstate, elements, xyz)
    assert first.atom_map == second.atom_map
    assert first.notes["equivalent_mappings_found"] > 1


def test_inverted_stereocentre_is_fatal(tmp_path):
    path = write_ligands(tmp_path / "lib.sdf", {"s": "C[C@H](N)C(=O)O"})
    microstate = load_microstates(path)[0]
    elements, xyz = _heavy_coordinates("C[C@@H](N)C(=O)O")
    outcome = map_prediction(microstate, elements, xyz)
    assert outcome.molecule is None
    assert outcome.fatal[0].startswith("stereochemistry_contradiction")
    same_elements, same_xyz = _heavy_coordinates("C[C@H](N)C(=O)O")
    assert not map_prediction(microstate, same_elements, same_xyz).fatal


def test_wrong_graph_and_inventory_are_fatal(tmp_path):
    path = write_ligands(tmp_path / "lib.sdf", {"p": "Oc1ccccc1"})
    microstate = load_microstates(path)[0]
    elements, xyz = _heavy_coordinates("Oc1ccccc1")
    assert map_prediction(microstate, elements[:-1], xyz[:-1]).fatal == ["heavy_atom_inventory_mismatch"]
    scattered = xyz + np.random.default_rng(0).normal(scale=4.0, size=xyz.shape)
    assert map_prediction(microstate, elements, scattered).fatal == ["connectivity_mismatch"]
    hydrogens = [*elements, 1]
    with_h = np.vstack([xyz, [[50.0, 50.0, 50.0]]])
    assert not map_prediction(microstate, hydrogens, with_h).fatal


def test_meso_ligand_is_accepted_in_every_atom_order(tmp_path):
    smiles = "C[C@@H]1CNC[C@H](C)O1"  # cis-2,6-dimethylmorpholine (meso)
    path = write_ligands(tmp_path / "lib.sdf", {"meso": smiles})
    microstate = load_microstates(path)[0]
    elements, xyz = _heavy_coordinates(smiles)
    rng = np.random.default_rng(5)
    for _ in range(20):
        order = rng.permutation(len(elements))
        outcome = map_prediction(microstate, [elements[i] for i in order], xyz[order])
        assert not outcome.fatal, outcome.fatal
    trans_elements, trans_xyz = _heavy_coordinates("C[C@@H]1CNC[C@@H](C)O1")
    assert map_prediction(microstate, trans_elements, trans_xyz).fatal[0].startswith(
        "stereochemistry_contradiction"
    )


def test_colliding_ligand_identifiers_are_rejected(tmp_path):
    path = write_ligands(tmp_path / "lib.sdf", {"cpd/1": "CCO", "cpd 1": "CCN"})
    with pytest.raises(LigandInputError, match="normalize"):
        load_microstates(path)
