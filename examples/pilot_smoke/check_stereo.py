"""Diagnose a stereochemistry QC result for one predicted pose.

Reports the CIP label of each stereocentre in the authoritative record and in
the predicted heavy-atom coordinates under the lowest graph mapping, plus the
SMILES the engine received. Only conclusive for ligands whose stereocentres are
not interchanged by graph symmetry; the QC itself tries every equivalent mapping.

Usage:
    python check_stereo.py <results/predict dir> <pose_id>
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rdkit import Chem
from rdkit.Geometry import Point3D

from cadd_fold.chemistry import _skeleton, load_microstates, predicted_connectivity
from cadd_fold.structures import read_complex


def cip(molecule) -> dict[int, str]:
    Chem.AssignStereochemistryFrom3D(molecule)
    return {index: label for index, label in Chem.FindMolChiralCenters(molecule, useLegacyImplementation=False)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predict_dir", type=Path)
    parser.add_argument("pose_id")
    args = parser.parse_args()
    rows = {row["pose_id"]: row for row in csv.DictReader((args.predict_dir / "pose_manifest.csv").open())}
    row = rows[args.pose_id]
    microstate = next(
        m for m in load_microstates(args.predict_dir / row["authoritative_ligand_file"])
        if m.record_index == int(row["authoritative_record_index"])
    )
    reference = Chem.RemoveHs(microstate.molecule())
    print("engine SMILES:", microstate.smiles)
    print("authoritative CIP:", cip(Chem.Mol(reference)))
    query = json.loads((args.predict_dir / "engine/openfold3/inputs/query.json").read_text())
    print("query SMILES:", [c.get("smiles") for q in query["queries"].values() for c in q["chains"] if c.get("smiles")])
    complex_file = args.predict_dir / row["complex_file"]
    predicted = read_complex(complex_file, protein_chains=["A"], ligand_chain="L")
    keep = [i for i, e in enumerate(predicted.ligand_elements) if e != 1]
    elements = [predicted.ligand_elements[i] for i in keep]
    xyz = predicted.ligand_coordinates[keep]
    bonds = predicted_connectivity(elements, xyz)
    target = _skeleton(elements, bonds)
    query_graph = _skeleton([a.GetAtomicNum() for a in reference.GetAtoms()],
                            [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in reference.GetBonds()])
    match = min(tuple(m) for m in target.GetSubstructMatches(query_graph, uniquify=False))
    pose = Chem.Mol(reference)
    pose.RemoveAllConformers()
    conformer = Chem.Conformer(pose.GetNumAtoms())
    for ref_index, pred_index in enumerate(match):
        conformer.SetAtomPosition(ref_index, Point3D(*map(float, xyz[pred_index])))
    conformer.Set3D(True)
    pose.AddConformer(conformer)
    print("predicted CIP:", cip(Chem.Mol(pose)))


if __name__ == "__main__":
    main()
