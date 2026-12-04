"""Minimal stand-in for ``run_openfold predict`` used by the test engine pack.

Writes outputs in the OpenFold3 0.5.1 layout. Coordinates are synthetic: a
straight backbone for each protein chain and an RDKit conformer of the ligand
SMILES placed away from the protein. Environment variables inject failures:

- FAKE_OF3_SKIP_QUERY: comma-separated queries without output.
- FAKE_OF3_SCRAMBLE_QUERY: queries whose ligand atoms are scattered.
- FAKE_OF3_MIRROR_QUERY: queries whose ligand coordinates are mirrored.
- FAKE_OF3_EXIT_CODE: process exit code after writing outputs.
- FAKE_OF3_SAMPLES_WRITTEN: write only this many samples per seed.
- FAKE_OF3_LIGAND_CENTER: "x,y,z" of the ligand centroid (default 20,-12,0).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import gemmi
import numpy as np
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

THREE = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS",
    "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN",
    "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}


def _set(name: str) -> set[str]:
    return {value for value in os.environ.get(name, "").split(",") if value}


def _structure(query: dict, query_id: str, seed: int, sample: int) -> gemmi.Structure:
    structure = gemmi.Structure()
    structure.name = query_id
    model = gemmi.Model(1)
    offset = 0.0
    for entry in query["chains"]:
        if entry["molecule_type"] != "protein":
            continue
        chain_ids = entry["chain_ids"] if isinstance(entry["chain_ids"], list) else [entry["chain_ids"]]
        for chain_id in chain_ids:
            chain = gemmi.Chain(chain_id)
            for position, letter in enumerate(entry["sequence"], start=1):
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
    ligand_entry = next(entry for entry in query["chains"] if entry["molecule_type"] == "ligand")
    molecule = Chem.AddHs(Chem.MolFromSmiles(ligand_entry["smiles"]))
    AllChem.EmbedMolecule(molecule, randomSeed=seed * 100 + sample)
    molecule = Chem.RemoveHs(molecule)
    xyz = molecule.GetConformer().GetPositions()
    center = [float(v) for v in os.environ.get("FAKE_OF3_LIGAND_CENTER", "20,-12,0").split(",")]
    xyz = xyz - xyz.mean(axis=0) + np.array(center)
    if query_id in _set("FAKE_OF3_SCRAMBLE_QUERY"):
        xyz = xyz + np.random.default_rng(0).normal(scale=4.0, size=xyz.shape)
    if query_id in _set("FAKE_OF3_MIRROR_QUERY"):
        xyz[:, 0] = 40.0 - xyz[:, 0]
    chain = gemmi.Chain(ligand_entry["chain_ids"])
    residue = gemmi.Residue()
    residue.name = ligand_entry.get("ligand_name", "LIG")
    residue.seqid = gemmi.SeqId(1, " ")
    residue.entity_type = gemmi.EntityType.NonPolymer
    for index, atom_record in enumerate(molecule.GetAtoms()):
        atom = gemmi.Atom()
        atom.name = f"{atom_record.GetSymbol()}{index + 1}"
        atom.element = gemmi.Element(atom_record.GetSymbol())
        atom.pos = gemmi.Position(*map(float, xyz[index]))
        residue.add_atom(atom)
    chain.add_residue(residue)
    model.add_chain(chain)
    structure.add_model(model)
    structure.setup_entities()
    return structure


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command")
    parser.add_argument("--query_json", type=Path, required=True)
    parser.add_argument("--inference_ckpt_path", type=Path, required=True)
    parser.add_argument("--num_diffusion_samples", type=int, required=True)
    parser.add_argument("--runner_yaml", type=Path, required=True)
    parser.add_argument("--use_msa_server")
    parser.add_argument("--use_templates")
    parser.add_argument("--cluster_environment")
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    assert args.command == "predict"
    assert args.use_msa_server == "false" and args.use_templates == "false"
    assert args.inference_ckpt_path.is_file()
    runner = yaml.safe_load(args.runner_yaml.read_text())
    queries = json.loads(args.query_json.read_text())["queries"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "environment.json").write_text(json.dumps(dict(os.environ)))
    (args.output_dir / "invocation.json").write_text(
        json.dumps({"checkpoint": str(args.inference_ckpt_path), "query_json": str(args.query_json)})
    )
    samples_written = int(os.environ.get("FAKE_OF3_SAMPLES_WRITTEN", args.num_diffusion_samples))
    for query_id, query in queries.items():
        if query_id in _set("FAKE_OF3_SKIP_QUERY"):
            continue
        for seed in runner["experiment_settings"]["seeds"]:
            directory = args.output_dir / query_id / f"seed_{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            for sample in range(1, min(samples_written, args.num_diffusion_samples) + 1):
                prefix = directory / f"{query_id}_seed_{seed}_sample_{sample}"
                document = _structure(query, query_id, seed, sample).make_mmcif_document()
                document.write_file(f"{prefix}_model.cif")
                Path(f"{prefix}_confidences_aggregated.json").write_text(
                    json.dumps({"avg_plddt": 80.0 + sample, "sample_ranking_score": 0.5 + 0.01 * sample})
                )
    print(f"predicted {len(queries)} queries", flush=True)
    return int(os.environ.get("FAKE_OF3_EXIT_CODE", "0"))


if __name__ == "__main__":
    sys.exit(main())
