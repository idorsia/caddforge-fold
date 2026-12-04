"""Authoritative ligand chemistry and mapping of predicted coordinates onto it.

The prepared input SDF is the single source of ligand chemistry: bond orders,
formal charges, protonation and stereochemistry. Engines receive a SMILES derived
from it and return coordinates only. Predicted heavy atoms are matched to the
authoritative heavy-atom graph by element and connectivity; bond orders, charges
and hydrogens are restored from the template. Coordinates alone cannot establish
charge or tautomer identity, so those properties are recorded as restored from the
template rather than validated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

MAX_SYMMETRY_MATCHES = 10000
_SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]+")


class LigandInputError(ValueError):
    """The authoritative ligand library cannot be used."""


@dataclass(frozen=True)
class Microstate:
    """One prepared ligand record from the authoritative library.

    Attributes:
        microstate_id: Stable, filesystem-safe identifier.
        ligand_id: Parent ligand identifier (several microstates may share one).
        record_index: One-based record index in the authoritative SDF.
        molblock: Authoritative record (explicit hydrogens) as a V3000-safe mol block.
        smiles: Isomeric SMILES passed to engines.
        formal_charge: Net formal charge of the authoritative record.
        heavy_atom_count: Number of heavy atoms.
    """

    microstate_id: str
    ligand_id: str
    record_index: int
    molblock: str
    smiles: str
    formal_charge: int
    heavy_atom_count: int

    def molecule(self) -> Any:
        """Return a fresh RDKit molecule of the authoritative record."""
        from rdkit import Chem

        molecule = Chem.MolFromMolBlock(self.molblock, removeHs=False)
        if molecule is None:  # pragma: no cover - validated on load
            raise LigandInputError(f"Cannot re-read microstate {self.microstate_id}")
        return molecule


@dataclass
class MappingOutcome:
    """Result of mapping predicted coordinates onto authoritative chemistry.

    Attributes:
        molecule: Pose with authoritative chemistry and mapped coordinates
            (``None`` when mapping failed).
        atom_map: Authoritative heavy-atom index -> predicted atom index.
        fatal: Fatal chemical identity problems.
        notes: Provenance about restored and unavailable checks.
    """

    molecule: Any | None
    atom_map: dict[int, int] = field(default_factory=dict)
    fatal: list[str] = field(default_factory=list)
    notes: dict[str, Any] = field(default_factory=dict)


def safe_identifier(value: str) -> str:
    """Return a filesystem- and CSV-safe identifier."""
    cleaned = _SAFE_ID.sub("_", value.strip()).strip("._-")
    return cleaned or "ligand"


def load_microstates(path: Path, *, id_property: str | None = None) -> list[Microstate]:
    """Load and validate every record of the authoritative ligand SDF.

    Args:
        path: Prepared ligand SDF (one record per microstate).
        id_property: SD property holding the ligand identifier; the record title
            is used when unset.

    Returns:
        list[Microstate]: Validated microstates in file order.

    Raises:
        LigandInputError: If any record is unreadable, disconnected, a radical, or
            the identifiers cannot be resolved.
    """
    from rdkit import Chem

    path = Path(path)
    if not path.is_file():
        raise LigandInputError(f"Ligand library not found: {path}")
    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
    microstates: list[Microstate] = []
    per_ligand: dict[str, int] = {}
    raw_ids: dict[str, str] = {}
    for index, molecule in enumerate(supplier, start=1):
        if molecule is None:
            raise LigandInputError(f"Ligand record {index} in {path} cannot be read by RDKit")
        if len(Chem.GetMolFrags(molecule)) != 1:
            raise LigandInputError(f"Ligand record {index} is not one connected molecule")
        if any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
            raise LigandInputError(f"Ligand record {index} contains radicals")
        if id_property:
            if not molecule.HasProp(id_property):
                raise LigandInputError(f"Ligand record {index} lacks property {id_property!r}")
            raw_id = molecule.GetProp(id_property)
        else:
            raw_id = molecule.GetProp("_Name") if molecule.HasProp("_Name") else ""
        ligand_id = safe_identifier(raw_id or f"ligand_{index}")
        original = (raw_id or f"ligand_{index}").strip()
        if raw_ids.setdefault(ligand_id, original) != original:
            raise LigandInputError(
                f"Ligand identifiers {raw_ids[ligand_id]!r} and {original!r} both normalize to "
                f"{ligand_id!r}; make them distinct"
            )
        per_ligand[ligand_id] = per_ligand.get(ligand_id, 0) + 1
        explicit = Chem.AddHs(molecule, addCoords=molecule.GetNumConformers() > 0)
        if explicit.GetNumConformers() and explicit.GetConformer().Is3D():
            Chem.AssignStereochemistryFrom3D(explicit)
        heavy = Chem.RemoveHs(explicit)
        microstates.append(
            Microstate(
                microstate_id="",
                ligand_id=ligand_id,
                record_index=index,
                molblock=Chem.MolToMolBlock(explicit, forceV3000=explicit.GetNumAtoms() > 999),
                smiles=Chem.MolToSmiles(heavy, isomericSmiles=True),
                formal_charge=Chem.GetFormalCharge(explicit),
                heavy_atom_count=heavy.GetNumAtoms(),
            )
        )
    if not microstates:
        raise LigandInputError(f"Ligand library {path} contains no records")
    seen: dict[str, int] = {}
    resolved: list[Microstate] = []
    for item in microstates:
        if per_ligand[item.ligand_id] == 1:
            microstate_id = item.ligand_id
        else:
            seen[item.ligand_id] = seen.get(item.ligand_id, 0) + 1
            microstate_id = f"{item.ligand_id}_m{seen[item.ligand_id]}"
        resolved.append(
            Microstate(
                microstate_id=microstate_id,
                ligand_id=item.ligand_id,
                record_index=item.record_index,
                molblock=item.molblock,
                smiles=item.smiles,
                formal_charge=item.formal_charge,
                heavy_atom_count=item.heavy_atom_count,
            )
        )
    ids = [item.microstate_id for item in resolved]
    if len(set(ids)) != len(ids):
        raise LigandInputError("Ligand identifiers do not resolve to unique microstates")
    return resolved


def _skeleton(elements: list[int], bonds: list[tuple[int, int]]) -> Any:
    """Element/connectivity graph without bond orders, charges or hydrogens."""
    from rdkit import Chem

    graph = Chem.RWMol()
    for number in elements:
        atom = Chem.Atom(int(number))
        atom.SetNoImplicit(True)
        graph.AddAtom(atom)
    for begin, end in bonds:
        graph.AddBond(int(begin), int(end), Chem.BondType.SINGLE)
    molecule = graph.GetMol()
    molecule.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(molecule)
    return molecule


def predicted_connectivity(elements: list[int], coordinates: np.ndarray) -> list[tuple[int, int]]:
    """Infer bonds from predicted coordinates with RDKit covalent-radius rules."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds
    from rdkit.Geometry import Point3D

    graph = Chem.RWMol()
    for number in elements:
        graph.AddAtom(Chem.Atom(int(number)))
    conformer = Chem.Conformer(len(elements))
    for index, (x, y, z) in enumerate(np.asarray(coordinates, dtype=float)):
        conformer.SetAtomPosition(index, Point3D(x, y, z))
    graph.AddConformer(conformer, assignId=True)
    molecule = graph.GetMol()
    rdDetermineBonds.DetermineConnectivity(molecule, useHueckel=False)
    return sorted(
        (min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        for b in molecule.GetBonds()
    )


def map_prediction(
    microstate: Microstate, elements: list[int], coordinates: np.ndarray
) -> MappingOutcome:
    """Map predicted heavy-atom coordinates onto the authoritative microstate.

    Args:
        microstate: Authoritative chemistry.
        elements: Atomic numbers of the predicted ligand atoms (hydrogens ignored).
        coordinates: Predicted coordinates in Å, shape (N, 3).

    Returns:
        MappingOutcome: Pose with restored chemistry, or fatal identity problems.
    """
    from cadd_md.ligand_chemistry import validate_ligand_stereochemistry
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    coordinates = np.asarray(coordinates, dtype=float)
    keep = [index for index, number in enumerate(elements) if int(number) != 1]
    predicted_elements = [int(elements[index]) for index in keep]
    predicted_xyz = coordinates[keep]
    notes: dict[str, Any] = {
        "bond_orders": "restored_from_authoritative_template",
        "formal_charges": "restored_from_authoritative_template",
        "tautomer_and_protonation": "restored_from_authoritative_template; not independently validated",
        "hydrogens": "added_from_template_geometry",
        "stereochemistry": "validated_from_predicted_coordinates",
    }
    if not np.isfinite(predicted_xyz).all():
        return MappingOutcome(None, fatal=["non_finite_coordinates"], notes=notes)
    reference = Chem.RemoveHs(microstate.molecule())
    reference_elements = [atom.GetAtomicNum() for atom in reference.GetAtoms()]
    if sorted(reference_elements) != sorted(predicted_elements):
        return MappingOutcome(None, fatal=["heavy_atom_inventory_mismatch"], notes=notes)
    reference_bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in reference.GetBonds()]
    predicted_bonds = predicted_connectivity(predicted_elements, predicted_xyz)
    if len(predicted_bonds) != len(reference_bonds):
        return MappingOutcome(None, fatal=["connectivity_mismatch"], notes=notes)
    query = _skeleton(reference_elements, reference_bonds)
    target = _skeleton(predicted_elements, predicted_bonds)
    matches = target.GetSubstructMatches(
        query, uniquify=False, useChirality=False, maxMatches=MAX_SYMMETRY_MATCHES
    )
    if not matches:
        return MappingOutcome(None, fatal=["connectivity_mismatch"], notes=notes)
    notes["equivalent_mappings_found"] = len(matches)
    notes["equivalent_mappings_truncated"] = len(matches) >= MAX_SYMMETRY_MATCHES
    # Graph-equivalent mappings can differ in stereo parity (for example meso or
    # several equivalent stereocentres). Accept the first mapping, in a
    # deterministic order, whose coordinates agree with the authoritative stereo.
    stereo_error: str | None = None
    for chosen in sorted(tuple(match) for match in matches):
        pose_heavy = Chem.Mol(reference)
        pose_heavy.RemoveAllConformers()
        conformer = Chem.Conformer(pose_heavy.GetNumAtoms())
        for reference_index, predicted_index in enumerate(chosen):
            x, y, z = predicted_xyz[predicted_index]
            conformer.SetAtomPosition(reference_index, Point3D(float(x), float(y), float(z)))
        conformer.Set3D(True)
        pose_heavy.AddConformer(conformer, assignId=True)
        atom_map = {
            reference_index: keep[predicted_index]
            for reference_index, predicted_index in enumerate(chosen)
        }
        try:
            validate_ligand_stereochemistry(pose_heavy)
        except ValueError as error:
            stereo_error = stereo_error or str(error)
            continue
        return MappingOutcome(Chem.AddHs(pose_heavy, addCoords=True), atom_map=atom_map, notes=notes)
    return MappingOutcome(
        None,
        fatal=[f"stereochemistry_contradiction: {stereo_error}"],
        notes=notes,
    )
