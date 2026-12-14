"""User-supplied structural templates for protein chains.

A template is an experimental or modelled protein structure (PDB or mmCIF, for
example a crystal structure of the target, an apo structure or a homology model)
whose coordinates the engines may use as a structural prior for one declared
protein chain. Templates are never downloaded; the user supplies the file.

Every template chain is aligned to the declared chain sequence once, and a
*normalized* single-chain mmCIF is written for the engines:

* the chain is renamed to the declared chain id and residues are numbered by
  their aligned position in the declared sequence (``label_seq_id`` and author
  numbering);
* the entity sequence (``_entity_poly``, ``_entity_poly_seq`` and
  ``_pdbx_poly_seq_scheme``) spans the declared chain: kept template residues at
  their aligned positions and the declared residue elsewhere, so unresolved
  residues are explicit gaps rather than shifted numbering;
* only standard protein residues of the first model and the first alternate
  conformation are kept; hydrogens, waters, ligands and other chains are dropped;
* residues that do not align are dropped. For engines that use template
  coordinates as ground truth for the query residues (RF3), residues whose
  identity differs from the declared sequence are dropped as well.

The alignment is a semi-global affine-gap alignment of the observed residues
against the declared sequence (identity scoring, free end gaps on the declared
sequence). Identity and coverage are recorded with every prediction.
Alignment never infers missing residues; numbering gaps in the template are
treated as gaps.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

#: Alignment scores (identity scoring, affine gaps). A gap of length L costs
#: GAP_OPEN + (L - 1) * GAP_EXTEND. Calibrated on random sequences (identity of
#: unrelated chains at most ~0.15, median ~0.11) and on randomized T4 lysozyme
#: homologues with an unresolved loop and an insertion (38% identity still aligned
#: 97% correctly), so the default ``min_identity`` of 0.3 separates them.
MATCH, MISMATCH, GAP_OPEN, GAP_EXTEND = 2, -1, 12, 2
#: Placeholder release date written when the source records none (engines read one).
DEFAULT_RELEASE_DATE = "1970-01-01"
SUPPORTED_SUFFIXES = (".pdb", ".ent", ".cif", ".mmcif", ".pdb.gz", ".ent.gz", ".cif.gz", ".mmcif.gz")
#: Normalized variants: ``aligned`` keeps every aligned residue with the template's own
#: residue names; ``identical`` keeps only residues identical to the declared sequence.
TEMPLATE_VARIANTS = ("aligned", "identical")


class TemplateError(ValueError):
    """A template cannot be used for the declared chain."""


class TemplateSpec(BaseModel):
    """One template structure for a declared protein chain."""

    model_config = ConfigDict(extra="forbid")

    path: Path = Field(
        description="Template structure (PDB or mmCIF, optionally gzipped), for example a crystal structure.",
        examples=["templates/receptor_apo.cif"],
    )
    chain_id: str | None = Field(
        default=None,
        description=(
            "Template chain to use (author chain id). Required when the file has several protein chains."
        ),
    )
    min_identity: float = Field(
        default=0.3,
        ge=0,
        le=1,
        description="Minimum sequence identity of the aligned template residues to the declared chain.",
    )
    min_coverage: float = Field(
        default=0.2,
        ge=0,
        le=1,
        description="Minimum fraction of the declared chain covered by aligned template residues.",
    )
    force: bool = Field(
        default=False,
        description=(
            "Boltz-2 only: enforce the template with a steering potential during sampling "
            "(requires force_threshold_angstrom). Other engines condition on templates without forcing."
        ),
    )
    force_threshold_angstrom: float | None = Field(
        default=None,
        gt=0,
        description="Boltz-2 only: distance (Å) the forced template residues may deviate before being steered back.",
    )

    @field_validator("path")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        value = Path(value).expanduser().resolve()
        if not str(value).lower().endswith(SUPPORTED_SUFFIXES):
            raise ValueError(f"Template {value} must be a PDB or mmCIF file ({', '.join(SUPPORTED_SUFFIXES)})")
        return value

    @model_validator(mode="after")
    def _force(self) -> TemplateSpec:
        if self.force and self.force_threshold_angstrom is None:
            raise ValueError("force: true requires force_threshold_angstrom")
        if not self.force and self.force_threshold_angstrom is not None:
            raise ValueError("force_threshold_angstrom applies only with force: true")
        return self


@dataclass(frozen=True)
class TemplateAlignment:
    """Alignment of one template chain to a declared chain sequence.

    Attributes:
        template_chain: Author chain id in the template file.
        positions: For each kept template residue (in chain order), its one-based
            position in the declared sequence.
        template_letters: One-letter codes of those residues (parent letter for
            modified residues).
        observed: Number of standard protein residues observed in the template chain.
        identical: Aligned residues identical to the declared sequence.
        identity: ``identical / aligned``.
        coverage: ``aligned / len(declared sequence)``.
    """

    template_chain: str
    positions: tuple[int, ...]
    template_letters: str
    observed: int
    identical: int
    identity: float
    coverage: float

    def record(self) -> dict[str, Any]:
        """JSON-serializable summary for provenance."""
        return {
            "template_chain": self.template_chain,
            "observed_residues": self.observed,
            "aligned_residues": len(self.positions),
            "identical_residues": self.identical,
            "identity": round(self.identity, 4),
            "coverage": round(self.coverage, 4),
        }


@dataclass(frozen=True)
class PreparedTemplate:
    """Normalized template files of one (template, declared chain) pair.

    Attributes:
        source: Retained copy of the user's template file.
        source_sha256: Reviewed digest of the template file.
        query_chain_id: Declared chain id the normalized chain carries (first copy).
        alignment: Alignment to the declared sequence.
        files: Variant (``aligned``/``identical``) to normalized mmCIF.
        file_sha256: Variant to digest of the normalized mmCIF.
        force: Boltz-2 template steering requested.
        force_threshold_angstrom: Boltz-2 steering threshold.
    """

    source: Path
    source_sha256: str
    query_chain_id: str
    alignment: TemplateAlignment
    files: dict[str, Path] = field(default_factory=dict)
    file_sha256: dict[str, str] = field(default_factory=dict)
    force: bool = False
    force_threshold_angstrom: float | None = None

    def record(self) -> dict[str, Any]:
        """Provenance of the template and its normalized variants."""
        return {
            "source": str(self.source),
            "source_sha256": self.source_sha256,
            "query_chain_id": self.query_chain_id,
            **self.alignment.record(),
            "force": self.force,
            "force_threshold_angstrom": self.force_threshold_angstrom,
            "files": {variant: {"file": path.name, "sha256": self.file_sha256[variant]}
                      for variant, path in self.files.items()},
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _letter(name: str) -> str | None:
    """One-letter code of a protein residue (parent letter for modified residues)."""
    import gemmi

    info = gemmi.find_tabulated_residue(name)
    if info is None or not info.is_amino_acid():
        return None
    code = info.one_letter_code.upper()
    if not code.isalpha():
        return "X"
    return code


def _read_chain(path: Path, chain_id: str | None) -> tuple[Any, Any, str]:
    """Structure, selected protein chain and its author chain id."""
    import gemmi

    try:
        structure = gemmi.read_structure(str(path))
    except (RuntimeError, ValueError) as error:
        raise TemplateError(f"Cannot read template {path}: {error}") from error
    if len(structure) == 0:
        raise TemplateError(f"Template {path} contains no model")
    structure.setup_entities()
    model = structure[0]
    names = list(dict.fromkeys(chain.name for chain in model if _protein_residues(chain)))
    if chain_id is None:
        if len(names) != 1:
            raise TemplateError(
                f"Template {path} has protein chains {names}; set chain_id to choose one"
            )
        chain_id = names[0]
    if chain_id not in names:
        raise TemplateError(f"Template {path} has no protein chain {chain_id!r} (protein chains: {names})")
    return structure, model[chain_id], chain_id


def _protein_residues(chain: Any) -> list[Any]:
    """Standard or modified amino-acid residues with a CA atom, first conformer only."""
    residues = []
    for residue in chain:
        if _letter(residue.name) is None:
            continue
        if not any(atom.name == "CA" for atom in residue):
            continue
        residues.append(residue)
    return residues


def align_to_sequence(template_letters: str, sequence: str) -> list[int | None]:
    """Semi-global affine-gap alignment of template residues onto the declared sequence.

    Every template residue is aligned or inserted; declared residues before and after
    the template are free (truncated constructs), internal deletions (unresolved
    loops) and insertions pay an affine penalty. Identity scoring with expensive gap
    openings keeps homologous templates on their diagonal while unrelated chains
    cannot collect matches by fragmenting the alignment.

    Args:
        template_letters: Observed template residues in chain order.
        sequence: Declared chain sequence.

    Returns:
        list: For each template residue, the zero-based declared position it aligns
        to, or ``None`` for a template insertion.
    """
    import numpy as np

    n, m = len(template_letters), len(sequence)
    if n == 0:
        return []
    negative = -(10**9)
    query = np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)
    columns = np.arange(m + 1)
    # H: best score; F: template insertion (vertical); per-cell pointers for traceback.
    h_previous = np.zeros(m + 1, dtype=np.int64)  # row 0: leading declared residues are free
    f_previous = np.full(m + 1, negative, dtype=np.int64)
    h_from = np.zeros((n + 1, m + 1), dtype=np.int8)  # 0 diagonal, 1 F, 2 E
    f_open = np.zeros((n + 1, m + 1), dtype=bool)
    e_open = np.zeros((n + 1, m + 1), dtype=bool)
    for i in range(1, n + 1):
        residue = ord(template_letters[i - 1])
        diagonal = np.full(m + 1, negative, dtype=np.int64)
        diagonal[1:] = h_previous[:-1] + np.where(query == residue, MATCH, MISMATCH)
        opened = h_previous - GAP_OPEN
        extended = f_previous - GAP_EXTEND
        f_open[i] = opened >= extended
        f_row = np.maximum(opened, extended)
        f_row[0] = -(GAP_OPEN + (i - 1) * GAP_EXTEND)  # template residues before the declared start
        f_open[i, 0] = i == 1
        best = np.maximum(diagonal, f_row)
        # E (declared deletion) opened from H without E; valid because GAP_OPEN >= GAP_EXTEND.
        ramp = best + GAP_EXTEND * columns
        prefix = np.maximum.accumulate(ramp)
        e_row = np.full(m + 1, negative, dtype=np.int64)
        e_row[1:] = prefix[:-1] - GAP_OPEN - GAP_EXTEND * (columns[1:] - 1)
        e_open[i, 1:] = e_row[1:] == best[:-1] - GAP_OPEN
        h_row = np.maximum(best, e_row)
        h_from[i] = np.where(diagonal >= np.maximum(f_row, e_row), 0, np.where(f_row >= e_row, 1, 2))
        h_from[i, 0] = 1
        h_previous, f_previous = h_row, f_row
    # Trailing declared residues are free: end anywhere in the last row (earliest best column).
    j = int(np.argmax(h_previous))
    mapping: list[int | None] = [None] * n
    i, state = n, 0
    while i > 0:
        if state == 0:
            move = int(h_from[i, j]) if j > 0 else 1
            if move == 0:
                mapping[i - 1] = j - 1
                i, j = i - 1, j - 1
            else:
                state = move
        elif state == 1:  # template residue i-1 is an insertion
            opened = bool(f_open[i, j])
            i -= 1
            state = 0 if opened else 1
        else:  # declared residue j-1 is not covered
            opened = bool(e_open[i, j])
            j -= 1
            state = 0 if opened else 2
    return mapping


def align_template(spec: TemplateSpec, sequence: str) -> TemplateAlignment:
    """Align one template chain to a declared sequence and apply the acceptance thresholds.

    Raises:
        TemplateError: If the file is unusable or the template is below the thresholds.
    """
    _, chain, chain_id = _read_chain(spec.path, spec.chain_id)
    residues = _protein_residues(chain)
    if not residues:
        raise TemplateError(f"Template {spec.path} chain {chain_id} has no protein residue with a CA atom")
    letters = "".join(_letter(residue.name) or "X" for residue in residues)
    mapping = align_to_sequence(letters, sequence)
    aligned = [(index, position) for index, position in enumerate(mapping) if position is not None]
    identical = sum(1 for index, position in aligned if letters[index] == sequence[position])
    identity = identical / len(aligned) if aligned else 0.0
    coverage = len(aligned) / len(sequence)
    if identity < spec.min_identity or coverage < spec.min_coverage:
        raise TemplateError(
            f"Template {spec.path} chain {chain_id} aligns with identity {identity:.2f} over "
            f"{coverage:.0%} of the declared {len(sequence)}-residue chain (thresholds: identity "
            f"{spec.min_identity}, coverage {spec.min_coverage}); is it the right chain?"
        )
    return TemplateAlignment(
        template_chain=chain_id,
        positions=tuple(position + 1 for _, position in aligned),
        template_letters="".join(letters[index] for index, _ in aligned),
        observed=len(residues),
        identical=identical,
        identity=identity,
        coverage=coverage,
    )


def _release_date(path: Path) -> str:
    """Earliest revision date of an mmCIF source, else the placeholder date."""
    import gemmi

    if not str(path).lower().replace(".gz", "").endswith((".cif", ".mmcif")):
        return DEFAULT_RELEASE_DATE
    try:
        block = gemmi.cif.read(str(path)).sole_block()
        dates = sorted(value for value in block.find_values("_pdbx_audit_revision_history.revision_date")
                       if len(value) == 10)
    except (RuntimeError, ValueError):
        return DEFAULT_RELEASE_DATE
    return dates[0] if dates else DEFAULT_RELEASE_DATE


def write_normalized(
    spec: TemplateSpec,
    sequence: str,
    query_chain_id: str,
    destination: Path,
    *,
    identical_only: bool,
) -> tuple[Path, TemplateAlignment]:
    """Write the normalized single-chain mmCIF of one template (see module docstring).

    Args:
        spec: Template.
        sequence: Declared chain sequence.
        query_chain_id: Declared chain id the template is renamed to.
        destination: Output mmCIF path.
        identical_only: Keep only residues identical to the declared sequence.

    Returns:
        tuple: Written path and the alignment.

    Raises:
        TemplateError: For unusable templates.
    """
    import gemmi

    alignment = align_template(spec, sequence)
    _, chain, _ = _read_chain(spec.path, spec.chain_id)
    residues = _protein_residues(chain)
    letters = "".join(_letter(residue.name) or "X" for residue in residues)
    mapping = align_to_sequence(letters, sequence)
    three = [_three(code) for code in sequence]
    # Entity sequence: declared residues, with the template's own residues where they are
    # aligned and kept, so atom records and the entity sequence agree (engines realign the
    # query against it) and unresolved positions keep the declared residue.
    entity_letters = list(sequence)
    entity_three = list(three)
    observed: dict[int, str] = {}
    structure = gemmi.Structure()
    structure.name = f"tpl{_sha256(spec.path)[:8]}"
    model = gemmi.Model(1)
    out_chain = gemmi.Chain(query_chain_id)
    kept = 0
    for index, (residue, position) in enumerate(zip(residues, mapping)):
        if position is None:
            continue
        if identical_only and letters[index] != sequence[position]:
            continue
        copy = gemmi.Residue()
        copy.name = residue.name if not identical_only else three[position]
        entity_three[position] = copy.name
        entity_letters[position] = letters[index] if not identical_only else sequence[position]
        observed[position] = copy.name
        copy.seqid = gemmi.SeqId(position + 1, " ")
        copy.label_seq = position + 1
        copy.subchain = query_chain_id
        copy.entity_type = gemmi.EntityType.Polymer
        seen: set[str] = set()
        for atom in residue:
            if atom.element.name == "H" or atom.name in seen:
                continue  # hydrogens and alternate conformations beyond the first
            seen.add(atom.name)
            new = gemmi.Atom()
            new.name, new.element, new.pos = atom.name, atom.element, atom.pos
            new.occ, new.b_iso, new.altloc = 1.0, atom.b_iso, "\0"
            copy.add_atom(new)
        out_chain.add_residue(copy)
        kept += 1
    if kept == 0:
        raise TemplateError(f"Template {spec.path}: no residue remains after normalization")
    model.add_chain(out_chain)
    structure.add_model(model)
    entity = gemmi.Entity("1")
    entity.entity_type = gemmi.EntityType.Polymer
    entity.polymer_type = gemmi.PolymerType.PeptideL
    entity.subchains = [query_chain_id]
    entity.full_sequence = entity_three
    structure.entities.append(entity)
    document = structure.make_mmcif_document()
    block = document.sole_block()
    entity_sequence = "".join(entity_letters)
    # Engines (OpenFold3 CIF-direct templates) read the canonical one-letter sequence and
    # the asym -> entity map of the polymer sequence scheme.
    block.set_mmcif_category(
        "_entity_poly.",
        {
            "entity_id": ["1"],
            "type": ["polypeptide(L)"],
            "nstd_linkage": ["no"],
            "nstd_monomer": ["no"],
            "pdbx_seq_one_letter_code": [entity_sequence],
            "pdbx_seq_one_letter_code_can": [entity_sequence],
            "pdbx_strand_id": [query_chain_id],
        },
    )
    count = len(entity_three)
    numbers = [str(position + 1) for position in range(count)]
    block.set_mmcif_category(
        "_pdbx_poly_seq_scheme.",
        {
            "asym_id": [query_chain_id] * count,
            "entity_id": ["1"] * count,
            "seq_id": numbers,
            "mon_id": entity_three,
            "ndb_seq_num": numbers,
            "pdb_seq_num": numbers,
            "auth_seq_num": [numbers[p] if p in observed else None for p in range(count)],
            "pdb_mon_id": [observed.get(p) for p in range(count)],
            "auth_mon_id": [observed.get(p) for p in range(count)],
            "pdb_strand_id": [query_chain_id] * count,
            "pdb_ins_code": [False] * count,
            "hetero": ["n"] * count,
        },
    )
    block.set_pair("_pdbx_audit_revision_history.revision_date", _release_date(spec.path))
    block.set_pair("_pdbx_audit_revision_history.ordinal", "1")
    destination.parent.mkdir(parents=True, exist_ok=True)
    document.write_file(str(destination))
    return destination, alignment


def _three(code: str) -> str:
    """Three-letter residue name of a one-letter code."""
    import gemmi

    return gemmi.expand_one_letter(code, gemmi.ResidueKind.AA) or "UNK"


def prepare_templates(
    specs: list[TemplateSpec],
    sequence: str,
    query_chain_id: str,
    directory: Path,
    *,
    variants: tuple[str, ...],
) -> list[PreparedTemplate]:
    """Normalize every template of one declared chain.

    Args:
        specs: Templates of the chain.
        sequence: Declared chain sequence.
        query_chain_id: Declared chain id (first copy for homomers).
        directory: Output directory (content-addressed below it).
        variants: ``aligned`` (all aligned residues, template residue names kept)
            and/or ``identical`` (only residues identical to the declared sequence).

    Returns:
        list[PreparedTemplate]: One per template, in configuration order.
    """
    prepared = []
    for spec in specs:
        digest = _sha256(spec.path)
        key = hashlib.sha256(
            json.dumps([digest, spec.chain_id, sequence, query_chain_id]).encode()
        ).hexdigest()[:16]
        files: dict[str, Path] = {}
        digests: dict[str, str] = {}
        alignment: TemplateAlignment | None = None
        for variant in variants:
            if variant not in TEMPLATE_VARIANTS:
                raise ValueError(f"Unknown template variant {variant!r}; expected one of {TEMPLATE_VARIANTS}")
            path, alignment = write_normalized(
                spec, sequence, query_chain_id, directory / key / f"template_{key}_{variant}.cif",
                identical_only=variant == "identical",
            )
            files[variant] = path
            digests[variant] = _sha256(path)
        if alignment is None:
            raise ValueError("At least one template variant is required")
        prepared.append(PreparedTemplate(spec.path, digest, query_chain_id, alignment, files, digests,
                                         spec.force, spec.force_threshold_angstrom))
    return prepared


@dataclass(frozen=True)
class StructureSequence:
    """Sequence of one protein chain read from a structure file.

    Attributes:
        sequence: One-letter sequence (parent letter for modified residues).
        source: ``entity_sequence`` when the file records the full construct
            (mmCIF ``_entity_poly_seq`` or PDB ``SEQRES``; unresolved residues
            included) or ``observed_residues`` when only modelled residues are
            available (unresolved loops and termini are then missing).
        observed: Number of residues with coordinates.
    """

    sequence: str
    source: str
    observed: int


def read_structure_sequences(path: Path) -> dict[str, StructureSequence]:
    """Sequences of the protein chains of a structure file.

    The full construct sequence is taken from ``_entity_poly_seq`` (mmCIF) or
    ``SEQRES`` (PDB) when the file records it, so unresolved residues are included;
    otherwise the observed residues are used, which omits unresolved loops.

    Args:
        path: PDB or mmCIF file.

    Returns:
        dict: Author chain id to its sequence and the sequence's source.

    Raises:
        TemplateError: If the file cannot be read.
    """
    import gemmi

    try:
        structure = gemmi.read_structure(str(path))
    except (RuntimeError, ValueError) as error:
        raise TemplateError(f"Cannot read structure {path}: {error}") from error
    if len(structure) == 0:
        raise TemplateError(f"Structure {path} contains no model")
    structure.setup_entities()
    sequences: dict[str, StructureSequence] = {}
    for chain in structure[0]:
        residues = _protein_residues(chain)
        if not residues or chain.name in sequences:
            continue
        entity = structure.get_entity_of(chain.get_polymer())
        full = [gemmi.Entity.first_mon(name) for name in entity.full_sequence] if entity else []
        letters = [_letter(name) for name in full]
        if full and all(letters):
            sequences[chain.name] = StructureSequence("".join(letters), "entity_sequence", len(residues))  # type: ignore[arg-type]
        else:
            observed = "".join(_letter(residue.name) or "X" for residue in residues)
            sequences[chain.name] = StructureSequence(observed, "observed_residues", len(residues))
    return sequences
