"""Protein sequence and chain-identifier validation shared by fold tools."""

from __future__ import annotations

import gzip
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

_AMINO_ACIDS = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYXU]+$")
# Receptors are exported as PDB for downstream tools, which allows one character.
_CHAIN_ID = re.compile(r"^[A-Za-z0-9]$")


def normalize_sequence(value: str) -> str:
    """Upper-case one-letter sequence without whitespace.

    Raises:
        ValueError: If the sequence contains other characters.
    """
    value = "".join(value.split()).upper()
    if not _AMINO_ACIDS.match(value):
        raise ValueError("sequence must contain one-letter amino-acid codes only")
    return value


def validate_chain_ids(value: list[str]) -> list[str]:
    """Require single-character chain identifiers.

    Raises:
        ValueError: For identifiers that cannot be written to PDB.
    """
    for chain_id in value:
        if not _CHAIN_ID.match(chain_id):
            raise ValueError(
                f"Invalid chain id {chain_id!r}: use one ASCII letter or digit, because "
                "receptors are exported as PDB (one-character chain ids)"
            )
    return value


def sequence_sha256(sequence: str) -> str:
    """Full SHA-256 of a normalized sequence (cache and provenance identity)."""
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


#: Chain ids assigned to the chains of a FASTA record, in order.
FASTA_CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_NAME_CHARACTERS = re.compile(r"[^A-Za-z0-9_.-]")


@dataclass(frozen=True)
class FastaRecord:
    """One FASTA record as a protein (complex) query.

    Attributes:
        name: Query name derived from the header's first word.
        header: Header line without ``>``.
        chains: (chain ids, sequence) per distinct entity, in order of appearance.
        line: One-based line number of the header.
    """

    name: str
    header: str
    chains: tuple[tuple[tuple[str, ...], str], ...]
    line: int


def query_name(header: str) -> str:
    """Query name of a FASTA header: its first word, with other characters than
    letters, digits, ``_``, ``.`` and ``-`` replaced by ``_`` (for example UniProt
    ``sp|P00720|ENLYS_BPT4`` becomes ``sp_P00720_ENLYS_BPT4``).

    Raises:
        ValueError: If no usable name remains.
    """
    word = header.split()[0] if header.split() else ""
    name = _NAME_CHARACTERS.sub("_", word).lstrip("_.-")[:64]
    if not name:
        raise ValueError(f"FASTA header {header!r} has no usable name (first word)")
    return name


def read_fasta(path: Path) -> list[FastaRecord]:
    """Read protein queries from a FASTA file.

    Each record is one query. Following the ColabFold convention, ``:`` separates
    the chains of a complex (``>complex`` / ``SEQ1:SEQ2``); chains get ids ``A``,
    ``B``, ... in order and identical chains become copies of one entity. Line
    breaks and whitespace inside sequences are ignored, as is one terminal ``*``
    per chain. Lines starting with ``;`` are comments.

    Args:
        path: FASTA file (optionally gzipped).

    Returns:
        list[FastaRecord]: Records in file order.

    Raises:
        ValueError: With the file and line for malformed input, empty or invalid
            sequences, more chains than ids, and duplicate query names.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:  # type: ignore[operator]
        lines = handle.read().splitlines()
    entries: list[tuple[str, int, list[str]]] = []
    for number, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith(">"):
            entries.append((line[1:].strip(), number, []))
        elif not entries:
            raise ValueError(f"{path}:{number}: sequence data before the first '>' header")
        else:
            entries[-1][2].append(line)
    if not entries:
        raise ValueError(f"{path}: no FASTA records")
    records: list[FastaRecord] = []
    names: dict[str, int] = {}
    for header, number, parts in entries:
        where = f"{path}:{number}"
        try:
            name = query_name(header)
        except ValueError as error:
            raise ValueError(f"{where}: {error}") from error
        if name in names:
            raise ValueError(f"{where}: query name {name!r} repeats the record at line {names[name]}")
        names[name] = number
        pieces = "".join(parts).split(":")
        if len(pieces) > len(FASTA_CHAIN_IDS):
            raise ValueError(f"{where}: {len(pieces)} chains exceed the {len(FASTA_CHAIN_IDS)} available chain ids")
        entities: dict[str, list[str]] = {}
        for index, piece in enumerate(pieces):
            piece = piece.strip()
            piece = piece.removesuffix("*")
            if not piece:
                raise ValueError(f"{where}: record {name!r} has an empty chain sequence")
            try:
                sequence = normalize_sequence(piece)
            except ValueError as error:
                raise ValueError(f"{where}: record {name!r} chain {index + 1}: {error}") from error
            entities.setdefault(sequence, []).append(FASTA_CHAIN_IDS[index])
        chains = tuple((tuple(ids), sequence) for sequence, ids in entities.items())
        records.append(FastaRecord(name, header, chains, number))
    return records
