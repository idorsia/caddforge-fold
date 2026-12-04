"""Protein sequence and chain-identifier validation shared by fold tools."""

from __future__ import annotations

import hashlib
import re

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
