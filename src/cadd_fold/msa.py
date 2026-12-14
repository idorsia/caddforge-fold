"""Validation and staging of precomputed per-chain MSAs.

The canonical representation is one A3M per chain and role (unpaired or paired)
whose first record is the chain's query sequence. Engine adapters decide the file
names their engine expects. Staging reads the source once, verifies its digest
against the reviewed digest and writes exactly the bytes it hashed (minus leading
comment lines), so provenance describes what the engine consumed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


class MSAError(ValueError):
    """An MSA file cannot be used for the declared chain."""


@dataclass(frozen=True)
class StagedMSA:
    """Digests of one staged alignment."""

    source: Path
    destination: Path
    source_sha256: str
    staged_sha256: str


def sequence_key(sequence: str) -> str:
    """Stable identifier for a protein sequence."""
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()[:16]


def _query_sequence(lines: list[str], path: Path) -> str:
    sequence: list[str] = []
    started = False
    for raw in lines:
        line = raw.strip().replace("\x00", "")
        if not line or (not started and line.startswith("#")):
            continue
        if line.startswith(">"):
            if started:
                break
            started = True
            continue
        if not started:
            raise MSAError(f"{path} is not an A3M file: sequence data before the first header")
        sequence.append(line)
    if not sequence:
        raise MSAError(f"{path} contains no query sequence")
    return "".join(character for character in "".join(sequence) if character.isupper())


def read_query_sequence(path: Path) -> str:
    """Return the first (query) sequence of an A3M file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return _query_sequence(handle.readlines(), Path(path))


def read_a3m_records(path: Path) -> list[tuple[str, str]]:
    """All records of an A3M file in order.

    Comment lines before the first header are skipped and multi-line sequences
    are joined. Lower-case insertion states are kept.

    Args:
        path: A3M file.

    Returns:
        list[tuple[str, str]]: (header without ``>``, aligned sequence) per record.

    Raises:
        MSAError: If sequence data precede the first header.
    """
    records: list[tuple[str, str]] = []
    header: str | None = None
    parts: list[str] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip().replace("\x00", "")
            if not line or (header is None and line.startswith("#")):
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(parts)))
                header, parts = line[1:], []
                continue
            if header is None:
                raise MSAError(f"{path} is not an A3M file: sequence data before the first header")
            parts.append(line)
    if header is not None:
        records.append((header, "".join(parts)))
    return records


def validate_msa(path: Path, sequence: str) -> str:
    """Require an existing A3M whose query row equals the chain sequence.

    Args:
        path: A3M file.
        sequence: Declared chain sequence.

    Returns:
        str: SHA-256 of the validated bytes.

    Raises:
        MSAError: If the file is missing or belongs to another sequence.
    """
    path = Path(path)
    if not path.is_file():
        raise MSAError(f"MSA file not found: {path}")
    data = path.read_bytes()
    query = _query_sequence(data.decode("utf-8").splitlines(), path)
    if query != sequence:
        raise MSAError(
            f"MSA {path} starts with a {len(query)}-residue query that does not match the "
            f"declared {len(sequence)}-residue chain sequence"
        )
    return hashlib.sha256(data).hexdigest()


def stage_a3m(source: Path, destination: Path, *, expected_sha256: str | None = None) -> StagedMSA:
    """Stage one alignment from the same bytes that are hashed.

    Args:
        source: Validated A3M.
        destination: Engine-specific staged file.
        expected_sha256: Digest recorded at review; a mismatch is an error.

    Returns:
        StagedMSA: Source and staged digests.

    Raises:
        MSAError: If the source changed after review.
    """
    data = Path(source).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise MSAError(f"MSA {source} changed after review (sha256 {digest}, reviewed {expected_sha256})")
    lines = data.decode("utf-8").replace("\x00", "").splitlines(keepends=True)
    start = 0
    while start < len(lines) and (not lines[start].strip() or lines[start].startswith("#")):
        start += 1
    staged = "".join(lines[start:]).encode("utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(staged)
    return StagedMSA(Path(source), destination, digest, hashlib.sha256(staged).hexdigest())


MSA_MANIFEST_KIND = "cadd_fold.msa_manifest"
SUPPORTED_MSA_MANIFEST_SCHEMAS = frozenset({1})


def assign_from_manifest(chains: list, manifest_path: Path) -> tuple[str, dict]:
    """Fill missing per-chain MSA paths from a ``fold/colabfold-search`` manifest.

    Chains with explicit paths are left unchanged. The manifest query is chosen
    by chain composition: paired MSAs are only taken from a query with exactly
    the same entity sequences, because pairing depends on the partners. Unpaired
    MSAs depend only on the sequence.

    Args:
        chains: Objects with ``sequence``, ``unpaired_msa_path`` and
            ``paired_msa_path`` attributes (modified in place).
        manifest_path: ``msa_manifest.json``.

    Returns:
        tuple: SHA-256 of the manifest and a record of the assignments.

    Raises:
        MSAError: If the manifest is unsupported or lacks a required MSA.
    """
    import json

    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise MSAError(f"MSA manifest not found: {manifest_path}")
    data = manifest_path.read_bytes()
    manifest = json.loads(data)
    if manifest.get("kind") != MSA_MANIFEST_KIND or manifest.get("schema_version") not in SUPPORTED_MSA_MANIFEST_SCHEMAS:
        raise MSAError(f"{manifest_path} is not a supported fold/colabfold-search MSA manifest")
    root = manifest_path.parent
    composition = sorted(chain.sequence for chain in chains)
    by_sequence: dict[str, dict] = {}
    exact: dict[str, dict] = {}
    for query in manifest["queries"]:
        records = {record["sequence"]: {**record, "query": query["name"]} for record in query["chains"]}
        for sequence, record in records.items():
            by_sequence.setdefault(sequence, record)
        if sorted(records) == composition:
            exact = exact or records
    heteromer = len(chains) > 1
    if heteromer:
        explicit = [chain.paired_msa_path is not None for chain in chains]
        if any(explicit) and not all(explicit):
            # Rows of paired MSAs pair only within one search; never mix sources.
            raise MSAError(
                "Paired MSAs of a heteromer must all come from one source: give paired_msa_path for "
                "every chain or for none (then the manifest supplies all of them)"
            )
    assignments = {}

    def verified(relative: str, digest: str | None) -> Path:
        path = (root / relative).resolve()
        if not path.is_file():
            raise MSAError(f"{manifest_path} references a missing MSA: {path}")
        if digest is not None and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise MSAError(f"{path} does not match the digest recorded in {manifest_path}")
        return path

    for chain in chains:
        record = exact.get(chain.sequence) or by_sequence.get(chain.sequence)
        if record is None:
            continue
        assigned = {"query": record["query"]}
        if chain.unpaired_msa_path is None:
            chain.unpaired_msa_path = verified(record["unpaired_msa"], record.get("unpaired_msa_sha256"))
            assigned["unpaired_msa"] = str(chain.unpaired_msa_path)
        if heteromer and chain.paired_msa_path is None:
            paired = exact.get(chain.sequence, {})
            if not paired.get("paired_msa"):
                raise MSAError(
                    f"{manifest_path} has no paired MSA for this chain composition; search the complex "
                    "as one query with all chains"
                )
            chain.paired_msa_path = verified(paired["paired_msa"], paired.get("paired_msa_sha256"))
            assigned["paired_msa"] = str(chain.paired_msa_path)
        assignments[",".join(getattr(chain, "chain_ids", []))] = assigned
    return hashlib.sha256(data).hexdigest(), assignments
