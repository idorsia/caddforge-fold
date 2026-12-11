"""Fake ``colabfold.mmseqs.search`` writing deterministic per-sequence alignments.

Each call is appended to ``$FAKE_COLABFOLD_LOG``. ``FAKE_COLABFOLD_FAIL=1`` makes
searches fail; ``FAKE_COLABFOLD_WRONG_QUERY=1`` writes alignments of another sequence.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def _queries(base: Path) -> list[tuple[int, str, int]]:
    queries = []
    lines = (base / "query.fas").read_text().split()
    sequences = [line for line in lines if not line.startswith(">")]
    lookup = [line.split("\t") for line in (base / "qdb.lookup").read_text().splitlines()]
    for index, (key, _, group) in enumerate(lookup):
        queries.append((int(key), sequences[index], int(group)))
    return queries


def _log(kind: str, **values) -> None:
    path = os.environ.get("FAKE_COLABFOLD_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": kind, **{k: str(v) for k, v in values.items()}}) + "\n")


def _query(sequence: str) -> str:
    return "MAAAA" if os.environ.get("FAKE_COLABFOLD_WRONG_QUERY") else sequence


def mmseqs_search_monomer(*, base: Path, uniref_db: Path, metagenomic_db: Path, use_env: bool, **kwargs) -> None:
    if os.environ.get("FAKE_COLABFOLD_FAIL"):
        raise RuntimeError("fake search failure")
    queries = _queries(base)
    _log("unpaired", count=len(queries), uniref=uniref_db, env=metagenomic_db if use_env else None,
         gpu=kwargs.get("gpu"))
    for key, sequence, _ in queries:
        homolog = sequence[:-1] + "A"
        text = f">101\n{_query(sequence)}\n>UniRef100_X\n{homolog}\n\x00"
        if use_env:
            text += f">101\n{_query(sequence)}\n>env_hit\n{homolog.lower()}\n\x00"
        (base / f"{key}.a3m").write_text(text)


def mmseqs_search_pair(*, base: Path, uniref_db: Path, pairing_strategy: int, **kwargs) -> None:
    if os.environ.get("FAKE_COLABFOLD_PAIR_FAIL"):
        raise RuntimeError("fake paired search failure")
    queries = _queries(base)
    _log("paired", count=len(queries), strategy=pairing_strategy)
    for key, sequence, group in queries:
        (base / f"{key}.paired.a3m").write_text(f">101\n{_query(sequence)}\n>UniRef100_pair{group}\n{sequence}\n")
