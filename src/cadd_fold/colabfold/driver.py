"""ColabFold search driver executed with the interpreter of the ``colabfold`` pack.

This file is run as a script (``python driver.py request.json``) inside the
verified environment pack and must not import ``cadd_fold`` or ``caddforge``.
It reproduces the query-database construction of ``colabfold_search`` 1.6.3 and
calls ColabFold's own search functions, so search parameters stay identical to
upstream, but writes one alignment file per sequence instead of the merged
per-complex A3M of the CLI.

Request (JSON)::

    {"kind": "unpaired" | "paired", "mode": "local" | "server",
     "base": ".../work", "groups": [["SEQ", ...], ...], "settings": {...},
     "mmseqs": ".../bin/mmseqs", "uniref_db": "/abs/uniref30_2601_db",
     "env_db": "/abs/colabfold_envdb_2023" | null, "threads": 8,
     "server_url": null, "user_agent": "..."}

Response (``<base>/driver_result.json``): ``{"files": [[path per sequence], ...]}``
in the order of ``groups``.
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import subprocess
import sys
from pathlib import Path

SUPPORTED_COLABFOLD = {"1.6.3"}


def _query_database(mmseqs: Path, base: Path, groups: list[list[str]]) -> list[list[int]]:
    """Create ``qdb`` and ``qdb.lookup`` like ``colabfold_search`` (one file number per group)."""
    base.mkdir(parents=True, exist_ok=True)
    query = base / "query.fas"
    ids: list[list[int]] = []
    with query.open("w") as handle:
        for sequences in groups:
            for index, sequence in enumerate(sequences):
                handle.write(f">{101 + index}\n{sequence}\n")
    subprocess.check_call([str(mmseqs), "createdb", str(query), str(base / "qdb"), "--shuffle", "0", "--dbtype", "1"])
    with (base / "qdb.lookup").open("w") as handle:
        key = 0
        for number, sequences in enumerate(groups):
            group_ids = []
            for _ in sequences:
                handle.write(f"{key}\tgroup{number}\t{number}\n")
                group_ids.append(key)
                key += 1
            ids.append(group_ids)
    return ids


def _local(request: dict) -> list[list[str]]:
    from colabfold.mmseqs.search import mmseqs_search_monomer, mmseqs_search_pair

    settings = request["settings"]
    base = Path(request["base"])
    mmseqs = Path(request["mmseqs"])
    groups = request["groups"]
    ids = _query_database(mmseqs, base, groups)
    common = {
        "mmseqs": mmseqs,
        "dbbase": base,  # databases are absolute paths; joinpath keeps them
        "base": base,
        "uniref_db": Path(request["uniref_db"]),
        "prefilter_mode": settings["prefilter_mode"],
        "s": settings["sensitivity"],
        "db_load_mode": settings["db_load_mode"],
        "threads": request["threads"],
        "gpu": int(settings["gpu"]),
        "gpu_server": 0,
        "unpack": True,
    }
    if request["kind"] == "unpaired":
        use_env = request.get("env_db") is not None
        mmseqs_search_monomer(
            metagenomic_db=Path(request["env_db"]) if use_env else Path("unused"),
            use_env=use_env,
            use_templates=False,
            filter=settings["filter"],
            **common,
        )
        suffix = ".a3m"
    else:
        mmseqs_search_pair(
            pair_env=False,
            filter=settings["filter_paired"],
            pairing_strategy=settings["pairing_strategy"],
            **common,
        )
        suffix = ".paired.a3m"
    files = [[str(base / f"{key}{suffix}") for key in group] for group in ids]
    missing = [path for group in files for path in group if not Path(path).is_file()]
    if missing:
        raise RuntimeError(f"ColabFold produced no alignment for {len(missing)} sequences: {missing[:3]}")
    return files


def _server(request: dict) -> list[list[str]]:
    from colabfold.colabfold import run_mmseqs2

    settings = request["settings"]
    base = Path(request["base"])
    base.mkdir(parents=True, exist_ok=True)
    files: list[list[str]] = []
    groups = request["groups"]
    # Unpaired alignments are independent: send all sequences in one request.
    calls = [[seq for group in groups for seq in group]] if request["kind"] == "unpaired" else groups
    for number, sequences in enumerate(calls):
        result = run_mmseqs2(
            sequences,
            str(base / f"server_{number}"),
            # Paired MSAs use UniRef only, as in local mode (pair_env=False).
            use_env=settings["use_env"] and request["kind"] == "unpaired",
            use_filter=settings["filter"],
            use_templates=False,
            use_pairing=request["kind"] == "paired",
            pairing_strategy="complete" if settings["pairing_strategy"] == 1 else "greedy",
            host_url=request["server_url"],
            user_agent=request["user_agent"],
        )
        lines = result[0] if isinstance(result, tuple) else result
        group = []
        for index, text in enumerate(lines):
            path = base / f"group{number}_{index}{'.paired' if request['kind'] == 'paired' else ''}.a3m"
            path.write_text(text)
            group.append(str(path))
        files.append(group)
    if request["kind"] == "unpaired":
        flat, files = files[0], []
        for group in groups:
            files.append(flat[: len(group)])
            flat = flat[len(group):]
    return files


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    request = json.loads(Path(argv[0]).read_text())
    version = importlib.metadata.version("colabfold")
    if version not in SUPPORTED_COLABFOLD:
        raise SystemExit(f"Unsupported colabfold {version}; supported: {sorted(SUPPORTED_COLABFOLD)}")
    files = _server(request) if request["mode"] == "server" else _local(request)
    (Path(request["base"]) / "driver_result.json").write_text(json.dumps({"files": files, "colabfold": version}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
