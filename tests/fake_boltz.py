"""Minimal stand-in for ``boltz predict`` (boltz-community 2.15.2) used by the test pack.

Reads the YAML inputs of a directory and writes the native layout
``<out_dir>/boltz_results_<input>/predictions/<id>/<id>_model_<rank>.cif`` with
``confidence_<id>_model_<rank>.json``. It asserts the offline contract: a cache
with ``mols``, ``boltz2_conf.ckpt`` and ``boltz2_aff.ckpt`` and no MSA server.
Each call appends its arguments and parsed inputs to ``<out_dir>/invocation.json``.

Failure injection (``FAKE_BOLTZ_*``; geometry variables in ``fake_structures``):

- FAKE_BOLTZ_FAIL_SEED: seed whose process exits 1 without output.
- FAKE_BOLTZ_SKIP_QUERY: comma-separated queries without output.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import yaml
from fake_structures import build_complex, env_set, template_record


def _templates(document: dict, proteins: list[tuple[str, str]]) -> list[dict]:
    """Validate ``templates`` entries the way Boltz-2's schema parser does."""
    chains = {chain_id for chain_id, _ in proteins}
    records = []
    for entry in document.get("templates", []):
        assert set(entry) <= {"cif", "chain_id", "template_id", "force", "threshold"}, entry
        assert len(entry["chain_id"]) == len(entry["template_id"]), entry
        assert set(entry["chain_id"]) <= chains, entry
        if entry.get("force"):
            assert entry["threshold"] > 0
        record = template_record(Path(entry["cif"]))
        assert set(entry["template_id"]) <= set(record["chains"]), (entry, record)
        records.append({**entry, **record})
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command")
    parser.add_argument("input", type=Path)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--diffusion_samples", type=int, required=True)
    parser.add_argument("--use_msa_server", action="store_true")
    args, rest = parser.parse_known_args()
    assert args.command == "predict"
    assert not args.use_msa_server, "MSA server must never be used"
    for name in ("mols", "boltz2_conf.ckpt", "boltz2_aff.ckpt"):
        assert (args.cache / name).exists(), f"cache lacks {name}"
    assert any((args.cache / "mols").iterdir()), "empty mols library"
    assert args.checkpoint.is_file()
    if args.seed == int(os.environ.get("FAKE_BOLTZ_FAIL_SEED", "-1")):
        print("injected failure", file=sys.stderr)
        return 1
    root = args.out_dir / f"boltz_results_{args.input.stem}" / "predictions"
    documents = {}
    for path in sorted(args.input.glob("*.yaml")):
        query_id = path.stem
        document = yaml.safe_load(path.read_text())
        msas = {}
        proteins = []
        for item in document["sequences"]:
            if "protein" in item:
                entry = item["protein"]
                ids = entry["id"] if isinstance(entry["id"], list) else [entry["id"]]
                proteins += [(chain_id, entry["sequence"]) for chain_id in ids]
                if entry["msa"] != "empty":
                    msa = Path(entry["msa"])
                    assert msa.is_file(), f"missing MSA {msa}"
                    if msa.suffix == ".csv":
                        with msa.open() as handle:
                            rows = list(csv.DictReader(handle))
                        assert set(rows[0]) == {"key", "sequence"}
                        msas[",".join(ids)] = {"format": "csv", "paired": sum(r["key"] != "-1" for r in rows),
                                               "unpaired": sum(r["key"] == "-1" for r in rows)}
                    else:
                        msas[",".join(ids)] = {"format": "a3m"}
                else:
                    msas[",".join(ids)] = {"format": "empty"}
            else:
                ligand = item["ligand"]
        documents[query_id] = {"msas": msas, "constraints": document.get("constraints", []),
                               "templates": _templates(document, proteins)}
        if query_id in env_set("FAKE_BOLTZ_SKIP_QUERY"):
            continue
        directory = root / query_id
        directory.mkdir(parents=True, exist_ok=True)
        for rank in range(args.diffusion_samples):
            structure = build_complex(query_id, proteins, ligand["id"], ligand["smiles"], args.seed, rank + 1,
                                      "FAKE_BOLTZ")
            structure.make_mmcif_document().write_file(str(directory / f"{query_id}_model_{rank}.cif"))
            (directory / f"confidence_{query_id}_model_{rank}.json").write_text(
                json.dumps({"confidence_score": 0.9 - 0.01 * rank, "ptm": 0.8, "iptm": 0.7})
            )
    log = args.out_dir / "invocation.json"
    previous = json.loads(log.read_text()) if log.is_file() else []
    previous.append({"argv": sys.argv[1:], "rest": rest, "inputs": documents,
                     "boltz_cache": os.environ.get("BOLTZ_CACHE")})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(previous))
    return 0


if __name__ == "__main__":
    sys.exit(main())
