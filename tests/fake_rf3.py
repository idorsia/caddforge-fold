"""Minimal stand-in for ``rf3 fold`` (rc-foundry 1.0.0) used by the test pack.

Parses Hydra ``key=value`` overrides, reads the input JSON list and writes the
native layout ``<out_dir>/<name>/seed-<s>_sample-<i>/<name>_seed-<s>_sample-<i>_model.cif``
with ``_summary_confidences.json`` (``i`` is zero-based). Each call appends its
overrides and the MSA headers it read to ``<out_dir>/invocation.json``.

Failure injection (``FAKE_RF3_*``; geometry variables in ``fake_structures``):

- FAKE_RF3_FAIL_SEED: seed whose process exits 1 without output.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from fake_structures import build_complex, template_record


def main() -> int:
    assert sys.argv[1] == "fold"
    overrides = dict(item.split("=", 1) for item in sys.argv[2:])
    seed = int(overrides["seed"])
    out = Path(overrides["out_dir"])
    assert Path(overrides["ckpt_path"]).is_file()
    assert overrides["early_stopping_plddt_threshold"] == "null"
    if seed == int(os.environ.get("FAKE_RF3_FAIL_SEED", "-1")):
        print("injected failure", file=sys.stderr)
        return 1
    samples = int(overrides["diffusion_batch_size"])
    examples = json.loads(Path(overrides["inputs"]).read_text())
    seen = {}
    templates: dict[str, dict] = {}
    for example in examples:
        name = example["name"]
        proteins, msas = [], {}
        for component in example["components"]:
            if "seq" in component or "path" in component:
                if "path" in component:
                    assert component.get("custom_parse_kwargs") == {"add_missing_atoms": True}, component
                    record = template_record(Path(component["path"]))
                    assert len(record["chains"]) == 1
                    sequence = record["sequence"]
                    templates[f"{name}:{component['chain_id']}"] = record
                    msa_paths = component.get("msa_paths", {})
                    assert set(msa_paths) <= {component["chain_id"]}, msa_paths
                    msa = msa_paths.get(component["chain_id"])
                else:
                    sequence = component["seq"]
                    msa = component.get("msa_path")
                proteins.append((component["chain_id"], sequence))
                if msa is not None:
                    path = Path(msa)
                    assert path.is_file(), f"missing MSA {path}"
                    msas[component["chain_id"]] = [line.strip() for line in path.read_text().splitlines()
                                                   if line.startswith(">")]
            else:
                ligand = component
        templated = {key.split(":", 1)[1] for key in templates if key.startswith(f"{name}:")}
        assert set(example.get("template_selection", [])) == templated, (example.get("template_selection"), templated)
        seen[name] = msas
        for index in range(samples):
            stem = f"{name}_seed-{seed}_sample-{index}"
            directory = out / name / f"seed-{seed}_sample-{index}"
            directory.mkdir(parents=True, exist_ok=True)
            structure = build_complex(name, proteins, ligand["chain_id"], ligand["smiles"], seed, index + 1,
                                      "FAKE_RF3", "L:0")
            structure.make_mmcif_document().write_file(str(directory / f"{stem}_model.cif"))
            (directory / f"{stem}_summary_confidences.json").write_text(
                json.dumps({"ranking_score": 0.6 + 0.01 * index, "ptm": 0.8, "iptm": 0.7})
            )
    log = out / "invocation.json"
    out.mkdir(parents=True, exist_ok=True)
    previous = json.loads(log.read_text()) if log.is_file() else []
    previous.append({"overrides": overrides, "msa_headers": seen, "templates": templates})
    log.write_text(json.dumps(previous))
    return 0


if __name__ == "__main__":
    sys.exit(main())
