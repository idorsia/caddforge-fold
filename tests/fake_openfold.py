"""Minimal stand-in for ``run_openfold predict`` used by the test engine pack.

Writes outputs in the OpenFold3 0.5.1 layout (see ``fake_structures`` for the
geometry and the ``FAKE_OF3_*`` failure injections). Additional variables:

- FAKE_OF3_SKIP_QUERY: comma-separated queries without output.
- FAKE_OF3_EXIT_CODE: process exit code after writing outputs.
- FAKE_OF3_SAMPLES_WRITTEN: write only this many samples per seed.
- FAKE_OF3_REJECT_TEMPLATE: template stems the preprocessor log does not select.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml
from fake_structures import build_complex, env_set, template_record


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
    assert args.use_msa_server == "false"
    assert args.inference_ckpt_path.is_file()
    runner = yaml.safe_load(args.runner_yaml.read_text())
    queries = json.loads(args.query_json.read_text())["queries"]
    templated = [entry for query in queries.values() for entry in query["chains"] if "template_cif_paths" in entry]
    assert args.use_templates == ("true" if templated else "false"), args.use_templates
    templates = {}
    if templated:
        settings = runner["template_preprocessor_settings"]
        assert settings["fetch_missing_structures"] is False and settings["structure_file_format"] == "cif"
        structures = Path(settings["structure_directory"])
        logs = Path(settings["output_directory"]) / "template_logs"
        logs.mkdir(parents=True, exist_ok=True)
        lines = []
        for entry in templated:
            assert len(entry["template_cif_paths"]) == len(entry["template_cif_chain_ids"])
            for path, chain_id in zip(entry["template_cif_paths"], entry["template_cif_chain_ids"]):
                path = Path(path)
                # CIF-direct templates are resolved by stem in the structure directory.
                assert (structures / f"{path.stem}.cif").is_file(), f"{path.stem} not in {structures}"
                record = template_record(path)
                assert chain_id in record["chains"]
                templates[path.stem] = record
                if path.stem not in env_set("FAKE_OF3_REJECT_TEMPLATE"):
                    lines.append(f"Selected chain {chain_id} from {path.stem} (seq_id=1.000, q_cov=1.000)")
        (logs / f"{os.getpid()}.log").write_text("\n".join(lines) + "\n")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "environment.json").write_text(json.dumps(dict(os.environ)))
    (args.output_dir / "invocation.json").write_text(
        json.dumps({"checkpoint": str(args.inference_ckpt_path), "query_json": str(args.query_json),
                    "templates": templates})
    )
    samples_written = int(os.environ.get("FAKE_OF3_SAMPLES_WRITTEN", args.num_diffusion_samples))
    for query_id, query in queries.items():
        if query_id in env_set("FAKE_OF3_SKIP_QUERY"):
            continue
        proteins = []
        for entry in query["chains"]:
            if entry["molecule_type"] == "protein":
                ids = entry["chain_ids"] if isinstance(entry["chain_ids"], list) else [entry["chain_ids"]]
                proteins += [(chain_id, entry["sequence"]) for chain_id in ids]
        ligand = next(entry for entry in query["chains"] if entry["molecule_type"] == "ligand")
        for seed in runner["experiment_settings"]["seeds"]:
            directory = args.output_dir / query_id / f"seed_{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            for sample in range(1, min(samples_written, args.num_diffusion_samples) + 1):
                prefix = directory / f"{query_id}_seed_{seed}_sample_{sample}"
                structure = build_complex(query_id, proteins, ligand["chain_ids"], ligand["smiles"], seed, sample,
                                          "FAKE_OF3", ligand.get("ligand_name", "LIG"))
                structure.make_mmcif_document().write_file(f"{prefix}_model.cif")
                Path(f"{prefix}_confidences_aggregated.json").write_text(
                    json.dumps({"avg_plddt": 80.0 + sample, "sample_ranking_score": 0.5 + 0.01 * sample})
                )
    print(f"predicted {len(queries)} queries", flush=True)
    return int(os.environ.get("FAKE_OF3_EXIT_CODE", "0"))


if __name__ == "__main__":
    sys.exit(main())
