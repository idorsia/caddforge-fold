"""Boltz-2 and RF3 adapters, multi-engine fold/predict and MSA reuse, with fake engine packs."""

from __future__ import annotations

import csv
import json
import tarfile
from pathlib import Path

import pytest
from caddforge.core.job import JobStatus
from conftest import SEQUENCE, write_a3m

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

PARTNER = "GSHMKVLAAGIVGLPNVGKSTLFNALT"


def _rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def _run(config):
    from cadd_fold.predict import PredictWorkflow

    workflow = PredictWorkflow(config)
    job = workflow.prepare_job()
    return job, workflow.run(job)


def _invocations(job, engine: str) -> list[dict]:
    calls = []
    for path in sorted(Path(job.run_directory).glob(f"results/predict/engine/{engine}/outputs/**/invocation.json")):
        calls.extend(json.loads(path.read_text()))
    return calls


# ---------------------------------------------------------------------------------------- configuration
def test_engine_settings_validation(engine_entry):
    from cadd_fold.engines import BoltzSettings, RF3Settings
    from cadd_fold.predict import PredictConfig

    # Disabled engines need no paths; enabled ones name what is missing.
    assert not BoltzSettings(enabled=False).enabled
    with pytest.raises(ValueError, match="mols_archive_path is required"):
        BoltzSettings.model_validate({**engine_entry("boltz"), "mols_archive_path": None})
    with pytest.raises(ValueError, match="env_pack_path is required"):
        RF3Settings(checkpoint_path=Path("x.ckpt"))
    with pytest.raises(ValueError, match="controlled by seeds"):
        BoltzSettings.model_validate({**engine_entry("boltz"), "extra_args": ["--seed", "7"]})
    with pytest.raises(ValueError, match="controlled by"):
        RF3Settings.model_validate({**engine_entry("rf3"), "extra_overrides": ["ckpt_path=/x"]})
    with pytest.raises(ValueError, match="4"):
        BoltzSettings.model_validate({**engine_entry("boltz"), "pocket_max_distance_angstrom": 2.0})
    with pytest.raises(ValueError, match="At least one engine"):
        PredictConfig.model_validate(
            {"protein_chains": [{"chain_ids": ["A"], "sequence": SEQUENCE}], "ligands_path": "x.sdf",
             "engines": [{"engine": "rf3", "enabled": False}]}
        )


def test_predict_show_config_lists_every_engine(monkeypatch):
    import yaml
    from caddforge import plugins
    from caddforge.cli.main import app
    from typer.testing import CliRunner

    from cadd_fold.engines import ENGINES
    from cadd_fold.predict import PredictConfig

    monkeypatch.setattr(plugins, "_iter_tool_entry_points", list)
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_fold.tool:PredictTool")
    shown = CliRunner().invoke(app, ["show-config", "fold", "predict"])
    assert shown.exit_code == 0, shown.output
    payload = yaml.safe_load(shown.output)
    assert set(payload) == set(PredictConfig.model_fields)
    by_engine = {entry["engine"]: entry for entry in payload["engines"]}
    assert set(by_engine) == set(ENGINES)
    for engine, (settings_cls, _) in ENGINES.items():
        assert set(by_engine[engine]) == set(settings_cls.model_fields)
    PredictConfig.model_validate(payload)


# ---------------------------------------------------------------------------------------- single engines
def test_boltz_alone_runs_offline_with_verified_cache(predict_config, engine_entry):
    config = predict_config(engines=[engine_entry("boltz", seeds=[3, 4])])
    job, result = _run(config)
    assert result.status == JobStatus.COMPLETED, (result.metrics, result.extra)
    rows = _rows(result.paths["usable_pose_manifest"])
    assert len(rows) == 3 * 2 * 2 and {row["engine"] for row in rows} == {"boltz"}
    assert {row["native_ranking_metric"] for row in rows} == {"boltz_confidence_score"}
    calls = _invocations(job, "boltz")
    assert sorted(int(call["argv"][call["argv"].index("--seed") + 1]) for call in calls) == [3, 4]
    for call in calls:
        assert "--use_potentials" in call["rest"] and "--override" in call["rest"]
        assert "--no_write_full_pae" in call["rest"]
        document = call["inputs"]["q00001"]
        assert document["msas"] == {"A": {"format": "a3m"}}
        pocket = document["constraints"][0]["pocket"]
        assert pocket["binder"] == "L" and pocket["contacts"] == [["A", 12], ["A", 15]]
        assert pocket["max_distance"] == 6.0
    provenance = json.loads(Path(result.paths["provenance"]).read_text())
    boltz = provenance["engines"][0]
    assert boltz["sample_meaning"].startswith("one-based confidence_score rank")
    assert set(boltz["assets"]) == {"checkpoint", "mols_archive", "affinity_checkpoint"}
    assert [item["returncode"] for item in boltz["invocations"]] == [0, 0]
    reviewed = provenance["reviewed_inputs"]["engines"][0]["assets"]
    assert reviewed["affinity_checkpoint"]["consumed"] is False


def test_rf3_alone_reports_unsupported_pocket(predict_config, engine_entry):
    config = predict_config(engines=[engine_entry("rf3")])
    job, result = _run(config)
    assert result.status == JobStatus.COMPLETED, (result.metrics, result.extra)
    rows = _rows(result.paths["usable_pose_manifest"])
    assert len(rows) == 3 * 2 and {row["engine"] for row in rows} == {"rf3"}
    assert sorted({int(row["sample"]) for row in rows}) == [1, 2]
    (call,) = _invocations(job, "rf3")
    overrides = call["overrides"]
    assert overrides["seed"] == "3" and overrides["diffusion_batch_size"] == "2"
    assert overrides["raise_if_missing_msa_for_protein_of_length_n"] == "1"
    provenance = json.loads(Path(result.paths["provenance"]).read_text())["engines"][0]
    assert provenance["capabilities"]["pocket_constraint"] is False
    assert any(note.startswith("pocket constraint") for note in provenance["unsupported_inputs"])


def test_failed_seed_keeps_other_seeds_and_reports_missing_members(predict_config, engine_entry, monkeypatch):
    monkeypatch.setenv("FAKE_BOLTZ_FAIL_SEED", "3")
    config = predict_config(engines=[engine_entry("boltz", seeds=[3, 4])])
    _, result = _run(config)
    assert result.status == JobStatus.FAILED
    assert result.metrics["members_missing"] == 3 * 2
    assert {item["seed"] for item in result.extra["missing_members"]} == {3}
    audit = _rows(result.paths["pose_manifest"])
    assert {row["seed"] for row in audit} == {"4"}  # the independent seed was committed


# ---------------------------------------------------------------------------------------- ensemble
def test_all_engines_in_one_predict_job(predict_config, engine_entry):
    config = predict_config(engines=[engine_entry("openfold3"), engine_entry("boltz"), engine_entry("rf3")])
    _, result = _run(config)
    assert result.status == JobStatus.COMPLETED, (result.metrics, result.extra)
    rows = _rows(result.paths["usable_pose_manifest"])
    assert {row["engine"] for row in rows} == {"openfold3", "boltz", "rf3"}
    assert len({row["pose_id"] for row in rows}) == len(rows) == 3 * 3 * 2
    microstates = _rows(result.paths["microstates"])
    assert len(microstates) == 3 * 3 and all(row["execution_complete"] in {"1", "True"} for row in microstates)


# ---------------------------------------------------------------------------------------- MSA reuse
def _paired(path: Path, sequence: str, rows: list[str]) -> Path:
    lines = [">101", sequence]
    for index, row in enumerate(rows, start=1):
        lines += [f">UniRef100_P{index}\t10\t0.9", row]
    path.write_text("\n".join(lines) + "\n")
    return path


def _heteromer_request(tmp_path, predict_inputs):
    from cadd_fold.chemistry import load_microstates
    from cadd_fold.engines import ChainInput, ComplexRequest
    from cadd_fold.msa import validate_msa

    gap = "-" * len(PARTNER)
    files = {
        "a_unpaired": write_a3m(tmp_path / "a.a3m", SEQUENCE),
        "b_unpaired": write_a3m(tmp_path / "b.a3m", PARTNER),
        # Row 2 has no partner for chain B (gap-only): it must not be paired.
        "a_paired": _paired(tmp_path / "a.paired.a3m", SEQUENCE, [SEQUENCE[:-1] + "A", SEQUENCE[:-2] + "AA"]),
        "b_paired": _paired(tmp_path / "b.paired.a3m", PARTNER, [PARTNER[:-1] + "A", gap]),
    }
    chains = (
        ChainInput(("A",), SEQUENCE, files["a_unpaired"], files["a_paired"],
                   validate_msa(files["a_unpaired"], SEQUENCE), validate_msa(files["a_paired"], SEQUENCE)),
        ChainInput(("B",), PARTNER, files["b_unpaired"], files["b_paired"],
                   validate_msa(files["b_unpaired"], PARTNER), validate_msa(files["b_paired"], PARTNER)),
    )
    microstate = load_microstates(predict_inputs["ligands"])[0]
    return ComplexRequest("q00001", microstate, chains, "L", pocket=(("A", 12),))


def test_boltz_heteromer_uses_colabfold_pairing_as_csv(tmp_path, predict_inputs):
    import yaml

    from cadd_fold.engines import BoltzEngine, BoltzSettings

    engine = BoltzEngine(BoltzSettings(enabled=False), {}, {})
    inputs = engine.write_inputs([_heteromer_request(tmp_path, predict_inputs)], tmp_path / "boltz")
    document = yaml.safe_load((inputs / "q00001.yaml").read_text())
    msas = [item["protein"]["msa"] for item in document["sequences"] if "protein" in item]
    tables = []
    for path in msas:
        assert path.endswith(".csv")
        with open(path, newline="") as handle:
            tables.append(list(csv.DictReader(handle)))
    a, b = tables
    # Query (key 0) and partnered row 1 pair across chains; B's gap-only row 2 is dropped.
    assert [row["key"] for row in a if row["key"] != "-1"] == ["0", "1", "2"]
    assert [row["key"] for row in b if row["key"] != "-1"] == ["0", "1"]
    assert a[0]["sequence"] == SEQUENCE and b[0]["sequence"] == PARTNER
    # Unpaired rows follow without repeating the query.
    assert [row["sequence"] for row in b if row["key"] == "-1"] == [PARTNER[:10] + "AAA" + PARTNER[13:]]
    assert len(engine.derived_msas) == 2 and {item["paired_rows"] for item in engine.derived_msas} == {2, 3}


def test_rf3_heteromer_carries_colabfold_pairing_as_taxids(tmp_path, predict_inputs):
    from cadd_fold.engines import RF3Engine, RF3Settings
    from cadd_fold.msa import read_a3m_records

    engine = RF3Engine(RF3Settings(enabled=False), {}, {})
    path = engine.write_inputs([_heteromer_request(tmp_path, predict_inputs)], tmp_path / "rf3")
    (example,) = json.loads(path.read_text())
    proteins = [component for component in example["components"] if "seq" in component]
    a, b = (read_a3m_records(Path(component["msa_path"])) for component in proteins)

    def taxids(records):
        return [header.split("TaxID=")[1] for header, _ in records if "TaxID=" in header]

    assert a[0] == ("query", SEQUENCE) and b[0] == ("query", PARTNER)
    assert taxids(a) == ["900000001", "900000002"] and taxids(b) == ["900000001"]
    # Unpaired homologs are present without a TaxID, so RF3 keeps them unpaired.
    assert any(header == "homolog" for header, _ in b)
    assert "pocket constraint" in engine.unsupported_inputs[0]


def test_unequal_paired_rows_are_rejected(tmp_path, predict_inputs):
    from dataclasses import replace

    from cadd_fold.engines import BoltzEngine, BoltzSettings, EngineError

    request = _heteromer_request(tmp_path, predict_inputs)
    short = _paired(tmp_path / "short.paired.a3m", PARTNER, [PARTNER])
    chains = (request.chains[0], replace(request.chains[1], paired_msa=short, paired_msa_sha256=None))
    with pytest.raises(EngineError, match="different row counts"):
        BoltzEngine(BoltzSettings(enabled=False), {}, {}).write_inputs([replace(request, chains=chains)],
                                                                         tmp_path / "x")


# ---------------------------------------------------------------------------------------- assets
def test_extracted_archive_is_verified_and_repaired(tmp_path):
    from conftest import build_mols_archive

    from cadd_fold.runtime import InputChangedError, extract_verified_archive

    archive = build_mols_archive(tmp_path / "mols.tar")
    tree = extract_verified_archive(archive, "a" * 64, tmp_path / "cache")
    assert (tree / "mols" / "ALA.pkl").read_bytes() == b"fake ccd ala"
    (tree / "mols" / "ALA.pkl").write_bytes(b"truncated")
    repaired = extract_verified_archive(archive, "a" * 64, tmp_path / "cache")
    assert (repaired / "mols" / "ALA.pkl").read_bytes() == b"fake ccd ala"

    unsafe = tmp_path / "unsafe.tar"
    with tarfile.open(unsafe, "w") as handle:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 0
        handle.addfile(info)
    with pytest.raises(InputChangedError, match="unsafe"):
        extract_verified_archive(unsafe, "b" * 64, tmp_path / "cache")
    assert not (tmp_path / "cache" / "escape.txt").exists()


def test_boltz_records_when_missing_msa_disables_pairing(tmp_path, predict_inputs):
    from dataclasses import replace

    import yaml

    from cadd_fold.engines import BoltzEngine, BoltzSettings

    request = _heteromer_request(tmp_path, predict_inputs)
    chains = request.chains[0], replace(request.chains[1], unpaired_msa=None, unpaired_msa_sha256=None)
    engine = BoltzEngine(BoltzSettings(enabled=False), {}, {})
    inputs = engine.write_inputs([replace(request, chains=chains)], tmp_path / "boltz")
    document = yaml.safe_load((inputs / "q00001.yaml").read_text())
    assert document["sequences"][0]["protein"]["msa"].endswith("unpaired.a3m")
    assert document["sequences"][1]["protein"]["msa"] == "empty"
    assert "available alignments are used unpaired" in engine.unsupported_inputs[0]


def test_openfold3_stages_underscore_free_template_stems(tmp_path, predict_inputs):
    """OpenFold3 parses every template entry id as exactly ``<stem>_<chain>``.

    Staged stems therefore must not contain underscores; the normalized names
    ``template_<key>_<variant>.cif`` would break the engine's parser.
    """
    from dataclasses import replace

    from conftest import write_template
    from test_engine_conformance import _monomer_requests

    from cadd_fold.engines import OpenFold3Engine, OpenFold3Settings
    from cadd_fold.templates import TEMPLATE_VARIANTS, TemplateSpec, prepare_templates

    spec = TemplateSpec(path=write_template(tmp_path / "xtal.cif", missing=(7,), mutations={3: "W"}))
    templates = tuple(prepare_templates([spec], SEQUENCE, "A", tmp_path / "prepared", variants=TEMPLATE_VARIANTS))
    requests = [
        replace(request, chains=tuple(replace(chain, templates=templates) for chain in request.chains))
        for request in _monomer_requests(predict_inputs)
    ]
    engine = OpenFold3Engine(OpenFold3Settings(enabled=False), {}, {})
    query_json = engine.write_inputs(requests, tmp_path / "openfold3")
    assert engine.staged_templates
    for record in engine.staged_templates:
        assert "_" not in record["staged"].rsplit(".", 1)[0]
    document = json.loads(query_json.read_text())
    templated = 0
    for query in document["queries"].values():
        for chain in query["chains"]:
            if "template_cif_paths" not in chain:
                continue
            templated += 1
            paths = chain["template_cif_paths"]
            chain_ids = chain["template_cif_chain_ids"]
            assert paths and len(paths) == len(chain_ids)
            for path, chain_id in zip(paths, chain_ids):
                assert len(f"{Path(path).stem}_{chain_id}".split("_")) == 2
    assert templated


def test_openfold3_template_usage_reads_preprocessor_cache(tmp_path):
    """Selection evidence comes from the preprocessor's npz cache, not only its logs."""
    import numpy as np

    from cadd_fold.engines import OpenFold3Engine, OpenFold3Settings

    engine = OpenFold3Engine(OpenFold3Settings(enabled=False), {}, {})
    engine.template_directory = tmp_path / "out" / "engine" / "openfold3" / "inputs" / "templates"
    engine.template_directory.mkdir(parents=True)
    engine.staged_templates.append({"variant": "aligned", "staged": "abc123def4567890.cif"})
    engine.staged_templates.append({"variant": "aligned", "staged": "fedcba0987654321.cif"})
    cache = tmp_path / "out" / "engine" / "openfold3" / "template_preprocessing" / "template_cache"
    cache.mkdir(parents=True)
    np.savez(cache / "seq-one.npz", abc123def4567890_A=np.zeros(1))
    usage = engine.template_usage()
    assert usage["status"] == "incomplete" and usage["not_selected"] == ["fedcba0987654321"]
    np.savez(cache / "seq-two.npz", fedcba0987654321_A=np.zeros(1))
    (cache / "broken.npz").write_bytes(b"not a zip archive")
    usage = engine.template_usage()
    assert usage["status"] == "verified" and usage["evidence"] == "template_cache"
    engine.template_directory = tmp_path / "empty" / "inputs" / "templates"
    engine.template_directory.mkdir(parents=True)
    assert engine.template_usage()["status"] == "unverified"
