"""fold/predict end to end with a fake OpenFold3 engine pack."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml
from caddforge.core.job import JobStatus
from conftest import SEQUENCE, build_engine_pack, write_a3m
from rdkit import Chem

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _run(config):
    from cadd_fold.predict import PredictWorkflow

    workflow = PredictWorkflow(config)
    job = workflow.prepare_job()
    return job, workflow.run(job)


def test_show_config_exposes_every_field(monkeypatch, tmp_path):
    from caddforge import plugins
    from caddforge.cli.main import app
    from typer.testing import CliRunner

    from cadd_fold.predict import PredictConfig

    monkeypatch.setattr(plugins, "_iter_tool_entry_points", list)
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_fold.tool:PredictTool")
    listing = CliRunner().invoke(app, ["list-tools"])
    assert listing.exit_code == 0 and "predict" in listing.output
    shown = CliRunner().invoke(app, ["show-config", "fold", "predict"])
    assert shown.exit_code == 0, shown.output
    payload = yaml.safe_load(shown.output)
    assert set(payload) == set(PredictConfig.model_fields)
    engine = payload["engines"][0]
    from cadd_fold.engines import OpenFold3Settings

    assert set(engine) == set(OpenFold3Settings.model_fields)
    assert set(payload["protein_chains"][0]) == {"chain_ids", "sequence", "unpaired_msa_path", "paired_msa_path",
                                                 "templates"}
    from cadd_fold.templates import TemplateSpec

    assert set(payload["protein_chains"][0]["templates"][0]) == set(TemplateSpec.model_fields)
    parsed = PredictConfig.model_validate(payload)
    assert parsed.engines[0].engine == "openfold3"
    assert "/mnt/" not in shown.output and "/scratch/" not in shown.output  # no site-specific paths


def test_cli_run_writes_canonical_result(monkeypatch, predict_config, tmp_path):
    from caddforge import plugins
    from caddforge.cli.main import app
    from typer.testing import CliRunner

    monkeypatch.setattr(plugins, "_iter_tool_entry_points", list)
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_fold.tool:PredictTool")
    config = predict_config()
    path = tmp_path / "predict.yaml"
    path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    executed = CliRunner().invoke(app, ["run", "fold", "predict", "--config", str(path)])
    assert executed.exit_code == 0, (executed.output, executed.exception)
    record = json.loads((config.run_directory / "results/result_record.json").read_text())
    assert record["status"] == JobStatus.COMPLETED.value
    assert Path(record["paths"]["usable_pose_manifest"]).is_file()

    from caddforge.core.execution import load_result_for_job
    from caddforge.core.job import Job

    job = Job.from_metadata_dict(json.loads((config.run_directory / "metadata.json").read_text()))
    loaded = load_result_for_job(job)
    assert loaded is not None and loaded.metrics["microstates_with_usable_pose"] == 3


def test_predicts_maps_and_classifies(monkeypatch, predict_config):
    monkeypatch.setenv("FAKE_OF3_SCRAMBLE_QUERY", "q00002")
    monkeypatch.setenv("FAKE_OF3_MIRROR_QUERY", "q00001")
    config = predict_config()
    _, result = _run(config)
    assert result.status == JobStatus.COMPLETED, result.metrics
    root = result.paths["predictions_dir"]
    assert root == config.run_directory / "results" / "predict"
    assert not list(config.run_directory.glob("cadd_fold_predict_*"))
    assert (config.run_directory / "logs" / "openfold3.stdout.log").is_file()
    rows = _rows(result.paths["pose_manifest"])
    assert len(rows) == 3 * 2
    by_ligand = {}
    for row in rows:
        by_ligand.setdefault(row["microstate_id"], set()).add(row["qc_class"])
    # Mirrored chiral ligand: coordinates contradict authoritative stereochemistry.
    assert by_ligand["alanine_like"] == {"fatal"}
    assert all("stereochemistry_contradiction" in r["qc_flags"] for r in rows if r["microstate_id"] == "alanine_like")
    # Scattered atoms break the heavy-atom graph.
    assert by_ligand["phenol"] == {"fatal"}
    assert by_ligand["acetamide_ammonium"] == {"plausible"}
    usable = _rows(result.paths["usable_pose_manifest"])
    assert {row["microstate_id"] for row in usable} == {"acetamide_ammonium"}
    assert result.metrics["microstates_without_valid_pose"] == 2
    assert result.metrics["coverage"] == 1.0

    row = usable[0]
    pose = Chem.SDMolSupplier(str(root / row["pose_file"]), removeHs=False)[0]
    assert row["source_record_index"] == "1"
    assert Chem.GetFormalCharge(pose) == 1
    assert any(atom.GetAtomicNum() == 1 for atom in pose.GetAtoms())
    authoritative = Chem.SDMolSupplier(str(root / row["authoritative_ligand_file"]))[
        int(row["authoritative_record_index"]) - 1
    ]
    assert Chem.MolToSmiles(Chem.RemoveHs(pose)) == Chem.MolToSmiles(authoritative)
    for column in ("receptor_file", "complex_file", "atom_map_file", "qc_file", "native_confidence_file"):
        assert (root / row[column]).is_file(), column
    assert row["native_ranking_metric"] == "openfold3_sample_ranking_score"
    receptor = (root / row["receptor_file"]).read_text()
    assert " LIG " not in receptor
    schema = json.loads((root / "pose_manifest.schema.json").read_text())
    assert schema["version"] == 1

    inputs = root / "engine/openfold3/inputs"
    query = json.loads((inputs / "query.json").read_text())["queries"]["q00003"]
    protein, ligand = query["chains"]
    assert protein["main_msa_file_paths"].endswith("colabfold_main.a3m")
    assert ligand["smiles"] == "CC(=O)NCC[NH3+]"
    assert query["pocket_constraint"]["pocket_residues"] == [["A", 12], ["A", 15]]
    assert yaml.safe_load((inputs / "runner.yml").read_text())["experiment_settings"]["seeds"] == [3]
    environment = json.loads((root / "engine/openfold3/outputs/environment.json").read_text())
    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["https_proxy"] == "http://127.0.0.1:9"
    assert Path(environment["OPENFOLD_CACHE"]).name == "openfold_cache"
    provenance = json.loads(result.paths["provenance"].read_text())
    assert provenance["engines"][0]["version"] == "0.5.1"
    assert len(provenance["engines"][0]["environment"]["sha256"]) == 64


def test_missing_engine_output_fails_with_committed_partial_results(monkeypatch, predict_config):
    monkeypatch.setenv("FAKE_OF3_SKIP_QUERY", "q00002")
    _, result = _run(predict_config())
    assert result.status == JobStatus.FAILED
    assert result.extra["failed_microstates"] == ["phenol"]
    assert result.metrics["coverage"] == pytest.approx(2 / 3)
    states = {row["microstate_id"]: row["status"] for row in _rows(result.paths["microstates"])}
    assert states == {"alanine_like": "usable", "phenol": "no_output", "acetamide_ammonium": "usable"}
    assert len(_rows(result.paths["usable_pose_manifest"])) == 4


def test_nonzero_engine_exit_fails(monkeypatch, predict_config):
    monkeypatch.setenv("FAKE_OF3_EXIT_CODE", "3")
    _, result = _run(predict_config())
    assert result.status == JobStatus.FAILED
    assert result.extra["engine_returncodes"] == {"openfold3": 3}


def test_unsupported_engine_version_fails(predict_config, predict_inputs):
    pack = build_engine_pack(predict_inputs["root"], version="0.4.5", name="old.tar.gz")
    config = predict_config()
    config.engines[0].env_pack_path = pack
    _, result = _run(config)
    assert result.status == JobStatus.FAILED
    assert "supported" in result.metrics["error"]


def test_posebusters_runs_on_mapped_pose(monkeypatch, predict_config):
    monkeypatch.setenv("FAKE_OF3_SKIP_QUERY", "q00001,q00002")
    config = predict_config(qc={"run_posebusters": True, "workers": 1})
    _, result = _run(config)
    qc_rows = [json.loads((result.paths["predictions_dir"] / r["qc_file"]).read_text()) for r in _rows(result.paths["pose_manifest"])]
    assert qc_rows and all(q["checks"].get("mol_pred_loaded") is True for q in qc_rows)
    assert all(q["qc_class"] in {"plausible", "repairable"} for q in qc_rows)


def test_preflight_errors_are_actionable(predict_config, predict_inputs, tmp_path):
    from cadd_fold.predict import PredictWorkflow

    Path(f"{predict_inputs['pack']}.sha256").unlink()
    with pytest.raises(Exception, match="caddforge pack-env"):
        PredictWorkflow(predict_config()).prepare_job()
    wrong = write_a3m(tmp_path / "other.a3m", sequence=SEQUENCE[::-1])
    config = predict_config(
        protein_chains=[{"chain_ids": ["A"], "sequence": SEQUENCE, "unpaired_msa_path": wrong}]
    )
    with pytest.raises(ValueError, match="does not match"):
        PredictWorkflow(config).preflight()
    config = predict_config(protein_chains=[{"chain_ids": ["A"], "sequence": SEQUENCE}])
    with pytest.raises(ValueError, match="single_sequence"):
        PredictWorkflow(config).preflight()


def test_single_sequence_mode_is_explicit(predict_config):
    config = predict_config(
        protein_chains=[{"chain_ids": ["A"], "sequence": SEQUENCE}], msa={"on_missing": "single_sequence"}
    )
    _, result = _run(config)
    assert result.status == JobStatus.COMPLETED
    query = json.loads((result.paths["predictions_dir"] / "engine/openfold3/inputs/query.json").read_text())
    assert all(q["use_msas"] is False for q in query["queries"].values())
    assert json.loads(result.paths["provenance"].read_text())["msa_policy"] == "single_sequence"


def test_config_validation():
    from cadd_fold.predict import PredictConfig

    base = {
        "protein_chains": [{"chain_ids": ["A"], "sequence": SEQUENCE}],
        "ligands_path": "x.sdf",
        "engines": [{"env_pack_path": "p.tar.gz", "checkpoint_path": "c.pt"}],
    }
    with pytest.raises(ValueError, match="outside"):
        PredictConfig.model_validate({**base, "pocket_residues": ["A:999"]})
    with pytest.raises(ValueError, match="undeclared chain"):
        PredictConfig.model_validate({**base, "pocket_residues": ["B:1"]})
    with pytest.raises(ValueError, match="paired_msa_path"):
        PredictConfig.model_validate(
            {**base, "protein_chains": [{"chain_ids": ["A"], "sequence": SEQUENCE, "paired_msa_path": "p.a3m"}]}
        )
    config = PredictConfig.model_validate(
        {**base, "protein_chains": [{"chain_ids": ["L", "Z"], "sequence": SEQUENCE}]}
    )
    assert config.ligand_chain_id() == "Y"


def test_parallel_pose_qc_matches_serial(predict_config, tmp_path):
    """Spawned QC workers produce the same manifest rows and order as serial QC."""
    serial = _rows(_run(predict_config(run_directory=tmp_path / "serial"))[1].paths["pose_manifest"])
    config = predict_config(run_directory=tmp_path / "parallel", qc={"run_posebusters": False, "workers": 3})
    parallel = _rows(_run(config)[1].paths["pose_manifest"])
    assert len(serial) == 6
    assert [row["pose_id"] for row in parallel] == [row["pose_id"] for row in serial]
    ignored = {"engine_version"}
    assert [{k: v for k, v in row.items() if k not in ignored} for row in parallel] == [
        {k: v for k, v in row.items() if k not in ignored} for row in serial
    ]


def test_one_failing_pose_keeps_the_manifest(monkeypatch, predict_config):
    import cadd_fold.predict.workflow as module

    original = module.map_prediction

    def flaky(microstate, elements, coordinates, **evidence):
        if microstate.microstate_id == "phenol":
            raise RuntimeError("boom")
        return original(microstate, elements, coordinates, **evidence)

    monkeypatch.setattr(module, "map_prediction", flaky)
    _, result = _run(predict_config())
    rows = _rows(result.paths["pose_manifest"])
    assert len(rows) == 6
    phenol = [row for row in rows if row["microstate_id"] == "phenol"]
    # An infrastructure error is an execution failure, not a scientific rejection.
    assert all(row["qc_class"] == "not_assessed" and row["execution_error"].startswith("mapping:") for row in phenol)
    assert result.status == JobStatus.FAILED
    assert result.metrics["coverage"] == pytest.approx(2 / 3)
    assert {r["microstate_id"] for r in _rows(result.paths["usable_pose_manifest"])} == {
        "alanine_like",
        "acetamide_ammonium",
    }


@pytest.mark.parametrize("target", ["write_receptor_pdb", "classify", "copy_verified"])
def test_infrastructure_errors_reduce_coverage(monkeypatch, predict_config, target):
    import cadd_fold.predict.workflow as module

    original = getattr(module, target)

    def failing(*args, **kwargs):
        rendered = " ".join(str(value) for value in [*args, *kwargs.values()])
        if "phenol" in rendered:
            raise OSError("injected")
        return original(*args, **kwargs)

    monkeypatch.setattr(module, target, failing)
    _, result = _run(predict_config(qc={"run_posebusters": target == "classify", "workers": 1}))
    states = {row["microstate_id"]: row for row in _rows(result.paths["microstates"])}
    assert states["phenol"]["execution_complete"] == "0"
    assert result.status == JobStatus.FAILED
    assert "phenol" in result.extra["failed_microstates"]
    reasons = {m["reason"] for m in result.extra["missing_members"]}
    assert all("injected" in reason for reason in reasons)
    assert len(_rows(result.paths["usable_pose_manifest"])) == 4


def test_missing_samples_are_not_full_coverage(monkeypatch, predict_config):
    monkeypatch.setenv("FAKE_OF3_SAMPLES_WRITTEN", "1")
    engine = {"diffusion_samples": 5}
    config = predict_config()
    config.engines[0].diffusion_samples = engine["diffusion_samples"]
    _, result = _run(config)
    assert result.status == JobStatus.FAILED
    assert result.metrics["coverage"] == 0.0
    assert result.metrics["members_missing"] == 3 * 4
    assert {(m["microstate_id"], m["sample"]) for m in result.extra["missing_members"]} == {
        (mid, sample) for mid in ("alanine_like", "phenol", "acetamide_ammonium") for sample in (2, 3, 4, 5)
    }
    assert _rows(result.paths["usable_pose_manifest"]) == []
    assert len(_rows(result.paths["pose_manifest"])) == 3

    config = predict_config(allow_partial_ensemble=True, run_directory=config.run_directory.parent / "run-partial")
    config.engines[0].diffusion_samples = 5
    _, accepted = _run(config)
    assert accepted.status == JobStatus.COMPLETED
    assert accepted.metrics["members_missing"] == 12
    assert len(_rows(accepted.paths["usable_pose_manifest"])) == 3


def test_partial_msas_are_kept_per_chain(predict_config, predict_inputs):
    other = "GSHMSEQKLISEEDLNSAVDHHHHHH"
    config = predict_config(
        protein_chains=[
            {"chain_ids": ["A"], "sequence": SEQUENCE, "unpaired_msa_path": predict_inputs["msa"]},
            {"chain_ids": ["B"], "sequence": other},
        ],
        msa={"on_missing": "single_sequence"},
    )
    _, result = _run(config)
    assert result.status == JobStatus.COMPLETED, result.metrics
    query = json.loads((result.paths["predictions_dir"] / "engine/openfold3/inputs/query.json").read_text())
    chains = query["queries"]["q00001"]["chains"]
    assert query["queries"]["q00001"]["use_msas"] is True
    assert "main_msa_file_paths" in chains[0] and "main_msa_file_paths" not in chains[1]


def test_checkpoint_sidecar_mismatch_fails(predict_config, predict_inputs):
    Path(f"{predict_inputs['checkpoint']}.sha256").write_text("0" * 64 + "  of3-ob-test.pt\n")
    _, result = _run(predict_config())
    assert result.status == JobStatus.FAILED
    assert "does not match its reviewed digest" in result.metrics["error"]


def _write_msa_manifest(root: Path, alignment: Path, sequence: str = SEQUENCE) -> Path:
    """Write a minimal ``fold/colabfold-search`` manifest for one alignment."""
    import hashlib

    manifest = {
        "kind": "cadd_fold.msa_manifest",
        "schema_version": 1,
        "queries": [
            {
                "name": "receptor",
                "chains": [
                    {
                        "sequence": sequence,
                        "unpaired_msa": alignment.name,
                        "unpaired_msa_sha256": hashlib.sha256(alignment.read_bytes()).hexdigest(),
                    }
                ],
            }
        ],
    }
    path = root / "msa_manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def test_manifest_alignments_survive_a_rebuilt_worker_config(predict_config, predict_inputs):
    """A config rebuilt from its persisted spec must still predict with its alignments.

    Cofoldia records the original child config and rebuilds every worker config
    from it, so an alignment resolved only in memory at submission never reaches
    inference. That silently produced MSA-free receptors, with no failure and no
    engine error, so the alignment has to be recovered where it is consumed.
    """
    from cadd_fold.predict import PredictConfig, PredictWorkflow

    manifest = _write_msa_manifest(predict_inputs["root"], predict_inputs["msa"])
    config = predict_config(
        protein_chains=[{"chain_ids": ["A"], "sequence": SEQUENCE}], msa_manifest_path=manifest
    )
    job = PredictWorkflow(config).prepare_job()
    rebuilt = PredictConfig.model_validate_json((Path(job.run_directory) / "config.json").read_text())
    assert rebuilt.protein_chains[0].unpaired_msa_path is None  # exactly what Cofoldia replays

    result = PredictWorkflow(rebuilt).run(job)
    assert result.status == JobStatus.COMPLETED, result.metrics
    queries = json.loads(
        (result.paths["predictions_dir"] / "engine/openfold3/inputs/query.json").read_text()
    )["queries"]
    assert queries
    for query in queries.values():
        assert query["use_msas"] is True
        assert "/unpaired/" in query["chains"][0]["main_msa_file_paths"]
    provenance = json.loads(result.paths["provenance"].read_text())
    assert provenance["msa_chains"]["A"]["unpaired_msa"] == str(predict_inputs["msa"])
    assert [item["source"] for item in provenance["engines"][0]["staged_msas"]] == [str(predict_inputs["msa"])]


def test_worker_refuses_to_predict_without_a_required_alignment(predict_config, predict_inputs):
    """``msa.on_missing: fail`` binds the worker, not only submission."""
    from cadd_fold.predict import PredictConfig, PredictWorkflow

    manifest = _write_msa_manifest(predict_inputs["root"], predict_inputs["msa"])
    config = predict_config(
        protein_chains=[{"chain_ids": ["A"], "sequence": SEQUENCE}], msa_manifest_path=manifest
    )
    job = PredictWorkflow(config).prepare_job()
    assert job.metadata["reviewed_inputs"]["msas"]
    # The reviewed record keeps its alignment; the replayed config loses the manifest.
    stripped = PredictConfig.model_validate(
        {**config.model_dump(mode="json"), "msa_manifest_path": None}
    )
    result = PredictWorkflow(stripped).run(job)
    assert result.status == JobStatus.FAILED
    assert "MSA manifest configuration differs from the reviewed record" in result.metrics["error"]


def test_runner_overrides_cannot_change_owned_settings():
    from cadd_fold.engines import OpenFold3Settings

    with pytest.raises(ValueError, match="experiment_settings.seeds"):
        OpenFold3Settings(
            env_pack_path="p.tar.gz",
            checkpoint_path="c.pt",
            runner_overrides={"experiment_settings": {"seeds": [1]}},
        )
    settings = OpenFold3Settings(
        env_pack_path="p.tar.gz", checkpoint_path="c.pt", runner_overrides={"pl_trainer_args": {"devices": 1}}
    )
    assert settings.env_pack_path.is_absolute()


def test_staged_alignments_keep_their_own_bytes(tmp_path, predict_inputs):
    """Identical sequences with different alignments never share a staged file."""
    import hashlib

    from cadd_fold.chemistry import load_microstates
    from cadd_fold.engines import (
        ChainInput,
        ComplexRequest,
        OpenFold3Engine,
        OpenFold3Settings,
    )

    first, second = tmp_path / "first.a3m", tmp_path / "second.a3m"
    first.write_text(f">101\n{SEQUENCE}\n>homolog\n{SEQUENCE[:10]}AAA{SEQUENCE[13:]}\n")
    second.write_text(f">101\n{SEQUENCE}\n>other\n{SEQUENCE[:-3]}AAA\n")
    paired_a, paired_b = tmp_path / "pa.a3m", tmp_path / "pb.a3m"
    paired_a.write_text(f">101\n{SEQUENCE}\n>pa\n{SEQUENCE}\n")
    paired_b.write_text(f">101\n{SEQUENCE}\n>pb\n{SEQUENCE[:-1]}A\n")
    digest = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (first, second, paired_a, paired_b)}
    chains = (
        ChainInput(("A",), SEQUENCE, first, paired_a, digest[first], digest[paired_a]),
        ChainInput(("B",), SEQUENCE, second, paired_b, digest[second], digest[paired_b]),
    )
    microstate = load_microstates(predict_inputs["ligands"])[0]
    settings = OpenFold3Settings(env_pack_path=predict_inputs["pack"], checkpoint_path=predict_inputs["checkpoint"])
    engine = OpenFold3Engine(settings, {"checkpoint": predict_inputs["checkpoint"]}, {"checkpoint": "0" * 64})
    query_json = engine.write_inputs([ComplexRequest("q1", microstate, chains, "L")], tmp_path / "inputs")
    entries = json.loads(query_json.read_text())["queries"]["q1"]["chains"][:2]
    for entry, unpaired, paired in ((entries[0], first, paired_a), (entries[1], second, paired_b)):
        assert Path(entry["main_msa_file_paths"]).read_text() == unpaired.read_text()
        assert Path(entry["paired_msa_file_paths"]).read_text() == paired.read_text()
        assert "/unpaired/" in entry["main_msa_file_paths"] and "/paired/" in entry["paired_msa_file_paths"]
    assert len({entry["main_msa_file_paths"] for entry in entries}) == 2
    staged = {item["source_sha256"] for item in engine.provenance()["staged_msas"]}
    assert staged == set(digest.values())


def test_identical_sequence_entries_and_long_chain_ids_are_rejected():
    from cadd_fold.predict import PredictConfig

    base = {"ligands_path": "x.sdf", "engines": [{"env_pack_path": "p.tar.gz", "checkpoint_path": "c.pt"}]}
    with pytest.raises(ValueError, match="identical sequences"):
        PredictConfig.model_validate(
            {**base, "protein_chains": [
                {"chain_ids": ["A"], "sequence": SEQUENCE},
                {"chain_ids": ["B"], "sequence": SEQUENCE},
            ]}
        )
    with pytest.raises(ValueError, match="one-character chain ids"):
        PredictConfig.model_validate({**base, "protein_chains": [{"chain_ids": ["ABCD"], "sequence": SEQUENCE}]})


def _publish_with_damage(monkeypatch, damaged_attempts: set[int]):
    import cadd_fold.predict.workflow as module

    calls = {"n": 0}
    original = module.publish_closed_tree

    def damaging(source, destination):
        calls["n"] += 1
        report = original(source, destination)
        if calls["n"] in damaged_attempts:
            victim = next(Path(destination).glob("poses/**/ligand.sdf"))
            victim.write_text("corrupted\n")
        return report

    monkeypatch.setattr(module, "publish_closed_tree", damaging)
    return calls


def test_publication_recovers_and_verifies_checksums(monkeypatch, predict_config):
    calls = _publish_with_damage(monkeypatch, {1})
    _, result = _run(predict_config())
    assert calls["n"] == 2
    assert result.status == JobStatus.COMPLETED
    root = result.paths["predictions_dir"]
    checksums = json.loads(result.paths["manifest_checksums"].read_text())["files"]
    import hashlib

    for row in _rows(result.paths["usable_pose_manifest"]):
        for column in ("pose_file", "receptor_file", "complex_file", "atom_map_file"):
            data = (root / row[column]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == checksums[row[column]]


def test_unresolved_publication_exposes_no_manifest(monkeypatch, predict_config):
    _publish_with_damage(monkeypatch, {1, 2})
    config = predict_config()
    _, result = _run(config)
    assert result.status == JobStatus.FAILED
    assert "publication_error" in result.extra and result.extra["retained_scratch"]
    published = config.run_directory / "results" / "predict"
    assert not any((published / name).exists() for name in ("pose_manifest.csv", "usable_pose_manifest.csv"))
    assert "usable_pose_manifest" not in result.paths


def test_changed_pack_after_review_is_rejected(predict_config, predict_inputs):
    from cadd_fold.predict import PredictWorkflow

    config = predict_config()
    workflow = PredictWorkflow(config)
    job = workflow.prepare_job()
    replacement = build_engine_pack(predict_inputs["root"] / "replacement", name="of3.tar.gz", marker="replaced")
    replacement.replace(predict_inputs["pack"])
    Path(f"{replacement}.sha256").replace(Path(f"{predict_inputs['pack']}.sha256"))
    result = workflow.run(job)
    assert result.status == JobStatus.FAILED
    assert "changed after review" in result.metrics["error"]


def test_changed_ligands_after_review_are_rejected(predict_config, predict_inputs):
    from cadd_fold.predict import PredictWorkflow

    workflow = PredictWorkflow(predict_config())
    job = workflow.prepare_job()
    with predict_inputs["ligands"].open("a") as handle:
        handle.write("\n")
    result = workflow.run(job)
    assert result.status == JobStatus.FAILED
    assert "changed after review" in result.metrics["error"]


def test_engine_reads_the_verified_staged_checkpoint(predict_config, predict_inputs):
    import hashlib

    config = predict_config()
    _, result = _run(config)
    invocation = json.loads((result.paths["predictions_dir"] / "engine/openfold3/outputs/invocation.json").read_text())
    staged = Path(invocation["checkpoint"])
    digest = hashlib.sha256(predict_inputs["checkpoint"].read_bytes()).hexdigest()
    assert staged != predict_inputs["checkpoint"]
    assert staged.is_relative_to(config.engine_env_cache_dir / "files")
    assert hashlib.sha256(staged.read_bytes()).hexdigest() == digest
    provenance = json.loads(result.paths["provenance"].read_text())
    engine = provenance["engines"][0]
    assert engine["checkpoint_sha256"] == digest
    assert provenance["reviewed_inputs"]["ligands"]["sha256"] == hashlib.sha256(
        predict_inputs["ligands"].read_bytes()
    ).hexdigest()
    assert engine["staged_msas"][0]["source_sha256"] == hashlib.sha256(predict_inputs["msa"].read_bytes()).hexdigest()


def test_pipeline_ports_bind_top_level_fields_only():
    from cadd_fold.predict import PredictConfig
    from cadd_fold.tool import PredictTool

    fields = {port.config_field for port in PredictTool.input_ports}
    assert fields == {"ligands_path", "msa_manifest_path"}
    assert fields <= set(PredictConfig.model_fields)


def test_engine_environment_drops_worker_activation_variables(monkeypatch, tmp_path):
    import sys

    from caddforge.core.env_cache import PackedEnvironment
    from caddforge.core.runtime_context import RuntimeContext

    from cadd_fold.predict.workflow import PredictWorkflow

    monkeypatch.setenv("RDBASE", f"{sys.prefix}/share/RDKit")
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    monkeypatch.setenv("UNRELATED", "/data/value")
    environment = PackedEnvironment(tmp_path / "p.tar.gz", "0" * 64, "key", tmp_path / "root")
    context = RuntimeContext(tmp_path, tmp_path, tmp_path / "o", tmp_path / "e", tmp_path, cpus_per_task=4)
    env = PredictWorkflow._engine_environment(environment, {"OPENFOLD_CACHE": "/c"}, context)
    assert "RDBASE" not in env and "PYTHONPATH" not in env
    assert env["UNRELATED"] == "/data/value"
    assert env["PYTHONNOUSERSITE"] == "1" and env["OMP_NUM_THREADS"] == "4"
    assert env["PATH"].startswith(str(tmp_path / "root" / "bin"))


@pytest.mark.parametrize("phase", ["data", "verification", "commit"])
def test_publication_permission_error_retains_scratch(monkeypatch, predict_config, phase):
    """A filesystem error anywhere in publication fails the job and keeps scratch."""
    import cadd_fold.predict.workflow as module

    config = predict_config()
    published = (config.run_directory / "results" / "predict").resolve()
    if phase == "data":
        def denied(source, destination):
            raise PermissionError(13, "Permission denied", str(destination))

        monkeypatch.setattr(module, "publish_closed_tree", denied)
    elif phase == "verification":
        original = module.file_sha256

        def denied_on_published(path):
            if Path(path).resolve().is_relative_to(published):
                raise PermissionError(13, "Permission denied", str(path))
            return original(path)

        monkeypatch.setattr(module, "file_sha256", denied_on_published)
    else:
        original_copy = module.copy_verified

        def denied_on_manifest(source, destination, *args, **kwargs):
            if Path(destination).name == "provenance.json":
                raise PermissionError(13, "Permission denied", str(destination))
            return original_copy(source, destination, *args, **kwargs)

        monkeypatch.setattr(module, "copy_verified", denied_on_manifest)

    _, result = _run(config)
    assert result.status == JobStatus.FAILED
    assert "PermissionError" in result.extra["publication_error"]
    assert str(published) in result.extra["publication_error"]
    scratch = Path(result.extra["retained_scratch"])
    assert scratch.is_dir() and any(scratch.rglob("ligand.sdf"))
    published = config.run_directory / "results" / "predict"
    for name in ("pose_manifest.csv", "usable_pose_manifest.csv", "manifest_checksums.json"):
        assert not (published / name).exists()
    assert "usable_pose_manifest" not in result.paths


def test_damaged_cached_checkpoint_is_restaged(tmp_path, caplog):
    import hashlib

    from cadd_fold.runtime import stage_verified_file

    source = tmp_path / "weights.pt"
    source.write_bytes(b"model parameters v1")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    cache = tmp_path / "cache"
    staged = stage_verified_file(source, digest, cache)
    assert staged.read_bytes() == source.read_bytes()
    # Same size, different bytes: a size or marker check would accept it.
    staged.write_bytes(b"model parameters XX")
    with caplog.at_level("WARNING", logger="cadd_fold.runtime"):
        restaged = stage_verified_file(source, digest, cache)
    assert restaged == staged
    assert hashlib.sha256(restaged.read_bytes()).hexdigest() == digest
    assert "does not match its digest" in caplog.text
    assert not list(cache.rglob(".*.tmp"))


def test_damaged_cache_and_changed_source_fail(tmp_path):
    import hashlib

    from cadd_fold.runtime import InputChangedError, stage_verified_file

    source = tmp_path / "weights.pt"
    source.write_bytes(b"model parameters v1")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    staged = stage_verified_file(source, digest, tmp_path / "cache")
    staged.write_bytes(b"damaged")
    source.write_bytes(b"model parameters v2")
    with pytest.raises(InputChangedError, match="reviewed digest"):
        stage_verified_file(source, digest, tmp_path / "cache")


def test_predict_restages_damaged_cached_checkpoint(predict_config, predict_inputs):
    import hashlib

    config = predict_config()
    _, first = _run(config)
    assert first.status == JobStatus.COMPLETED
    digest = hashlib.sha256(predict_inputs["checkpoint"].read_bytes()).hexdigest()
    cached = next((config.engine_env_cache_dir / "files" / digest).iterdir())
    cached.write_bytes(b"X" * cached.stat().st_size)
    _, second = _run(predict_config(run_directory=predict_inputs["root"] / "run2"))
    assert second.status == JobStatus.COMPLETED
    invocation = json.loads(
        (second.paths["predictions_dir"] / "engine/openfold3/outputs/invocation.json").read_text()
    )
    assert hashlib.sha256(Path(invocation["checkpoint"]).read_bytes()).hexdigest() == digest
