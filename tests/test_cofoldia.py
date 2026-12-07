"""fold/cofoldia end to end on the local backend: predict -> cluster -> GNINA -> cluster.

Uses the fake OpenFold3 pack, a fake GNINA executable and the real
md/cluster-complexes. Geometry is synthetic; the tests exercise orchestration,
lineage, chemistry normalization of docked poses, coverage and resume.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest
import yaml
from caddforge.core.job import JobStatus
from conftest import HERE, SEQUENCE

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture
def cofoldia_config(predict_inputs, tmp_path, monkeypatch):
    from cadd_fold.cofoldia import CofoldiaConfig

    monkeypatch.setenv("FAKE_OF3_LIGAND_CENTER", "20,-4,0")  # next to the fake backbone
    monkeypatch.setenv("FAKE_GNINA_LOG", str(tmp_path / "gnina_calls.jsonl"))
    gnina = tmp_path / "bin" / "gnina"
    gnina.parent.mkdir()
    gnina.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE / "fake_gnina.py"}" "$@"\n')
    gnina.chmod(0o755)
    root = predict_inputs["root"]
    # The fake receptors are backbone-only; md/minimize is replaced by its result contract.
    from cadd_md.minimize.workflow import MinimizeWorkflow
    from fake_minimize import fake_minimize_run

    monkeypatch.setattr(MinimizeWorkflow, "run", fake_minimize_run)
    monkeypatch.setenv("FAKE_MINIMIZE_LOG", str(tmp_path / "minimize_calls.jsonl"))

    def make(**overrides):
        values = {
            "protein_chains": [{"chain_ids": ["A"], "sequence": SEQUENCE, "unpaired_msa_path": predict_inputs["msa"]}],
            "ligands_path": predict_inputs["ligands"],
            "pocket_residues": ["A:5"],
            "engines": [
                {"engine": "openfold3", "env_pack_path": predict_inputs["pack"],
                 "checkpoint_path": predict_inputs["checkpoint"], "seeds": [3], "diffusion_samples": 2}
            ],
            "environment_cache_dir": root / "env-cache",
            "run_directory": root / "campaign",
            "registry_path": root / "registry.sqlite",
            "msa": {"on_missing": "fail"},
            "prediction": {"chunk_size": 2, "qc": {"run_posebusters": False, "workers": 1}},
            "docking": {"gnina": {"gnina_executable": str(gnina), "num_modes": 2}, "run_posebusters": False},
            "minimization": {"settings": {"residue_states": {"A:18": "HIE"}}},
            "orchestration": {"poll_interval_seconds": 0.1},
        }
        values.update(overrides)
        return CofoldiaConfig.model_validate(values)

    return make


def _run(config):
    from cadd_fold.cofoldia import CofoldiaWorkflow

    workflow = CofoldiaWorkflow(config)
    job = workflow.prepare_job()
    return job, workflow.run(job)


def test_node_local_cache_dir_keeps_submit_host_symlinks(cofoldia_config, tmp_path):
    """Compute nodes may lack the submit host's symlink target (e.g. /scratch -> /data)."""
    from cadd_fold.predict.config import PredictConfig

    target = tmp_path / "data" / "scratch"
    target.mkdir(parents=True)
    link = tmp_path / "scratch"
    link.symlink_to(target)
    cache = link / "user" / "envs"
    config = cofoldia_config(environment_cache_dir=cache)
    assert config.environment_cache_dir == cache
    predict = PredictConfig.model_validate(
        {**config.model_dump(include={"protein_chains", "ligands_path", "engines"}), "environment_cache_dir": cache}
    )
    assert predict.environment_cache_dir == cache


def test_show_config_exposes_every_field_without_site_paths(monkeypatch):
    from cadd_docking.gnina import GninaConfig
    from caddforge import plugins
    from caddforge.cli.main import app
    from typer.testing import CliRunner

    from cadd_fold.cofoldia import CofoldiaConfig, GninaSettings

    monkeypatch.setattr(plugins, "_iter_tool_entry_points", list)
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_fold.tool:CofoldiaTool")
    shown = CliRunner().invoke(app, ["show-config", "fold", "cofoldia"])
    assert shown.exit_code == 0, shown.output
    payload = yaml.safe_load(shown.output)
    assert set(payload) == set(CofoldiaConfig.model_fields)
    assert set(payload["docking"]["gnina"]) == set(GninaSettings.model_fields)
    from cadd_fold.cofoldia.config import PhaseCompute

    assert set(payload["prediction"]["engine_compute"]["openfold3"]) == set(PhaseCompute.model_fields)
    assert payload["docking"]["compute"]["slurm_cpus_per_task"] == 8
    from cadd_fold.cofoldia.config import MINIMIZE_BOUND_FIELDS, MinimizeSettings

    assert set(payload["minimization"]["settings"]) == set(MinimizeSettings.model_fields)
    assert not MINIMIZE_BOUND_FIELDS & set(payload["minimization"]["settings"])
    assert payload["minimization"]["settings"]["mode"] == "pocket_restrained"
    assert payload["minimization"]["compute"]["slurm_cpus_per_task"] == 8
    # Generated from GninaConfig: everything except BaseConfig and the bound inputs/box.
    assert "exhaustiveness" in payload["docking"]["gnina"] and "receptor_path" not in payload["docking"]["gnina"]
    assert set(GninaSettings.model_fields) < set(GninaConfig.model_fields)
    assert payload["msa"]["server_url"] is None
    assert "/mnt/" not in shown.output and "/scratch/" not in shown.output
    CofoldiaConfig.model_validate(payload)


def test_compute_validation_and_inheritance(cofoldia_config):
    with pytest.raises(ValueError, match="must request a GPU"):
        cofoldia_config(backend="slurm")
    with pytest.raises(ValueError, match="configured for CPU"):
        cofoldia_config(docking={"compute": {"sbatch_options": ["--gres=gpu:1"]}})
    config = cofoldia_config(
        backend="slurm", slurm_partition="cpu", slurm_time="01:00:00", sbatch_options=["--qos=low"],
        prediction={"compute": {"slurm_partition": "gpu", "sbatch_options": ["--gres=gpu:1"]}},
    )
    runtime = config.phase_runtime(config.prediction.compute)
    assert runtime["slurm_partition"] == "gpu" and runtime["slurm_time"] == "01:00:00"
    assert runtime["sbatch_options"] == ["--gres=gpu:1"]  # never inherited
    assert config.phase_runtime(config.docking.compute)["sbatch_options"] == []


def test_end_to_end_predict_cluster_dock_cluster(cofoldia_config, tmp_path):
    config = cofoldia_config()
    job, result = _run(config)
    assert result.status == JobStatus.COMPLETED, (result.metrics, result.extra)
    assert result.metrics["microstates_total"] == 3 and result.metrics["coverage"] == 1.0
    assert result.metrics["hypotheses_docked"] > 0 and result.metrics["hypotheses_cofolded"] > 0
    state = json.loads((job.run_directory / "cofoldia_state.json").read_text())
    # Three microstates in chunks of two ligands -> two chunks; per-chunk downstream phases.
    assert [len(chunk["microstates"]) for chunk in state["chunks"]] == [2, 1]
    assert {"predict-openfold3", "cluster1-0000", "gnina-0000", "cluster2-0000", "cluster2-0001"} <= set(state["phases"])
    hypotheses = _rows(result.paths["hypotheses"])
    out = Path(result.paths["hypotheses"]).parent
    for row in hypotheses:
        assert row["cluster_post_docking_id"].startswith("c2_")
        assert row["cluster_pre_docking_id"].startswith("c1_")
        for column in ("pose_file", "receptor_file"):
            assert (out / row[column]).is_file()
        assert row["source_record_index"] == "1"
    docked = [row for row in hypotheses if row["source"] == "gnina"]
    assert docked and all(row["parent_id"] and row["CNNscore"] for row in docked)
    checksums = json.loads((out / "manifest_checksums.json").read_text())["files"]
    assert {row["pose_file"] for row in hypotheses} <= set(checksums)
    # Docked poses carry the authoritative chemistry (same graph as cofolded poses).
    from rdkit import Chem

    for row in docked:
        molecule = next(iter(Chem.SDMolSupplier(str(out / row["pose_file"]), removeHs=False)))
        assert molecule.GetProp("microstate_id") == row["microstate_id"]
    microstates = _rows(result.paths["microstates"])
    assert {row["status"] for row in microstates} == {"completed"}
    calls = [json.loads(line) for line in (tmp_path / "gnina_calls.jsonl").read_text().splitlines()]
    assert all("--no_gpu" in call and "--autobox_ligand" in call for call in calls if "-l" in call)
    # Phase graphs are declared children of the coordinator.
    coordinator = json.loads((job.run_directory / "metadata.json").read_text())
    assert len(coordinator["metadata"]["child_job_ids"]) == len(state["phases"])


def test_minimization_of_final_hypotheses(cofoldia_config, tmp_path):
    """One md/minimize job per hypothesis, bound inputs, both coordinate sets kept."""
    job, result = _run(cofoldia_config())
    assert result.status == JobStatus.COMPLETED, (result.metrics, result.extra)
    hypotheses = _rows(result.paths["hypotheses"])
    assert hypotheses and all(row["minimization_status"] == "minimized" for row in hypotheses)
    assert result.metrics["hypotheses_minimized"] == len(hypotheses)
    assert result.metrics["hypotheses_minimization_flagged"] == len(hypotheses)
    base = Path(result.paths["hypotheses"]).parent
    checksums = json.loads((base / "manifest_checksums.json").read_text())["files"]
    for row in hypotheses:
        assert row["pose_file"] != row["minimized_pose_file"]  # the unminimized pose is kept
        assert (base / row["minimized_pose_file"]).is_file() and row["minimized_pose_file"] in checksums
        assert row["minimization_flags"] == "residual_one_four_overlaps"
        assert float(row["minimization_physical_energy_change_kj_mol"]) == pytest.approx(-50.0)
    calls = [json.loads(line) for line in (tmp_path / "minimize_calls.jsonl").read_text().splitlines()]
    assert sorted(call["pose_id"] for call in calls) == sorted(row["pose_id"] for row in hypotheses)
    assert all(call["terminal_oxt"] == "reconstruct" and call["mode"] == "pocket_restrained"
               and call["residue_states"] == {"A:18": "HIE"} and call["protein_pdb_path"] for call in calls)
    state = json.loads((job.run_directory / "cofoldia_state.json").read_text())
    assert any(name.startswith("minimize-") for name in state["phases"])


def test_failed_minimization_keeps_the_hypothesis(cofoldia_config, monkeypatch):
    monkeypatch.setenv("FAKE_MINIMIZE_FAIL", "__")  # every pose id
    _, result = _run(cofoldia_config())
    assert result.status == JobStatus.COMPLETED and result.metrics["coverage"] == 1.0
    hypotheses = _rows(result.paths["hypotheses"])
    assert hypotheses and all(row["minimization_status"] == "failed" and "injected" in row["minimization_error"]
                              and not row["minimized_pose_file"] and row["pose_file"] for row in hypotheses)
    assert result.metrics["hypotheses_minimization_failed"] == len(hypotheses)


def test_minimization_requires_explicit_histidine_states(cofoldia_config):
    with pytest.raises(ValueError, match=r"A:18"):
        cofoldia_config(minimization={})
    disabled = cofoldia_config(minimization={"enabled": False})
    _, result = _run(disabled)
    assert result.status == JobStatus.COMPLETED
    assert {row["minimization_status"] for row in _rows(result.paths["hypotheses"])} == {"not_run"}
    with pytest.raises(ValueError, match="configured for CPU"):
        cofoldia_config(minimization={"settings": {"residue_states": {"A:18": "HIE"}},
                                      "compute": {"sbatch_options": ["--gres=gpu:1"]}})


def test_failed_docking_reduces_coverage_and_resume_reuses_completed_work(cofoldia_config, monkeypatch, tmp_path):
    from cadd_fold.cofoldia import CofoldiaWorkflow, resume_inspect

    monkeypatch.setenv("FAKE_GNINA_FAIL", "1")
    config = cofoldia_config()
    job, failed = _run(config)
    assert failed.status == JobStatus.FAILED
    assert failed.metrics["coverage"] < 1.0
    assert all(item["reason"].startswith("docking") for item in failed.extra["failed_microstates"])
    assert Path(failed.paths["hypotheses"]).is_file()  # completed work is committed
    actions = {task.label: task.action for task in resume_inspect(job, config)}
    assert actions["predict-openfold3"] == "reuse completed phase"
    assert actions["gnina-0000"] == "resubmit incomplete children"
    predict_dirs = sorted(job.run_directory.glob("phases/predict-openfold3/chunk_*/results/predict/usable_pose_manifest.csv"))
    stamps = [path.stat().st_mtime_ns for path in predict_dirs]

    monkeypatch.delenv("FAKE_GNINA_FAIL")
    resumed = CofoldiaWorkflow(config).run(job)
    assert resumed.status == JobStatus.COMPLETED, (resumed.metrics, resumed.extra)
    assert resumed.metrics["coverage"] == 1.0
    assert [path.stat().st_mtime_ns for path in predict_dirs] == stamps  # predictions were reused


def test_fatal_only_microstate_is_a_scientific_outcome(cofoldia_config, monkeypatch):
    monkeypatch.setenv("FAKE_OF3_SCRAMBLE_QUERY", "q00001")  # phenol (chunk 0, first query) scrambled
    config = cofoldia_config()
    _, result = _run(config)
    assert result.status == JobStatus.COMPLETED, (result.metrics, result.extra)
    statuses = {row["microstate_id"]: row["status"] for row in _rows(result.paths["microstates"])}
    assert "no_valid_pose" in statuses.values()
    assert result.metrics["coverage"] == 1.0


def test_preparation_rejects_missing_msas(cofoldia_config):
    from cadd_fold.cofoldia import CofoldiaWorkflow

    config = cofoldia_config(protein_chains=[{"chain_ids": ["A"], "sequence": SEQUENCE}])
    with pytest.raises(ValueError, match="on_missing"):
        CofoldiaWorkflow(config).prepare_job()


def test_msa_phase_reuses_cache_without_search(cofoldia_config, tmp_path, monkeypatch):
    from conftest import build_tool_pack
    from test_colabfold_search import install_fake_database

    from cadd_fold.colabfold import ColabFoldSearchConfig, ColabFoldSearchWorkflow

    monkeypatch.setenv("FAKE_COLABFOLD_LOG", str(tmp_path / "colabfold_calls.jsonl"))
    databases = tmp_path / "databases"
    install_fake_database(databases, "uniref30", "t1", "uniref30_t1_db")
    install_fake_database(databases, "colabfold_envdb", "t1", "colabfold_envdb_t1")
    pack = build_tool_pack(tmp_path, name="colabfold_pack.tar.gz")
    msa = {"on_missing": "search", "databases_dir": databases, "colabfold_env_pack_path": pack,
           "msa_cache_dir": tmp_path / "msa-cache"}
    # Warm the cache with a standalone search of the same receptor.
    warm = ColabFoldSearchConfig.model_validate({
        "queries": [{"name": "warm", "chains": [{"chain_ids": ["A"], "sequence": SEQUENCE}]}],
        "databases_dir": databases, "colabfold_env_pack_path": pack, "msa_cache_dir": tmp_path / "msa-cache",
        "environment_cache_dir": tmp_path / "env-cache", "run_directory": tmp_path / "warm",
        "registry_path": tmp_path / "registry.sqlite",
    })
    workflow = ColabFoldSearchWorkflow(warm)
    assert workflow.run(workflow.prepare_job()).status == JobStatus.COMPLETED
    searches = (tmp_path / "colabfold_calls.jsonl").read_text().splitlines()
    assert ColabFoldSearchWorkflow(warm).uncached_alignments(tmp_path / "env-cache") == 0

    config = cofoldia_config(protein_chains=[{"chain_ids": ["A"], "sequence": SEQUENCE}], msa=msa,
                             docking={"enabled": False}, clustering_post_docking={"enabled": False})
    job, result = _run(config)
    assert result.status == JobStatus.COMPLETED, (result.metrics, result.extra)
    assert (tmp_path / "colabfold_calls.jsonl").read_text().splitlines() == searches  # no new search
    state = json.loads((job.run_directory / "cofoldia_state.json").read_text())
    assert state["phases"]["msa"]["children"][0]["config"]["backend"] == "local"
    provenance = json.loads(next(job.run_directory.glob("phases/predict-openfold3/chunk_0000/results/predict/provenance.json")).read_text())
    assert provenance["reviewed_inputs"]["msa_manifest"]["path"].endswith("msa_manifest.json")
    # Docking disabled: hypotheses are the cluster #1 representatives.
    assert all(row["source"] == "cofold" for row in _rows(result.paths["hypotheses"]))


def test_resumed_prediction_supersedes_stale_downstream_phases(cofoldia_config, monkeypatch):
    from cadd_fold.cofoldia import CofoldiaWorkflow

    monkeypatch.setenv("FAKE_OF3_SKIP_QUERY", "q00002")  # phenol (chunk 0) produces no output
    config = cofoldia_config()
    job, failed = _run(config)
    assert failed.status == JobStatus.FAILED
    assert [item["microstate_id"] for item in failed.extra["failed_microstates"]] == ["phenol"]
    monkeypatch.delenv("FAKE_OF3_SKIP_QUERY")
    resumed = CofoldiaWorkflow(config).run(job)
    assert resumed.status == JobStatus.COMPLETED, (resumed.metrics, resumed.extra)
    state = json.loads((job.run_directory / "cofoldia_state.json").read_text())
    superseded = {item["name"] for item in state["superseded"]}
    assert {"cluster1-0000", "gnina-0000", "cluster2-0000"} <= superseded
    assert "cluster1-0001" not in superseded  # chunk 1 inputs unchanged: reused
    assert state["phases"]["cluster1-0000"]["run_directory"].endswith("cluster1-0000-g2")
    hypotheses = {row["microstate_id"] for row in _rows(resumed.paths["hypotheses"])}
    assert "phenol" in hypotheses


def test_settings_are_validated_at_submission(cofoldia_config):
    from cadd_fold.cofoldia import CofoldiaWorkflow

    with pytest.raises(ValueError, match="output_format must be sdf"):
        cofoldia_config(docking={"gnina": {"output_format": "pdbqt"}})
    config = cofoldia_config(docking={"gnina": {"score_only": True, "local_only": True}})
    with pytest.raises(ValueError, match="docking.gnina is invalid"):
        CofoldiaWorkflow(config).prepare_job()


def test_phase_arrays_use_the_phase_compute_profile(cofoldia_config, monkeypatch):
    from cadd_fold.cofoldia import workflow as module

    captured = {}

    class Stop(Exception):
        pass

    def fake_submit(parent, tasks, finalizer, **kwargs):
        captured.update(finalizer=finalizer.config, tasks=[task.config for task in tasks], bulk=kwargs["bulk_options"])
        raise Stop

    monkeypatch.setattr(module, "submit_task_graph", fake_submit)
    config = cofoldia_config(
        backend="slurm", slurm_partition="cpu",
        prediction={"chunk_size": 1, "qc": {"run_posebusters": False}, "max_concurrent": 4,
                    "compute": {"slurm_partition": "gpu", "slurm_cpus_per_task": 8, "sbatch_options": ["--gres=gpu:1"]}},
    )
    workflow = module.CofoldiaWorkflow(config)
    job = workflow.prepare_job()
    with pytest.raises(Stop):
        module.CofoldiaWorkflow.run.__wrapped__(workflow, job, context=None)
    # Core submits a phase's array with the finalizer's scheduler profile.
    assert captured["finalizer"].sbatch_options == ["--gres=gpu:1"]
    assert captured["finalizer"].slurm_partition == "gpu" and captured["finalizer"].slurm_cpus_per_task == 8
    assert all(task.sbatch_options == ["--gres=gpu:1"] for task in captured["tasks"])
    assert captured["bulk"]["max_concurrent"] == 4 and len(captured["tasks"]) == 3


def test_engine_compute_overrides_and_defaults(cofoldia_config, monkeypatch):
    """Per-engine prediction profiles, unique engines and the GNINA CPU default."""
    from cadd_fold.cofoldia import workflow as module

    config = cofoldia_config()
    assert config.docking.compute.slurm_cpus_per_task == 8
    with pytest.raises(ValueError, match="unconfigured engines"):
        cofoldia_config(prediction={"engine_compute": {"boltz": {"slurm_partition": "gpu"}}})
    with pytest.raises(ValueError, match="Engine names must be unique"):
        cofoldia_config(engines=[config.engines[0].model_dump(), config.engines[0].model_dump()])
    with pytest.raises(ValueError, match="must request a GPU"):
        cofoldia_config(backend="slurm", prediction={"compute": {"sbatch_options": ["--gres=gpu:1"]},
                                                     "engine_compute": {"openfold3": {"sbatch_options": ["--mem=8G"]}}})

    captured = {}

    class Stop(Exception):
        pass

    def fake_submit(parent, tasks, finalizer, **kwargs):
        captured.update(parent=parent, finalizer=finalizer.config, tasks=[task.config for task in tasks])
        raise Stop

    monkeypatch.setattr(module, "submit_task_graph", fake_submit)
    config = cofoldia_config(
        backend="slurm", slurm_partition="cpu",
        prediction={"chunk_size": 2, "qc": {"run_posebusters": False, "workers": 1},
                    "compute": {"slurm_partition": "gpu", "slurm_time": "01:00:00", "sbatch_options": ["--gres=gpu:1"]},
                    "engine_compute": {"openfold3": {"slurm_cpus_per_task": 16,
                                                     "sbatch_options": ["--gres=gpu:1", "--mem=64G"]}}},
    )
    workflow = module.CofoldiaWorkflow(config)
    job = workflow.prepare_job()
    with pytest.raises(Stop):
        module.CofoldiaWorkflow.run.__wrapped__(workflow, job, context=None)
    # One prediction phase per engine, with the engine's merged profile.
    assert captured["parent"].metadata["cofoldia_phase"] == "predict-openfold3"
    assert Path(captured["parent"].run_directory).name == "predict-openfold3"
    finalizer = captured["finalizer"]
    assert (finalizer.slurm_partition, finalizer.slurm_time, finalizer.slurm_cpus_per_task) == ("gpu", "01:00:00", 16)
    assert finalizer.sbatch_options == ["--gres=gpu:1", "--mem=64G"]
    assert all(len(task.engines) == 1 and task.engines[0].engine == "openfold3" for task in captured["tasks"])
