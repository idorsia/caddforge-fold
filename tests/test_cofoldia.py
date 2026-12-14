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
    from cadd_md.ligand_parameters import LigandParametersWorkflow
    from cadd_md.minimize.workflow import MinimizeWorkflow
    from fake_minimize import fake_ligand_parameters_run, fake_minimize_run

    monkeypatch.setattr(MinimizeWorkflow, "run", fake_minimize_run)
    monkeypatch.setattr(LigandParametersWorkflow, "run", fake_ligand_parameters_run)
    monkeypatch.setenv("FAKE_MINIMIZE_LOG", str(tmp_path / "minimize_calls.jsonl"))
    monkeypatch.setenv("FAKE_LIGAND_PARAMETERS_LOG", str(tmp_path / "ligand_parameter_calls.jsonl"))

    def make(**overrides):
        values = {
            "protein_chains": [{"chain_ids": ["A"], "sequence": SEQUENCE, "unpaired_msa_path": predict_inputs["msa"]}],
            "ligands_path": predict_inputs["ligands"],
            "pocket_residues": ["A:5"],
            "engines": [
                {"engine": "openfold3", "env_pack_path": predict_inputs["pack"],
                 "checkpoint_path": predict_inputs["checkpoint"], "seeds": [3], "diffusion_samples": 2}
            ],
            "engine_env_cache_dir": root / "env-cache",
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
    config = cofoldia_config(engine_env_cache_dir=cache)
    assert config.engine_env_cache_dir == cache
    predict = PredictConfig.model_validate(
        {**config.model_dump(include={"protein_chains", "ligands_path"}),
         "engines": [engine.model_dump() for engine in config.engines.enabled()], "engine_env_cache_dir": cache}
    )
    assert predict.engine_env_cache_dir == cache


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
    from cadd_fold.cofoldia.config import ClusterSettings

    cluster3 = payload["clustering_post_minimization"]
    # The optional phases are preset-governed in the example; `standard` turns them on.
    assert cluster3["enabled"] is None and set(cluster3["settings"]) == set(ClusterSettings.model_fields)
    assert CofoldiaConfig.model_validate(payload).clustering_post_minimization.enabled is True
    assert [rule["column"] for rule in cluster3["settings"]["representative"]["prefer"]] == [
        "minimization_status", "source", "qc_class"]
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
    predict_dirs = sorted(job.run_directory.glob("phases/predict-openfold3/group_*/results/predict/usable_pose_manifest.csv"))
    assert predict_dirs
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


def test_preparation_rejects_unusable_templates(cofoldia_config, predict_inputs):
    from conftest import write_template

    from cadd_fold.cofoldia import CofoldiaWorkflow

    unrelated = write_template(predict_inputs["root"] / "unrelated.cif", "GSHMKVLAAGIVGLPNVGKSTLFNALT" * 2)
    for path, message in ((unrelated, "identity"), (predict_inputs["root"] / "absent.cif", "not found")):
        config = cofoldia_config(protein_chains=[{"chain_ids": ["A"], "sequence": SEQUENCE,
                                                  "unpaired_msa_path": str(predict_inputs["msa"]),
                                                  "templates": [{"path": str(path)}]}])
        with pytest.raises(ValueError, match=message):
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
        "engine_env_cache_dir": tmp_path / "env-cache", "run_directory": tmp_path / "warm",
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
    provenance = json.loads(next(job.run_directory.glob("phases/predict-openfold3/group_0000/results/predict/provenance.json")).read_text())
    assert provenance["reviewed_inputs"]["msa_manifest"]["path"].endswith("msa_manifest.json")
    # The reviewed alignment must reach the engine, not just the provenance record.
    assert provenance["msa_chains"]["A"]["unpaired_msa"] in provenance["reviewed_inputs"]["msas"]
    assert provenance["engines"][0]["staged_msas"]
    queries = json.loads(next(job.run_directory.glob(
        "phases/predict-openfold3/group_0000/results/predict/engine/openfold3/inputs/query.json"
    )).read_text())["queries"]
    assert queries and all(query["use_msas"] is True for query in queries.values())
    assert all("main_msa_file_paths" in query["chains"][0] for query in queries.values())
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
        captured.update(
            finalizer=finalizer.config, tasks=[task.config for task in tasks],
            bulk=kwargs["bulk_options"], worker=kwargs["bulk_config"],
        )
        raise Stop

    monkeypatch.setattr(module, "submit_task_graph", fake_submit)
    config = cofoldia_config(
        backend="slurm", slurm_partition="cpu",
        prediction={"gpus_per_engine": 3, "chunk_size": 1, "qc": {"run_posebusters": False}, "max_concurrent": 4,
                    "compute": {"slurm_partition": "gpu", "slurm_cpus_per_task": 8, "sbatch_options": ["--gres=gpu:1"]}},
    )
    workflow = module.CofoldiaWorkflow(config)
    job = workflow.prepare_job()
    with pytest.raises(Stop):
        module.CofoldiaWorkflow.run.__wrapped__(workflow, job, context=None)
    assert captured["finalizer"].sbatch_options == []
    assert captured["finalizer"].slurm_partition == "cpu" and captured["finalizer"].slurm_cpus_per_task == 1
    assert captured["worker"].slurm_partition == "gpu"
    assert captured["worker"].slurm_cpus_per_task == 8
    assert captured["worker"].sbatch_options == ["--gres=gpu:1"]
    assert all(task.sbatch_options == ["--gres=gpu:1"] for task in captured["tasks"])
    assert captured["bulk"]["max_concurrent"] == 4 and len(captured["tasks"]) == 3


def test_engine_compute_overrides_and_defaults(cofoldia_config, monkeypatch):
    """Per-engine prediction profiles, unique engines and the GNINA CPU default."""
    from cadd_fold.cofoldia import workflow as module

    config = cofoldia_config()
    assert config.docking.compute.slurm_cpus_per_task == 8
    with pytest.raises(ValueError, match="unknown engines"):
        cofoldia_config(prediction={"engine_compute": {"nope": {"slurm_partition": "gpu"}}})
    with pytest.raises(ValueError, match="listed twice"):
        cofoldia_config(engines=[config.engines.openfold3.model_dump(), config.engines.openfold3.model_dump()])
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
                    "collector_compute": {"slurm_partition": "short", "slurm_cpus_per_task": 2},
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
    assert (finalizer.slurm_partition, finalizer.slurm_time, finalizer.slurm_cpus_per_task) == ("short", "01:00:00", 2)
    assert finalizer.sbatch_options == []
    assert all(task.sbatch_options == ["--gres=gpu:1", "--mem=64G"] for task in captured["tasks"])
    assert all(len(task.engines) == 1 and task.engines[0].engine == "openfold3" for task in captured["tasks"])


# ------------------------------------------------------------------------------------- multi-engine ensemble
@pytest.fixture
def ensemble_engines(engine_entry):
    """Mapping-form engines block with every registered engine configured."""
    return {engine: {key: value for key, value in engine_entry(engine).items() if key != "engine"}
            for engine in ("openfold3", "boltz", "rf3")}


def test_every_engine_is_enabled_by_default(cofoldia_config, ensemble_engines):
    config = cofoldia_config(engines=ensemble_engines)
    assert [engine.engine for engine in config.engines.enabled()] == ["openfold3", "boltz", "rf3"]
    # An omitted engine is enabled by default, so its paths are required ...
    partial = {name: value for name, value in ensemble_engines.items() if name != "rf3"}
    with pytest.raises(ValueError, match=r"engine rf3: env_pack_path is required.*enabled: false"):
        cofoldia_config(engines=partial)
    # ... unless it is explicitly opted out.
    opted_out = cofoldia_config(engines={**partial, "rf3": {"enabled": False}})
    assert [engine.engine for engine in opted_out.engines.enabled()] == ["openfold3", "boltz"]
    with pytest.raises(ValueError, match="At least one engine"):
        cofoldia_config(engines={name: {"enabled": False} for name in ensemble_engines})
    # The earlier list form runs exactly the listed engines (persisted campaigns keep their meaning).
    legacy = cofoldia_config()
    assert [engine.engine for engine in legacy.engines.enabled()] == ["openfold3"]


def test_gpus_per_engine_sets_parallel_prediction_jobs(cofoldia_config, ensemble_engines, monkeypatch):
    from cadd_fold.cofoldia import workflow as module

    class Stop(Exception):
        pass

    def plan(gpus: int):
        submitted = []

        def fake_submit(parent, tasks, finalizer, **kwargs):
            submitted.append((parent.metadata["cofoldia_phase"], [task.config for task in tasks], kwargs["bulk_options"]))
            if len(submitted) == 3:
                raise Stop

        monkeypatch.setattr(module, "submit_task_graph", fake_submit)
        config = cofoldia_config(
            engines=ensemble_engines, backend="slurm", run_directory=cofoldia_config().run_directory / f"g{gpus}",
            prediction={"gpus_per_engine": gpus, "chunk_size": 2, "qc": {"run_posebusters": False},
                        "compute": {"sbatch_options": ["--gres=gpu:1"]}},
        )
        workflow = module.CofoldiaWorkflow(config)
        job = workflow.prepare_job()
        with pytest.raises(Stop):
            module.CofoldiaWorkflow.run.__wrapped__(workflow, job, context=None)
        return job, submitted

    # Default: one GPU job per engine over the whole library.
    job, submitted = plan(1)
    assert [phase for phase, _, _ in submitted] == ["predict-openfold3", "predict-boltz", "predict-rf3"]
    for phase, tasks, _ in submitted:
        assert len(tasks) == 1 and [e.engine for e in tasks[0].engines] == [phase.removeprefix("predict-")]
        assert tasks[0].sbatch_options == ["--gres=gpu:1"]
    state = json.loads((job.run_directory / "cofoldia_state.json").read_text())
    assert [group["microstates"] for group in state["prediction_groups"]] == [
        ["alanine_like", "phenol", "acetamide_ammonium"]]

    # Two GPUs per engine: two balanced jobs per engine, six GPUs in total.
    job, submitted = plan(2)
    assert all(len(tasks) == 2 for _, tasks, _ in submitted)
    state = json.loads((job.run_directory / "cofoldia_state.json").read_text())
    assert [group["microstates"] for group in state["prediction_groups"]] == [
        ["alanine_like", "phenol"], ["acetamide_ammonium"]]
    assert [child["key"] for child in state["phases"]["predict-rf3"]["children"]] == ["group_0000", "group_0001"]

    # Never more jobs than ligands.
    job, _ = plan(10)
    state = json.loads((job.run_directory / "cofoldia_state.json").read_text())
    assert len(state["prediction_groups"]) == 3


def test_prediction_views_follow_library_order_with_interleaved_groups(tmp_path):
    from cadd_fold.cofoldia.prediction_results import prediction_outcomes
    from cadd_fold.manifest import write_csv

    planned = []
    completed = []
    for key, members in [("first", ["a", "c"]), ("second", ["b", "d"])]:
        summary = tmp_path / f"{key}-microstates.csv"
        poses = tmp_path / f"{key}-poses.csv"
        write_csv(summary, ("microstate_id", "execution_complete"), [
            {"microstate_id": member, "execution_complete": True} for member in members
        ])
        write_csv(poses, ("microstate_id", "pose_id"), [
            {"microstate_id": member, "pose_id": member} for member in members
        ])
        planned.append({"key": key, "metadata": {"microstates": members}})
        completed.append({"key": key, "paths": {"microstates": summary, "usable_pose_manifest": poses}})
    state = {
        "chunks": [{"index": 0, "microstates": ["a", "b"]}, {"index": 1, "microstates": ["d", "c"]}],
        "phases": {"predict-openfold3": {"children": planned}},
    }
    failures = {}
    results = prediction_outcomes(tmp_path, state, {"openfold3": {"children": completed}}, failures,
                                  allow_partial_ensemble=False)

    assert not failures
    assert [[_rows(path)[0]["pose_id"] for path in chunk["usable_manifests"]] for chunk in results] == [
        ["a", "b"], ["d", "c"],
    ]


def test_prediction_groups_keep_ligand_microstates_together(cofoldia_config, tmp_path):
    from conftest import write_ligands

    from cadd_fold.cofoldia import CofoldiaWorkflow

    # Two protomers of "amine" share a ligand id, so they must share a prediction job.
    ligands = write_ligands(tmp_path / "protomers.sdf", {"amine": "CCN", "amine ": "CC[NH3+]", "phenol": "Oc1ccccc1"})
    text = ligands.read_text().replace("amine \n", "amine\n")
    ligands.write_text(text)
    config = cofoldia_config(ligands_path=ligands, prediction={"gpus_per_engine": 2, "qc": {"run_posebusters": False}})
    job = CofoldiaWorkflow(config).prepare_job()
    state = json.loads((job.run_directory / "cofoldia_state.json").read_text())
    assert [group["microstates"] for group in state["prediction_groups"]] == [["amine_m1", "amine_m2"], ["phenol"]]


def test_ensemble_end_to_end_with_all_engines(cofoldia_config, ensemble_engines, monkeypatch):
    for prefix in ("FAKE_BOLTZ", "FAKE_RF3"):
        monkeypatch.setenv(f"{prefix}_LIGAND_CENTER", "20,-4,0")  # next to the fake backbone
    config = cofoldia_config(engines=ensemble_engines)
    job, result = _run(config)
    assert result.status == JobStatus.COMPLETED, (result.metrics, result.extra)
    assert result.metrics["coverage"] == 1.0
    state = json.loads((job.run_directory / "cofoldia_state.json").read_text())
    assert {"predict-openfold3", "predict-boltz", "predict-rf3"} <= set(state["phases"])
    hypotheses = _rows(result.paths["hypotheses"])
    assert hypotheses
    # Every engine's poses enter the joint clustering (fake engines produce identical
    # geometry, so representatives may come from any one of them).
    clustered = set()
    for membership in job.run_directory.glob("phases/cluster1-*/cluster/results/**/membership.csv"):
        clustered |= {row["pose_id"].split("__")[1] for row in _rows(membership)}
    assert clustered == {"openfold3", "boltz", "rf3"}


def test_one_engine_failing_marks_only_its_microstate(cofoldia_config, ensemble_engines, monkeypatch):
    for prefix in ("FAKE_BOLTZ", "FAKE_RF3"):
        monkeypatch.setenv(f"{prefix}_LIGAND_CENTER", "20,-4,0")
    monkeypatch.setenv("FAKE_BOLTZ_SKIP_QUERY", "q00002")  # phenol (second record of chunk 0)
    config = cofoldia_config(engines=ensemble_engines, docking={"enabled": False},
                             clustering_post_docking={"enabled": False})
    _, result = _run(config)
    assert result.status == JobStatus.FAILED
    failed = {item["microstate_id"]: item["reason"] for item in result.extra["failed_microstates"]}
    assert list(failed) == ["phenol"] and failed["phenol"].startswith("prediction (boltz)")
    statuses = {row["microstate_id"]: row["status"] for row in _rows(result.paths["microstates"])}
    assert statuses["alanine_like"] == statuses["acetamide_ammonium"] == "completed"
    assert all(row["microstate_id"] != "phenol" for row in _rows(result.paths["hypotheses"]))


def test_cluster2_prefers_cofolded_member_of_mixed_cluster(cofoldia_config):
    config = cofoldia_config(
        clustering_post_docking={"settings": {
            "criteria": {"ligand_rmsd_angstrom": 100, "interaction_similarity": None},
            "representative": {"prefer": [{"column": "source", "values": ["gnina", "cofold"]}]},
        }},
    )
    _, result = _run(config)
    assert result.status == JobStatus.COMPLETED, result.metrics
    hypotheses = _rows(result.paths["hypotheses"])
    mixed = [
        row for row in hypotheses
        if {"cofold", "gnina"} <= json.loads(row["cluster_support"])["source"].keys()
    ]
    assert mixed
    assert all(row["source"] == "cofold" for row in mixed)


def test_resume_after_alignment_content_changes(cofoldia_config):
    from cadd_fold.cofoldia import CofoldiaWorkflow

    config = cofoldia_config()
    job, result = _run(config)
    assert result.status == JobStatus.COMPLETED, result.metrics
    msa = config.protein_chains[0].unpaired_msa_path
    with msa.open("a") as handle:
        handle.write(f">additional_homolog\n{SEQUENCE}\n")
    resumed = CofoldiaWorkflow(config).run(job)
    assert resumed.status == JobStatus.COMPLETED, resumed.metrics
    state = json.loads((job.run_directory / "cofoldia_state.json").read_text())
    assert state["phases"]["predict-openfold3"]["run_directory"].endswith("predict-openfold3-g2")


def test_pose_input_fingerprint_tracks_coordinates_at_the_same_path(tmp_path):
    from cadd_fold.cofoldia.workflow import _fingerprint, _pose_inputs

    receptor = tmp_path / "receptor.pdb"
    receptor.write_text("old coordinates")
    manifest = tmp_path / "poses.csv"
    manifest.write_text("receptor_file\nreceptor.pdb\n")
    first = _fingerprint(_pose_inputs([manifest]))
    receptor.write_text("new coordinates")
    assert _fingerprint(_pose_inputs([manifest])) != first


def test_minimization_outcome_requires_persistent_outputs_and_explicit_rejection(tmp_path):
    from cadd_fold.cofoldia.workflow import _minimization_outcome

    results = tmp_path / "results"
    results.mkdir()
    record = results / "result_record.json"
    paths = {"result_record": str(record)}
    for name in ("minimized_ligand", "minimized_protein", "minimized_complex", "diagnostics"):
        path = results / name
        path.write_text(name)
        paths[name] = str(path)
    child = {"status": "FAILED", "paths": paths}
    record.write_text(json.dumps({"extra": {"strict_quality_failed": True, "retained_scratch": str(tmp_path)}}))
    assert _minimization_outcome(child, results)["status"] == "failed"
    record.write_text(json.dumps({"extra": {"strict_quality_failed": False}}))
    assert _minimization_outcome(child, results)["status"] == "failed"
    record.write_text(json.dumps({"extra": {"strict_quality_failed": True}}))
    assert _minimization_outcome(child, results)["status"] == "quality_rejected"
    Path(paths["minimized_complex"]).unlink()
    assert _minimization_outcome({**child, "status": "COMPLETED"}, results)["status"] == "failed"


def test_minimize_uses_an_exact_record_and_checks_histidine_numbering(cofoldia_config, tmp_path):
    from caddforge.core.molecule_files import iter_sdf_records

    from cadd_fold.cofoldia import CofoldiaWorkflow
    from cadd_fold.structures import StructureParseError, validate_histidine_numbering

    config = cofoldia_config()
    workflow = CofoldiaWorkflow(config)
    workflow.root = tmp_path
    records = list(iter_sdf_records(config.ligands_path))
    row = {"pose_file": str(config.ligands_path)}
    for index in ("", "0", "-1", str(len(records) + 1)):
        with pytest.raises(ValueError, match="source_record_index"):
            workflow._single_record({**row, "source_record_index": index}, "pose")
    selected = workflow._single_record({**row, "source_record_index": "2"}, "pose")
    assert list(iter_sdf_records(selected)) == [records[1]]

    from cadd_fold.predict.config import ProteinChain

    receptor = tmp_path / "receptor.pdb"
    receptor.write_text("ATOM      1  CA  HIS A  31       0.000   0.000   0.000  1.00  0.00           C\nEND\n")
    with pytest.raises(StructureParseError, match="sequence position A:1"):
        validate_histidine_numbering(receptor, [ProteinChain(chain_ids=["A"], sequence="H")])


def test_chunk_slots_are_reused_only_after_a_graph_finishes(cofoldia_config, monkeypatch, tmp_path):
    from caddforge.core.job import Job

    from cadd_fold.cofoldia import CofoldiaWorkflow

    workflow = CofoldiaWorkflow(cofoldia_config())
    parents = {}
    waited = []

    def wait(active, *, until_one_finishes):
        assert until_one_finishes
        waited.append([parent.id for parent in active])
        return {active[0].id}

    monkeypatch.setattr(workflow, "_wait", wait)
    planned = [({"index": index}, None) for index in range(4)]
    for (chunk, _), slots in workflow._limited_chunks(planned, parents, 2):
        index = chunk["index"]
        assert slots == 1
        assert len(waited) == max(0, index - 1)
        parents[index] = Job(id=str(index), tool_name="cofoldia", backend="slurm", run_directory=tmp_path / str(index))
    assert waited == [["0", "1"], ["1", "2"]]


# ------------------------------------------------------------------------------ cluster #3 (post-minimization)
def test_post_minimization_clustering_reduces_final_hypotheses(cofoldia_config):
    """Cluster #3 merges minimized hypotheses; all of them stay in minimized_hypotheses.csv."""
    config = cofoldia_config()
    job, result = _run(config)
    assert result.status == JobStatus.COMPLETED, (result.metrics, result.extra)
    state = json.loads((job.run_directory / "cofoldia_state.json").read_text())
    assert {"cluster3-0000", "cluster3-0001"} <= set(state["phases"])
    everything = _rows(result.paths["minimized_hypotheses"])
    final = _rows(result.paths["hypotheses"])
    assert result.metrics["hypotheses_before_post_minimization_clustering"] == len(everything)
    assert result.metrics["hypotheses"] == len(final) <= len(everything)
    assert result.metrics["hypotheses_minimized"] == len(everything)
    assert {row["pose_id"] for row in final} <= {row["pose_id"] for row in everything}
    assert all(row["cluster_post_minimization_id"].startswith("c3_") for row in everything)
    assert all(row["cluster_post_minimization_coordinates"] == "minimized" for row in everything)
    # One representative per cluster #3 cluster; members point to the same cluster id.
    clusters = {row["cluster_post_minimization_id"] for row in everything}
    assert len(final) == len(clusters)
    assert {row["cluster_post_minimization_id"] for row in final} == clusters
    # Every microstate keeps at least one final hypothesis.
    assert {row["microstate_id"] for row in final} == {row["microstate_id"] for row in everything}
    # The cluster-#3 input binds the minimized structures, not the cluster-#2 copies.
    inputs = _rows(job.run_directory / "inputs" / "cluster3" / "chunk_0000.csv")
    assert all("minimize-" in row["pose_file"] and row["source_record_index"] == "1" for row in inputs)


def test_post_minimization_clustering_keeps_unminimized_hypotheses(cofoldia_config, monkeypatch):
    """Failed minimizations enter cluster #3 with their unminimized coordinates."""
    monkeypatch.setenv("FAKE_MINIMIZE_FAIL", "phenol")
    _, result = _run(cofoldia_config())
    assert result.status == JobStatus.COMPLETED, (result.metrics, result.extra)
    everything = _rows(result.paths["minimized_hypotheses"])
    phenol = [row for row in everything if row["microstate_id"] == "phenol"]
    assert phenol and all(row["cluster_post_minimization_coordinates"] == "unminimized" for row in phenol)
    assert any(row["microstate_id"] == "phenol" for row in _rows(result.paths["hypotheses"]))


def test_post_minimization_clustering_can_be_disabled(cofoldia_config):
    config = cofoldia_config(clustering_post_minimization={"enabled": False})
    job, result = _run(config)
    assert result.status == JobStatus.COMPLETED, (result.metrics, result.extra)
    assert "minimized_hypotheses" not in result.paths
    assert "hypotheses_before_post_minimization_clustering" not in result.metrics
    assert not any(name.startswith("cluster3-") for name in json.loads(
        (job.run_directory / "cofoldia_state.json").read_text())["phases"])
    assert all(row["cluster_post_minimization_id"] == "" for row in _rows(result.paths["hypotheses"]))
    # Without minimization there is nothing new to cluster.
    _, unminimized = _run(cofoldia_config(minimization={"enabled": False},
                                          run_directory=config.run_directory.parent / "no-min"))
    assert "minimized_hypotheses" not in unminimized.paths


# ------------------------------------------------------------------------------ ligand parameters per microstate
def test_ligand_parameters_are_generated_once_per_microstate_and_reused(cofoldia_config, tmp_path):
    """One md/ligand-parameters job per microstate; every hypothesis reuses its manifest."""
    job, result = _run(cofoldia_config())
    assert result.status == JobStatus.COMPLETED, (result.metrics, result.extra)
    parameter_calls = [json.loads(line) for line in (tmp_path / "ligand_parameter_calls.jsonl").read_text().splitlines()]
    minimize_calls = [json.loads(line) for line in (tmp_path / "minimize_calls.jsonl").read_text().splitlines()]
    everything = _rows(result.paths["minimized_hypotheses"])
    assert sorted(call["microstate_id"] for call in parameter_calls) == sorted({row["microstate_id"] for row in everything})
    assert minimize_calls and all(call["ligand_parameters_path"] for call in minimize_calls)
    # The fake md/minimize rejects another ordered graph, so success shows the poses match the
    # parameterization input atom for atom.
    assert all(row["minimization_status"] == "minimized" for row in everything)
    by_microstate = {}
    for call in minimize_calls:
        microstate = next(row["microstate_id"] for row in everything if row["pose_id"] == call["pose_id"])
        by_microstate.setdefault(microstate, set()).add(call["ligand_parameters_path"])
    assert all(len(paths) == 1 for paths in by_microstate.values())
    state = json.loads((job.run_directory / "cofoldia_state.json").read_text())
    assert any(name.startswith("ligparams-") for name in state["phases"])


def test_failed_ligand_parameterization_keeps_unminimized_hypotheses(cofoldia_config, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_LIGAND_PARAMETERS_FAIL", "phenol")
    _, result = _run(cofoldia_config())
    assert result.status == JobStatus.COMPLETED, (result.metrics, result.extra)
    everything = _rows(result.paths["minimized_hypotheses"])
    phenol = [row for row in everything if row["microstate_id"] == "phenol"]
    assert phenol and all(row["minimization_status"] == "failed"
                          and row["minimization_error"].startswith("ligand parameterization") for row in phenol)
    calls = [json.loads(line) for line in (tmp_path / "minimize_calls.jsonl").read_text().splitlines()]
    assert not any(call["pose_id"].startswith("phenol") for call in calls)  # no minimize job submitted
    assert result.metrics["coverage"] == 1.0


def test_per_hypothesis_parameterization_remains_available(cofoldia_config, tmp_path):
    config = cofoldia_config(minimization={"settings": {"residue_states": {"A:18": "HIE"}},
                                           "ligand_parameters": "per_hypothesis"})
    _, result = _run(config)
    assert result.status == JobStatus.COMPLETED, (result.metrics, result.extra)
    assert not (tmp_path / "ligand_parameter_calls.jsonl").exists()
    calls = [json.loads(line) for line in (tmp_path / "minimize_calls.jsonl").read_text().splitlines()]
    assert calls and all(call["ligand_parameters_path"] is None for call in calls)


def _switches(config) -> dict[str, bool]:
    return {
        "clustering_pre_docking": config.clustering_pre_docking.enabled,
        "docking": config.docking.enabled,
        "clustering_post_docking": config.clustering_post_docking.enabled,
        "minimization": config.minimization.enabled,
        "clustering_post_minimization": config.clustering_post_minimization.enabled,
    }


def _unset_phases(cofoldia_config) -> dict:
    """Every optional phase with a preset-governed switch, keeping required settings."""
    from cadd_fold.cofoldia.presets import PHASE_FIELDS

    defaults = cofoldia_config()
    unset = {field: {"enabled": None} for field in PHASE_FIELDS}
    unset["docking"] = {"enabled": None, "run_posebusters": False,
                        "gnina": defaults.docking.gnina.model_dump(mode="json")}
    unset["minimization"] = {"enabled": None,
                             "settings": defaults.minimization.settings.model_dump(mode="json")}
    return unset


def test_presets_resolve_the_optional_phases(cofoldia_config):
    """Every preset decides the phase switches an author left unset."""
    from cadd_fold.cofoldia.presets import PHASE_FIELDS, PRESET_NAMES

    unset = _unset_phases(cofoldia_config)
    expected = {
        "standard": dict.fromkeys(PHASE_FIELDS, True),
        "fast": {**dict.fromkeys(PHASE_FIELDS, False), "clustering_pre_docking": True, "minimization": True},
        "prediction_only": dict.fromkeys(PHASE_FIELDS, False),
        "custom": dict.fromkeys(PHASE_FIELDS, True),  # model defaults
    }
    assert set(expected) == set(PRESET_NAMES)
    for name, switches in expected.items():
        assert _switches(cofoldia_config(preset=name, **unset)) == switches, name
    assert cofoldia_config(**unset).preset == "standard"  # the default
    with pytest.raises(ValueError, match="preset"):
        cofoldia_config(preset="turbo", **unset)


def test_preset_never_overrides_an_explicit_switch(cofoldia_config):
    """An author's enabled wins, and the resolved values are what gets persisted."""
    from cadd_fold.cofoldia import CofoldiaConfig, presets

    unset = _unset_phases(cofoldia_config)
    config = cofoldia_config(preset="prediction_only", **{**unset, "docking": {**unset["docking"], "enabled": True}})
    assert config.docking.enabled is True  # explicit beats the preset
    assert config.minimization.enabled is False  # unset follows the preset
    # The persisted configuration is fully resolved, so a later change to a preset
    # definition cannot alter a resumed campaign.
    persisted = config.model_dump(mode="json")
    assert persisted["docking"]["enabled"] is True and persisted["minimization"]["enabled"] is False
    original = dict(presets.PRESETS["prediction_only"])
    presets.PRESETS["prediction_only"] = dict.fromkeys(presets.PHASE_FIELDS, True)
    try:
        assert _switches(CofoldiaConfig.model_validate(persisted)) == _switches(config)
    finally:
        presets.PRESETS["prediction_only"] = original


def test_show_config_exposes_the_preset_and_unset_switches(monkeypatch):
    """show-config stays complete and schema-valid, with preset-governed switches."""
    from caddforge import plugins
    from caddforge.cli.main import app
    from typer.testing import CliRunner

    from cadd_fold.cofoldia import CofoldiaConfig
    from cadd_fold.cofoldia.presets import PHASE_FIELDS

    monkeypatch.setattr(plugins, "_iter_tool_entry_points", list)
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_fold.tool:CofoldiaTool")
    shown = CliRunner().invoke(app, ["show-config", "fold", "cofoldia"])
    assert shown.exit_code == 0, shown.output
    payload = yaml.safe_load(shown.output)
    assert payload["preset"] == "standard"
    assert all(payload[field]["enabled"] is None for field in PHASE_FIELDS)
    assert _switches(CofoldiaConfig.model_validate(payload)) == dict.fromkeys(PHASE_FIELDS, True)
    assert _switches(CofoldiaConfig.model_validate({**payload, "preset": "fast"}))["docking"] is False


def test_fast_preset_runs_prediction_clustering_and_minimization(cofoldia_config):
    """fast skips docking: the hypotheses are the minimized cluster-#1 representatives."""
    config = cofoldia_config(preset="fast", **_unset_phases(cofoldia_config))
    job, result = _run(config)
    assert result.status == JobStatus.COMPLETED, (result.metrics, result.extra)
    assert result.metrics["hypotheses_docked"] == 0
    assert result.metrics["hypotheses_minimized"] > 0
    rows = _rows(result.paths["hypotheses"])
    assert rows and all(row["source"] == "cofold" and row["cluster_pre_docking_id"].startswith("c1_")
                        for row in rows)
    assert all(not row["cluster_post_docking_id"] for row in rows)
    state = json.loads((job.run_directory / "cofoldia_state.json").read_text())
    assert not any(name.startswith(("gnina-", "cluster2-")) for name in state["phases"])
    assert any(name.startswith("minimize-") for name in state["phases"])


def test_resume_recovers_transient_prediction_preparation(cofoldia_config, monkeypatch):
    import time

    from caddforge.core.lifecycle import persist_result
    from caddforge.core.job_registry import get_job
    from caddforge.core.job_resume import plan_job_resume, resume_recorded_job

    from cadd_fold.predict import PredictWorkflow

    config = cofoldia_config(
        preset="prediction_only", docking={"enabled": False}, minimization={"enabled": False},
    )
    with monkeypatch.context() as patch:
        def unavailable(self):
            raise OSError("temporary filesystem outage")
        patch.setattr(PredictWorkflow, "prepare_job", unavailable)
        job, result = _run(config)
    assert result.status == JobStatus.FAILED
    persist_result(job, result, registry_path=config.registry_path)
    runs_root = Path(job.run_directory).parent
    reviewed = plan_job_resume(job, registry_path=config.registry_path, runs_root=runs_root)
    assert reviewed.eligible, reviewed.blockers
    assert any(task.action == "retry incomplete child preparation" for task in reviewed.tasks)
    resume_recorded_job(
        job, registry_path=config.registry_path, runs_root=runs_root,
        idempotency_key="retry-transient-preparation", expected_fingerprint=reviewed.fingerprint,
    )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        current = get_job(job.id, registry_path=config.registry_path)
        if current and current.status in {JobStatus.COMPLETED, JobStatus.FAILED}:
            break
        time.sleep(0.1)
    assert current.status == JobStatus.COMPLETED
    state = json.loads((Path(job.run_directory) / "cofoldia_state.json").read_text())
    prediction = state["phases"]["predict-openfold3"]
    assert not prediction["preparation_failures"]
    assert prediction["preparation_history"][0]["error"].endswith("temporary filesystem outage")
    assert len(prediction["children"]) == 1


def test_docking_scene_errors_are_execution_failures(predict_inputs, tmp_path, monkeypatch):
    from caddforge.core.job import Job

    from cadd_fold.cofoldia import collectors

    manifest = tmp_path / "gnina.csv"
    manifest.write_text("pose_rank,pose_file,receptor_file,source_record_index,scene_error\n1,,,1,scene failed\n")
    child = Job(
        id="gnina", tool_name="gnina", run_directory=tmp_path / "child",
        metadata={"cofoldia": {"chunk_ligands_path": str(predict_inputs["ligands"]), "microstate_id": "phenol"}},
    )
    parent = Job(id="docking", tool_name="cofoldia", run_directory=tmp_path / "collector")
    monkeypatch.setattr(collectors, "_child_records", lambda _: [
        {"status": JobStatus.COMPLETED.value, "paths": {"pose_manifest_csv": str(manifest)}},
    ])
    result = collectors.collect_docking(parent, None, [child])
    assert result.status == JobStatus.FAILED
    assert result.metrics["representatives_failed"] == 1
    rows = _rows(result.paths["docking_pose_manifest"])
    assert rows[0]["qc_class"] == "not_assessed"
    assert "scene failed" in rows[0]["execution_error"]


def test_hypothesis_ports_keep_legacy_paths_and_expose_complexes(tmp_path):
    from caddforge.core.artifacts import ArtifactKind
    from caddforge.core.job import Job
    from caddforge.core.result import Result
    from caddforge.pipeline.executor import PipelineExecutor, _artifact_value_for_config
    from caddforge.pipeline.spec import PipelineSpec
    from pydantic import BaseModel

    from cadd_fold.tool import CofoldiaTool

    class ConsumerConfig(BaseModel):
        structures: list[Path]

    manifest = tmp_path / "hypotheses.csv"
    manifest.write_text(
        "receptor_file,complex_file,minimized_complex_file,pose_file,minimized_pose_file\n"
        "receptor.pdb,complex.cif,minimized.pdb,ligand.sdf,minimized.sdf\n"
    )
    result = Result("fold-job", "cofoldia", JobStatus.COMPLETED,
                    paths={"hypotheses": manifest, "microstates": manifest, "result_record": manifest})
    spec = PipelineSpec.model_validate({"name": "cofold", "stages": [{"id": "fold", "tool": "fold/cofoldia"}]})
    executor = PipelineExecutor(spec, pipeline_job=Job(id="pipeline", tool_name="pipeline", run_directory=tmp_path))
    artifacts = executor._artifacts_from_result(spec.stages[0], result, CofoldiaTool)
    for name, kind, path in (
        ("complexes", ArtifactKind.PROTEIN_STRUCTURE, "receptor.pdb"),
        ("proteins", ArtifactKind.PROTEIN_STRUCTURE, "receptor.pdb"),
        ("complex_structures", ArtifactKind.COMPLEX_STRUCTURE, "complex.cif"),
        ("minimized_complexes", ArtifactKind.PROTEIN_STRUCTURE, "minimized.pdb"),
        ("minimized_complex_structures", ArtifactKind.COMPLEX_STRUCTURE, "minimized.pdb"),
    ):
        artifact = artifacts[name]
        assert artifact.kind == kind
        assert _artifact_value_for_config(artifact, config_cls=ConsumerConfig, config_field="structures") == [
            tmp_path / path,
        ]


def test_legacy_completed_phase_with_unprepared_children_stays_terminal(cofoldia_config):
    from caddforge.core.filesystem import atomic_write_json
    from caddforge.core.job import Job
    from caddforge.core.lifecycle import persist_result
    from caddforge.core.result import Result

    from cadd_fold.cofoldia import CofoldiaWorkflow, resume_inspect
    from cadd_fold.cofoldia.collectors import collect_children

    config = cofoldia_config()
    workflow = CofoldiaWorkflow(config)
    job = workflow.prepare_job()
    workflow.root = Path(job.run_directory)
    state_path = workflow.root / "cofoldia_state.json"
    workflow.state = json.loads(state_path.read_text())
    name = "predict-openfold3"
    directory = workflow.root / "phases" / name
    directory.mkdir(parents=True)
    phase = Job(id="legacy-phase", tool_name=job.tool_name, backend="local", run_directory=directory)
    persist_result(phase, Result(phase.id, phase.tool_name, JobStatus.COMPLETED),
                   registry_path=config.registry_path)
    workflow.state["phases"][name] = {
        "run_directory": str(directory),
        "preparation_failures": [{"key": "missing", "error": "OSError: temporary outage"}],
        "children": [],
        "planned": True,
    }
    atomic_write_json(state_path, workflow.state)

    reviewed = next(task for task in resume_inspect(job, config) if task.job_id == phase.id)
    assert "Restart the Cofoldia campaign" in reviewed.blockers[0]
    reused = workflow._phase(name, [], collect_children, config.prediction.compute)
    assert reused.id == phase.id
    assert not (directory / "phase_specs.json").exists()
