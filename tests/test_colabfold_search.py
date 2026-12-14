"""fold/colabfold-search with a fake ColabFold/MMseqs2 pack and fake installed databases."""

from __future__ import annotations

import hashlib
import json
import os
import socket
from pathlib import Path

import pytest
import yaml
from caddforge.core.job import JobStatus
from conftest import SEQUENCE, build_tool_pack

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

PARTNER = "GSHMLEDPVDAFQPGDLVRVKSGPFKGEEGEVVEIDEENGKAKVRLKF"


def install_fake_database(databases_dir: Path, name: str, version: str, db_name: str, *, gpu: bool = True) -> None:
    """Published installation as written by fold/databases (contents are not searched)."""
    directory = databases_dir / f"{name}_{version}"
    directory.mkdir(parents=True)
    (directory / f"{db_name}.dbtype").write_bytes(((8 << 16) if gpu else 0).to_bytes(4, "little"))
    manifest = {"schema_version": 1, "name": name, "version": version, "db_name": db_name,
                "gpu_compatible": gpu, "details": {"index": "none"}}
    (directory / "install_manifest.json").write_text(json.dumps(manifest))
    digest = hashlib.sha256((directory / "install_manifest.json").read_bytes()).hexdigest()
    (directory / "READY").write_text(f"{digest}\n")
    active_path = databases_dir / "active.json"
    active = json.loads(active_path.read_text()) if active_path.is_file() else {"schema_version": 1, "databases": {}}
    active["databases"][name] = {"version": version, "entry_id": directory.name, "db_name": db_name,
                                 "manifest_sha256": digest}
    active_path.write_text(json.dumps(active))


@pytest.fixture
def search_env(tmp_path, monkeypatch):
    from cadd_fold.colabfold import ColabFoldSearchConfig

    monkeypatch.setenv("FAKE_COLABFOLD_LOG", str(tmp_path / "colabfold_calls.jsonl"))
    monkeypatch.setenv("FAKE_MMSEQS_LOG", str(tmp_path / "mmseqs_calls.jsonl"))
    databases = tmp_path / "databases"
    install_fake_database(databases, "uniref30", "t1", "uniref30_t1_db")
    install_fake_database(databases, "colabfold_envdb", "t1", "colabfold_envdb_t1")
    pack = build_tool_pack(tmp_path)
    counter = {"run": 0}

    def make(queries=None, **overrides):
        counter["run"] += 1
        values = {
            "queries": queries
            if queries is not None
            else [
                {"name": "mono", "chains": [{"chain_ids": ["A"], "sequence": SEQUENCE}]},
                {"name": "complex", "chains": [{"chain_ids": ["A", "B"], "sequence": SEQUENCE},
                                               {"chain_ids": ["C"], "sequence": PARTNER}]},
            ],
            "databases_dir": databases,
            "colabfold_env_pack_path": pack,
            "engine_env_cache_dir": tmp_path / "env-cache",
            "msa_cache_dir": tmp_path / "msa-cache",
            "run_directory": tmp_path / f"run{counter['run']}",
            "registry_path": tmp_path / "registry.sqlite",
            "threads": 2,
            "lock_wait_minutes": 0,
        }
        values.update(overrides)
        return ColabFoldSearchConfig.model_validate(values)

    return {"make": make, "root": tmp_path, "databases": databases}


def _run(config):
    from cadd_fold.colabfold import ColabFoldSearchWorkflow

    workflow = ColabFoldSearchWorkflow(config)
    job = workflow.prepare_job()
    return job, workflow.run(job)


def _calls(root: Path) -> list[dict]:
    path = root / "colabfold_calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def test_show_config_exposes_every_field_without_server_url(monkeypatch):
    from caddforge import plugins
    from caddforge.cli.main import app
    from typer.testing import CliRunner

    from cadd_fold.colabfold import ColabFoldSearchConfig, SearchSettings

    monkeypatch.setattr(plugins, "_iter_tool_entry_points", list)
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_fold.tool:ColabFoldSearchTool")
    shown = CliRunner().invoke(app, ["show-config", "fold", "colabfold-search"])
    assert shown.exit_code == 0, shown.output
    payload = yaml.safe_load(shown.output)
    assert set(payload) == set(ColabFoldSearchConfig.model_fields)
    assert set(payload["search"]) == set(SearchSettings.model_fields)
    assert payload["msa"] == {"mode": "local", "server_url": None, "allow_insecure_http": False}
    assert set(payload["databases"]) == {"uniref", "environmental"}
    assert set(payload["queries"][0]["chains"][0]) == {"chain_ids", "sequence"}
    assert "/mnt/" not in shown.output and "/scratch/" not in shown.output  # no site-specific paths
    ColabFoldSearchConfig.model_validate(payload)


def test_node_local_cache_dir_keeps_submit_host_symlinks(search_env, tmp_path):
    target = tmp_path / "data" / "scratch"
    target.mkdir(parents=True)
    (tmp_path / "scratch").symlink_to(target)
    cache = tmp_path / "scratch" / "user" / "envs"
    assert search_env["make"](engine_env_cache_dir=cache).engine_env_cache_dir == cache


def test_validation(search_env):
    make = search_env["make"]
    with pytest.raises(ValueError, match="requires an http"):
        make(msa={"mode": "server"})
    with pytest.raises(ValueError, match="only with msa.mode: server"):
        make(msa={"mode": "local", "server_url": "https://msa.example.org"})
    with pytest.raises(ValueError, match="use_env requires"):
        make(databases={"uniref": {"name": "uniref30"}, "environmental": None})
    with pytest.raises(ValueError, match="identical sequences"):
        make(queries=[{"name": "q", "chains": [{"chain_ids": ["A"], "sequence": SEQUENCE},
                                               {"chain_ids": ["B"], "sequence": SEQUENCE}]}])


def test_searches_pairs_publishes_and_reuses_cache(search_env):
    make, root = search_env["make"], search_env["root"]
    _, result = _run(make())
    assert result.status == JobStatus.COMPLETED, result.metrics
    assert result.metrics["sequences"] == 2 and result.metrics["paired_compositions"] == 1
    assert result.metrics["cache_hits"] == 0 and result.metrics["searched"] == 3
    manifest_path = Path(result.paths["msa_manifest"])
    manifest = json.loads(manifest_path.read_text())
    assert manifest["kind"] == "cadd_fold.msa_manifest" and manifest["mode"] == "local"
    assert manifest["identity"]["databases"]["uniref"]["entry_id"] == "uniref30_t1"
    mono, complex_ = manifest["queries"]
    assert mono["chains"][0]["paired_msa"] is None
    unpaired = (manifest_path.parent / mono["chains"][0]["unpaired_msa"]).read_bytes()
    assert b"\x00" not in unpaired and unpaired.startswith(f">101\n{SEQUENCE}\n".encode())
    assert hashlib.sha256(unpaired).hexdigest() == mono["chains"][0]["unpaired_msa_sha256"]
    slots = {chain["sequence"]: chain["paired_slot"] for chain in complex_["chains"]}
    assert sorted(slots.values()) == [0, 1]
    for chain in complex_["chains"]:
        paired = (manifest_path.parent / chain["paired_msa"]).read_text()
        assert paired.startswith(f">101\n{chain['sequence']}\n")
    # Identical sequences across queries are searched once.
    calls = _calls(root)
    assert [c["kind"] for c in calls] == ["unpaired", "paired"]
    assert calls[0]["count"] == "2" and calls[0]["env"].endswith("colabfold_envdb_t1")

    _, again = _run(make())
    assert again.status == JobStatus.COMPLETED
    assert again.metrics["cache_hits"] == 3 and again.metrics["searched"] == 0
    assert len(_calls(root)) == 2
    reused = json.loads(Path(again.paths["msa_manifest"]).read_text())
    assert reused["queries"][0]["chains"][0]["unpaired_msa_sha256"] == mono["chains"][0]["unpaired_msa_sha256"]
    assert reused["queries"][0]["chains"][0]["unpaired_cache_key"]

    # Settings that change alignments are part of the key.
    _, changed = _run(make(search={"filter": False}))
    assert changed.metrics["cache_hits"] == 1  # the paired MSA does not depend on the unpaired filter
    assert len(_calls(root)) == 3


def test_cli_run_writes_canonical_result(search_env, monkeypatch, tmp_path):
    from caddforge import plugins
    from caddforge.cli.main import app
    from typer.testing import CliRunner

    monkeypatch.setattr(plugins, "_iter_tool_entry_points", list)
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_fold.tool:ColabFoldSearchTool")
    config = search_env["make"]()
    path = tmp_path / "search.yaml"
    path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    executed = CliRunner().invoke(app, ["run", "fold", "colabfold-search", "--config", str(path)])
    assert executed.exit_code == 0, (executed.output, executed.exception)
    record = json.loads((config.run_directory / "results" / "result_record.json").read_text())
    assert record["status"] == JobStatus.COMPLETED.value
    assert Path(record["paths"]["msa_manifest"]).is_file()


def test_database_change_after_review_fails(search_env):
    from cadd_fold.colabfold import ColabFoldSearchWorkflow

    config = search_env["make"]()
    workflow = ColabFoldSearchWorkflow(config)
    job = workflow.prepare_job()
    manifest = search_env["databases"] / "uniref30_t1" / "install_manifest.json"
    manifest.write_text(manifest.read_text().replace('"none"', '"cpu"'))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    (manifest.parent / "READY").write_text(digest)
    result = workflow.run(job)
    assert result.status == JobStatus.FAILED and "changed after review" in result.metrics["error"]
    assert "msa_manifest" not in result.paths


def test_wrong_query_output_is_rejected(search_env, monkeypatch):
    monkeypatch.setenv("FAKE_COLABFOLD_WRONG_QUERY", "1")
    config = search_env["make"]()
    _, result = _run(config)
    assert result.status == JobStatus.FAILED and "does not match" in result.metrics["error"]
    assert not (config.msa_cache_dir / "v1").exists() or not any((config.msa_cache_dir / "v1").rglob("READY"))


def test_gpu_requires_padded_databases(search_env):
    install_fake_database(search_env["databases"], "uniref30", "cpu", "uniref30_cpu_db", gpu=False)
    config = search_env["make"](databases={"uniref": {"name": "uniref30", "version": "cpu"},
                                           "environmental": {"name": "colabfold_envdb"}}, search={"gpu": True})
    from cadd_fold.colabfold import ColabFoldSearchWorkflow

    with pytest.raises(ValueError, match="not GPU-compatible"):
        ColabFoldSearchWorkflow(config).prepare_job()


def test_server_mode_records_destination_and_never_mixes_with_local(search_env):
    make, root = search_env["make"], search_env["root"]
    _, local = _run(make())
    _, server = _run(make(msa={"mode": "server", "server_url": "https://msa.example.org"}))
    assert server.status == JobStatus.COMPLETED, server.metrics
    assert server.metrics["cache_hits"] == 0
    calls = [c for c in _calls(root) if c["kind"] == "server"]
    assert calls and all(c["host_url"] == "https://msa.example.org" for c in calls)
    manifest = json.loads(Path(server.paths["msa_manifest"]).read_text())
    assert manifest["server_url"] == "https://msa.example.org"
    assert manifest["disclosed_sequence_sha256"] == sorted(
        hashlib.sha256(s.encode()).hexdigest() for s in (SEQUENCE, PARTNER)
    )
    local_key = json.loads(Path(local.paths["msa_manifest"]).read_text())["queries"][0]["chains"][0]["unpaired_cache_key"]
    assert manifest["queries"][0]["chains"][0]["unpaired_cache_key"] != local_key


def test_alignment_locked_by_live_job_times_out_and_stale_lock_is_reclaimed(search_env):
    from cadd_fold.colabfold import ColabFoldSearchWorkflow, MSACache

    config = search_env["make"](queries=[{"name": "mono", "chains": [{"chain_ids": ["A"], "sequence": SEQUENCE}]}])
    workflow = ColabFoldSearchWorkflow(config)
    job = workflow.prepare_job()
    lock_dir = config.msa_cache_dir / ".locks"
    lock_dir.mkdir(parents=True)
    # Compute the unpaired key the job will need and lock it as another live process.
    from cadd_fold.colabfold.workflow import ColabFoldSearchWorkflow as W

    reviewed = job.metadata["reviewed_inputs"]
    databases = workflow._verify_databases(reviewed)
    identity = workflow._identity(databases, {"pipeline_version": "1", "colabfold": "1.6.3",
                                              "mmseqs_release": "20-ae60e"})
    target = W._targets(workflow, identity)[0]
    lock = MSACache(config.msa_cache_dir).lock_path(target.kind, target.key)
    lock.write_text(json.dumps({"host": socket.gethostname(), "pid": os.getppid(), "job_id": "other"}))
    result = workflow.run(job)
    assert result.status == JobStatus.FAILED and "still being computed" in result.metrics["error"]
    lock.write_text(json.dumps({"host": socket.gethostname(), "pid": 2**22 + 4321, "job_id": "dead"}))
    _, retried = _run(config.model_copy(update={"run_directory": search_env["root"] / "retry"}))
    assert retried.status == JobStatus.COMPLETED, retried.metrics
    assert not lock.exists()


def test_predict_takes_msas_from_manifest(search_env, predict_config):
    from cadd_fold.predict import PredictWorkflow

    _, search = _run(search_env["make"]())
    manifest_path = Path(search.paths["msa_manifest"])
    config = predict_config(
        protein_chains=[{"chain_ids": ["A"], "sequence": SEQUENCE}],
        msa_manifest_path=manifest_path,
    )
    workflow = PredictWorkflow(config)
    job = workflow.prepare_job()
    reviewed = job.metadata["reviewed_inputs"]
    assert reviewed["msa_manifest"]["sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    expected = (manifest_path.parent / "msas" / "mono" / "A.unpaired.a3m").resolve()
    assert str(expected) in reviewed["msas"]
    # The configured chains are deliberately left alone: a resolved assignment
    # held only in memory is lost when the worker config is rebuilt from its
    # persisted spec, so the manifest stays the carrier and is re-read instead.
    assert config.protein_chains[0].unpaired_msa_path is None
    assert reviewed["msa_manifest"]["assignments"]["A"]["unpaired_msa"] == str(expected)
    result = workflow.run(job)
    assert result.status == JobStatus.COMPLETED, result.metrics
    queries = json.loads(
        (result.paths["predictions_dir"] / "engine/openfold3/inputs/query.json").read_text()
    )["queries"]
    assert queries and all(query["use_msas"] is True for query in queries.values())


def test_predict_heteromer_requires_matching_composition(search_env, predict_config):
    from cadd_fold.msa import MSAError
    from cadd_fold.predict import PredictWorkflow

    _, search = _run(search_env["make"](queries=[
        {"name": "mono", "chains": [{"chain_ids": ["A"], "sequence": SEQUENCE}]},
        {"name": "partner", "chains": [{"chain_ids": ["C"], "sequence": PARTNER}]},
    ]))
    config = predict_config(
        protein_chains=[{"chain_ids": ["A"], "sequence": SEQUENCE}, {"chain_ids": ["C"], "sequence": PARTNER}],
        msa_manifest_path=search.paths["msa_manifest"],
        pocket_residues=["A:12"],
    )
    with pytest.raises(MSAError, match="no paired MSA"):
        PredictWorkflow(config).prepare_job()


def test_activation_switch_after_review_keeps_reviewed_database(search_env):
    from cadd_fold.colabfold import ColabFoldSearchWorkflow

    config = search_env["make"]()
    workflow = ColabFoldSearchWorkflow(config)
    job = workflow.prepare_job()
    install_fake_database(search_env["databases"], "uniref30", "t2", "uniref30_t2_db")  # activates t2
    result = workflow.run(job)
    assert result.status == JobStatus.COMPLETED, result.metrics
    unpaired = next(c for c in _calls(search_env["root"]) if c["kind"] == "unpaired")
    assert unpaired["uniref"].endswith("uniref30_t1/uniref30_t1_db")
    manifest = json.loads(Path(result.paths["msa_manifest"]).read_text())
    assert manifest["identity"]["databases"]["uniref"]["entry_id"] == "uniref30_t1"


def test_server_paired_requests_use_uniref_only(search_env):
    _, result = _run(search_env["make"](msa={"mode": "server", "server_url": "https://msa.example.org"}))
    assert result.status == JobStatus.COMPLETED, result.metrics
    calls = [c for c in _calls(search_env["root"]) if c["kind"] == "server"]
    assert {(c["pairing"], c["use_env"]) for c in calls} == {(False, True), (True, False)}


def test_plain_http_server_requires_explicit_opt_in(search_env):
    make = search_env["make"]
    with pytest.raises(ValueError, match="must use https"):
        make(msa={"mode": "server", "server_url": "http://msa.example.org"})
    config = make(msa={"mode": "server", "server_url": "http://msa.example.org", "allow_insecure_http": True})
    assert config.msa.allow_insecure_http


def test_mixed_index_states_are_rejected(search_env):
    from cadd_fold.colabfold import ColabFoldSearchWorkflow

    databases = search_env["databases"]
    install_fake_database(databases, "colabfold_envdb", "idx", "colabfold_envdb_idx")
    manifest = databases / "colabfold_envdb_idx" / "install_manifest.json"
    manifest.write_text(manifest.read_text().replace('"none"', '"cpu"'))
    (manifest.parent / "READY").write_text(hashlib.sha256(manifest.read_bytes()).hexdigest())
    config = search_env["make"](databases={"uniref": {"name": "uniref30"},
                                           "environmental": {"name": "colabfold_envdb", "version": "idx"}})
    with pytest.raises(ValueError, match="precomputed index"):
        ColabFoldSearchWorkflow(config).prepare_job()


def test_predict_rejects_mixed_paired_sources_and_modified_msas(search_env, predict_config, tmp_path):
    from conftest import write_a3m

    from cadd_fold.msa import MSAError
    from cadd_fold.predict import PredictWorkflow

    _, search = _run(search_env["make"]())
    manifest_path = Path(search.paths["msa_manifest"])
    explicit = write_a3m(tmp_path / "explicit_paired.a3m")
    config = predict_config(
        protein_chains=[{"chain_ids": ["A", "B"], "sequence": SEQUENCE, "paired_msa_path": explicit},
                        {"chain_ids": ["C"], "sequence": PARTNER}],
        msa_manifest_path=manifest_path,
    )
    with pytest.raises(MSAError, match="one source"):
        PredictWorkflow(config).prepare_job()

    tampered = manifest_path.parent / "msas" / "mono" / "A.unpaired.a3m"
    tampered.write_text(tampered.read_text() + ">extra\n" + SEQUENCE + "\n")
    config = predict_config(protein_chains=[{"chain_ids": ["A"], "sequence": SEQUENCE}],
                            msa_manifest_path=manifest_path)
    with pytest.raises(MSAError, match="does not match the digest"):
        PredictWorkflow(config).prepare_job()


def test_failed_paired_search_keeps_cached_unpaired_alignments(search_env, monkeypatch):
    make, root = search_env["make"], search_env["root"]
    monkeypatch.setenv("FAKE_COLABFOLD_PAIR_FAIL", "1")
    _, failed = _run(make())
    assert failed.status == JobStatus.FAILED
    monkeypatch.delenv("FAKE_COLABFOLD_PAIR_FAIL")
    _, resumed = _run(make())
    assert resumed.status == JobStatus.COMPLETED, resumed.metrics
    assert resumed.metrics["cache_hits"] == 2 and resumed.metrics["searched"] == 1
    assert [c["kind"] for c in _calls(root)] == ["unpaired", "paired"]


# ---------------------------------------------------------------------------------------- FASTA input
def test_read_fasta_follows_the_colabfold_conventions(tmp_path):
    import gzip

    from cadd_fold.sequences import read_fasta

    text = (
        "; comment\n"
        f">sp|P00720|ENLYS_BPT4 T4 lysozyme\n{SEQUENCE[:30]}\n{SEQUENCE[30:].lower()}*\n"
        f">complex\n{SEQUENCE}:{PARTNER}:\n{SEQUENCE}\n"
    )
    for path in (tmp_path / "in.fasta", tmp_path / "in.fasta.gz"):
        if path.suffix == ".gz":
            with gzip.open(path, "wt") as handle:
                handle.write(text)
        else:
            path.write_text(text)
        mono, complex_ = read_fasta(path)
        assert mono.name == "sp_P00720_ENLYS_BPT4" and mono.chains == ((("A",), SEQUENCE),)
        assert mono.header.startswith("sp|P00720") and mono.line == 2
        # Identical chains become copies of one entity; chain ids follow chain order.
        assert complex_.chains == ((("A", "C"), SEQUENCE), (("B",), PARTNER))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (f"{SEQUENCE}\n", "before the first"),
        (">a\n\n>b\nMK\n", "empty chain"),
        (f">a\n{SEQUENCE}::{PARTNER}\n", "empty chain"),
        (">a\nMK1\n", "chain 1: sequence must contain"),
        (">a x\nMK\n>a y\nMV\n", "repeats the record at line 1"),
        (">|||\nMK\n", "no usable name"),
        ("", "no FASTA records"),
    ],
)
def test_read_fasta_rejects_malformed_input(tmp_path, text, message):
    from cadd_fold.sequences import read_fasta

    path = tmp_path / "bad.fasta"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        read_fasta(path)


def test_fasta_queries_search_like_inline_queries(search_env):
    make, root = search_env["make"], search_env["root"]
    fasta = root / "targets.fasta"
    fasta.write_text(f">mono\n{SEQUENCE}\n>complex\n{SEQUENCE}:{SEQUENCE}:{PARTNER}\n")
    job, result = _run(make(queries=[], fasta_paths=[fasta]))
    assert result.status == JobStatus.COMPLETED, result.metrics
    assert result.metrics["queries"] == 2 and result.metrics["sequences"] == 2
    assert result.metrics["paired_compositions"] == 1
    manifest = json.loads(Path(result.paths["msa_manifest"]).read_text())
    assert [query["name"] for query in manifest["queries"]] == ["mono", "complex"]
    reviewed = job.metadata["reviewed_inputs"]
    assert reviewed["fasta"] == [{"path": str(fasta), "sha256": hashlib.sha256(fasta.read_bytes()).hexdigest()}]
    assert reviewed["queries"] == ["mono", "complex"]
    # The same alignments as the inline declaration: everything is a cache hit.
    _, inline = _run(make())
    assert inline.metrics["cache_hits"] == 3 and inline.metrics["searched"] == 0


def test_fasta_queries_combine_with_inline_queries_and_are_verified(search_env):
    from cadd_fold.colabfold import ColabFoldSearchWorkflow

    make, root = search_env["make"], search_env["root"]
    fasta = root / "more.fasta"
    fasta.write_text(f">partner\n{PARTNER}\n")
    workflow = ColabFoldSearchWorkflow(make(fasta_paths=[fasta]))
    assert [query.name for query in workflow.queries] == ["mono", "complex", "partner"]

    clash = root / "clash.fasta"
    clash.write_text(f">mono\n{PARTNER}\n")
    with pytest.raises(ValueError, match="also declared in queries"):
        ColabFoldSearchWorkflow(make(fasta_paths=[clash])).prepare_job()
    with pytest.raises(ValueError, match="not found"):
        ColabFoldSearchWorkflow(make(fasta_paths=[root / "absent.fasta"])).prepare_job()
    with pytest.raises(ValueError, match="at least one query"):
        make(queries=[])

    job = workflow.prepare_job()
    fasta.write_text(f">partner\n{PARTNER}A\n")
    result = ColabFoldSearchWorkflow(workflow.config).run(job)
    assert result.status == JobStatus.FAILED
    assert "changed after review" in result.metrics["error"]
