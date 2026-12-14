"""fold/databases: catalogue, downloads, installation, publication and activation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml
from caddforge.core.job import JobStatus
from conftest import build_prebuilt_archive, build_tool_pack

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture
def db_env(tmp_path, range_server, monkeypatch):
    """Upstream archives, fake ColabFold pack and a config factory."""
    from cadd_fold.databases import DatabasesConfig

    monkeypatch.setenv("FAKE_MMSEQS_LOG", str(tmp_path / "mmseqs_calls.jsonl"))
    pack = build_tool_pack(tmp_path)
    upstream = range_server.root
    build_prebuilt_archive(upstream / "uniref_a.db.tar.gz", "uniref_a_db")
    build_prebuilt_archive(upstream / "uniref_b.db.tar.gz", "uniref_b_db", gpu=False)
    build_prebuilt_archive(upstream / "env_a.tar.gz", "env_a", nested="release/")

    def custom(name: str, version: str, filename: str, db_name: str, role: str = "uniref", **extra):
        return {
            "name": name,
            "version": version,
            "url": f"{range_server.url}/{filename}",
            "recipe": extra.pop("recipe", "mmseqs_prebuilt"),
            "role": role,
            "db_name": db_name,
            "size_bytes": (upstream / filename).stat().st_size,
            **extra,
        }

    def make(databases, **overrides):
        values = {
            "archive_dir": tmp_path / "archives",
            "databases_dir": tmp_path / "databases",
            "work_dirs": [tmp_path / "work1", tmp_path / "work2"],
            "colabfold_env_pack_path": pack,
            "engine_env_cache_dir": tmp_path / "env-cache",
            "databases": databases,
            "run_directory": tmp_path / f"run_{len(list(tmp_path.glob('run_*')))}",
            "registry_path": tmp_path / "registry.sqlite",
            "threads": 2,
            "download": {"connections": 3, "segment_mib": 16},
            "free_space_reserve_gib": 0,
        }
        values.update(overrides)
        return DatabasesConfig.model_validate(values)

    return {"make": make, "custom": custom, "server": range_server, "root": tmp_path}


def _run(config):
    from cadd_fold.databases import DatabasesWorkflow

    workflow = DatabasesWorkflow(config)
    job = workflow.prepare_job()
    return job, workflow.run(job)


def _calls(root: Path) -> list[list[str]]:
    path = root / "mmseqs_calls.jsonl"
    return [json.loads(line)["argv"] for line in path.read_text().splitlines()] if path.is_file() else []


def test_catalogue_latest_versions():
    from cadd_fold.databases import CATALOG, latest

    assert latest("uniref30").version == "2601"
    assert latest("colabfold_envdb").version == "2023"
    assert latest("colabfold_envdb").db_name == "colabfold_envdb_2023"
    for entry in CATALOG:
        assert entry.archives and all(a.size_bytes for a in entry.archives)
        assert all(a.url.startswith("https://") for a in entry.archives)
        assert entry.licence


def test_show_config_lists_latest_and_round_trips(monkeypatch):
    from caddforge import plugins
    from caddforge.cli.main import app
    from typer.testing import CliRunner

    from cadd_fold.databases import DatabaseRequest, DatabasesConfig, DownloadOptions

    monkeypatch.setattr(plugins, "_iter_tool_entry_points", list)
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_fold.tool:DatabasesTool")
    shown = CliRunner().invoke(app, ["show-config", "fold", "databases"])
    assert shown.exit_code == 0, shown.output
    payload = yaml.safe_load(shown.output)
    assert set(payload) == set(DatabasesConfig.model_fields)
    assert set(payload["download"]) == set(DownloadOptions.model_fields)
    assert all(set(item) == set(DatabaseRequest.model_fields) for item in payload["databases"])
    enabled = {(item["name"], item["version"]) for item in payload["databases"] if item["enabled"]}
    assert enabled == {("uniref30", "2601"), ("colabfold_envdb", "2023")}
    parsed = DatabasesConfig.model_validate(payload)
    assert parsed.work_dirs[0].is_absolute()
    rendered = shown.output
    assert "/mnt/" not in rendered and "/scratch/" not in rendered  # no site-specific paths


def test_validation_errors(db_env):
    make, custom = db_env["make"], db_env["custom"]
    with pytest.raises(ValueError, match="cannot all be activated"):
        make([custom("u", "a", "uniref_a.db.tar.gz", "uniref_a_db"), custom("u", "b", "uniref_b.db.tar.gz", "uniref_b_db")])
    with pytest.raises(ValueError, match="colabfold_env_pack_path is required"):
        make([custom("u", "a", "uniref_a.db.tar.gz", "uniref_a_db")], colabfold_env_pack_path=None)
    with pytest.raises(ValueError, match="custom entries need"):
        make([{"name": "uniref30", "version": "9999"}])
    with pytest.raises(ValueError, match="apply only to custom entries"):
        make([{"name": "uniref30", "version": "2601", "url": "https://example.org/x"}])


def test_installs_publishes_and_activates(db_env):
    make, custom, root = db_env["make"], db_env["custom"], db_env["root"]
    config = make(
        [
            custom("u", "a", "uniref_a.db.tar.gz", "uniref_a_db", index="gpu"),
            custom("env", "a", "env_a.tar.gz", "env_a", role="environmental"),
        ]
    )
    job, result = _run(config)
    assert result.status == JobStatus.COMPLETED, result.metrics
    databases = config.databases_dir
    installed = databases / "u_a"
    manifest = json.loads((installed / "install_manifest.json").read_text())
    assert (installed / "READY").read_text().strip() == __import__("hashlib").sha256(
        (installed / "install_manifest.json").read_bytes()
    ).hexdigest()
    assert manifest["gpu_compatible"] is True and manifest["dbtype"] == "profile"
    assert manifest["archives"][0]["sha256"] == Path(f"{config.archive_dir}/uniref_a.db.tar.gz.sha256").read_text().split()[0]
    assert manifest["details"]["taxonomy_mapping_converted"] is True
    assert (installed / "uniref_a_db_mapping").read_bytes()[:4] == b"\x13\x00\x17\x0c"
    assert (installed / "uniref_a_db.idx_mapping").is_symlink()
    assert manifest["details"]["work_dir"] == str(root / "work1")
    # Nested archive layouts are flattened into the published directory.
    assert (databases / "env_a" / "env_a.dbtype").is_file()
    active = json.loads((databases / "active.json").read_text())
    assert active["databases"]["u"]["version"] == "a"
    assert active["databases"]["env"]["db_name"] == "env_a"
    assert active["databases"]["u"]["manifest_sha256"] == (installed / "READY").read_text().strip()
    assert not (databases / ".staging" / "u_a").exists()
    assert not (root / "work1" / "cadd_fold_databases" / "u_a").exists()
    calls = _calls(root)
    index = next(call for call in calls if call[0] == "createindex")
    assert index[index.index("--index-subset") + 1] == "10"
    assert Path(result.paths["active_databases"]) == databases / "active.json"
    assert job.metadata["reviewed_inputs"]["colabfold_env_pack_sha256"]

    # A second run reuses the archive (sidecar) and the published installation.
    requests_before = len(db_env["server"].requests)
    _, again = _run(make([custom("u", "a", "uniref_a.db.tar.gz", "uniref_a_db")]))
    assert again.status == JobStatus.COMPLETED
    assert again.metrics["databases_present"] == 1
    assert len(db_env["server"].requests) == requests_before


def test_cli_run_writes_canonical_result(db_env, monkeypatch, tmp_path):
    from caddforge import plugins
    from caddforge.cli.main import app
    from caddforge.core.execution import load_result_for_job
    from caddforge.core.job import Job
    from typer.testing import CliRunner

    monkeypatch.setattr(plugins, "_iter_tool_entry_points", list)
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_fold.tool:DatabasesTool")
    config = db_env["make"]([db_env["custom"]("u", "a", "uniref_a.db.tar.gz", "uniref_a_db")])
    path = tmp_path / "databases.yaml"
    path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    executed = CliRunner().invoke(app, ["run", "fold", "databases", "--config", str(path)])
    assert executed.exit_code == 0, (executed.output, executed.exception)
    record = json.loads((config.run_directory / "results" / "result_record.json").read_text())
    assert record["status"] == JobStatus.COMPLETED.value
    assert Path(record["paths"]["active_databases"]).is_file()
    job = Job.from_metadata_dict(json.loads((config.run_directory / "metadata.json").read_text()))
    loaded = load_result_for_job(job)
    assert loaded is not None and loaded.metrics["databases_installed"] == 1


def test_failed_installation_keeps_active_version(db_env):
    make, custom = db_env["make"], db_env["custom"]
    _, first = _run(make([custom("u", "a", "uniref_a.db.tar.gz", "uniref_a_db")]))
    assert first.status == JobStatus.COMPLETED
    config = make([custom("u", "b", "uniref_b.db.tar.gz", "uniref_b_db")])
    _, second = _run(config)
    assert second.status == JobStatus.FAILED
    assert "not GPU-compatible" in second.metrics["error"]
    active = json.loads((config.databases_dir / "active.json").read_text())
    assert active["databases"]["u"]["version"] == "a"
    assert (config.databases_dir / ".staging" / "u_b").is_dir()
    assert not (config.databases_dir / "u_b").exists()
    # The same version installs for CPU search when explicitly allowed (resuming staging).
    _, third = _run(make([custom("u", "b", "uniref_b.db.tar.gz", "uniref_b_db", gpu_compatible=False)]))
    assert third.status == JobStatus.COMPLETED, third.metrics
    active = json.loads((config.databases_dir / "active.json").read_text())
    assert active["databases"]["u"] == {**active["databases"]["u"], "version": "b", "previous_version": "a",
                                        "gpu_compatible": False}


def test_work_dir_fallback_on_full_volume(db_env, monkeypatch):
    make, custom, root = db_env["make"], db_env["custom"], db_env["root"]
    monkeypatch.setenv("FAKE_MMSEQS_ENOSPC", str(root / "work1"))
    config = make([custom("u", "a", "uniref_a.db.tar.gz", "uniref_a_db", index="cpu")])
    _, result = _run(config)
    assert result.status == JobStatus.COMPLETED, result.metrics
    manifest = json.loads((config.databases_dir / "u_a" / "install_manifest.json").read_text())
    assert manifest["details"]["work_dir"] == str(root / "work2")
    assert not (root / "work1" / "cadd_fold_databases" / "u_a").exists()


def test_resumes_partial_download(db_env, tmp_path):
    from cadd_fold.databases.download import DownloadSettings, download

    server = db_env["server"]
    payload = os.urandom(5 * 1024 * 1024 + 17)
    (server.root / "blob.bin").write_bytes(payload)
    settings = DownloadSettings(connections=2, segment_bytes=1024 * 1024, retries=3, timeout_seconds=10)
    destination = tmp_path / "dl" / "blob.bin"
    destination.parent.mkdir()
    part = destination.with_name("blob.bin.part")
    # Segments 0-2 already complete; segments 3-5 contain garbage from an interruption.
    part.write_bytes(payload[: 3 * 1024 * 1024] + b"\0" * (len(payload) - 3 * 1024 * 1024))
    destination.with_name("blob.bin.part.json").write_text(
        json.dumps({"url": f"{server.url}/blob.bin", "size": len(payload), "etag": '"v1"',
                    "last_modified": None, "segment_bytes": 1024 * 1024, "done": [0, 1, 2]})
    )
    server.fail_ranges = 1  # one transient 503 is retried
    server.requests.clear()
    download(f"{server.url}/blob.bin", destination, expected_size=len(payload), settings=settings)
    assert destination.read_bytes() == payload
    ranges = sorted(header for method, _, header in server.requests if method == "GET" and header)
    assert all(not header.startswith(("bytes=0-", "bytes=1048576-", "bytes=2097152-")) for header in ranges)
    assert not part.exists()


def test_size_mismatch_is_rejected(db_env, tmp_path):
    from cadd_fold.databases.download import DownloadError, DownloadSettings, download

    server = db_env["server"]
    (server.root / "blob.bin").write_bytes(b"x" * 100)
    with pytest.raises(DownloadError, match="upstream file changed"):
        download(f"{server.url}/blob.bin", tmp_path / "blob.bin", expected_size=99, settings=DownloadSettings())


def test_file_recipe_verifies_pinned_digest(db_env):
    make, custom = db_env["make"], db_env["custom"]
    upstream = db_env["server"].root
    (upstream / "weights.pt").write_bytes(b"parameters")
    good = __import__("hashlib").sha256(b"parameters").hexdigest()
    config = make(
        [custom("w", "1", "weights.pt", "weights.pt", role="weights", recipe="file", sha256=good)],
        colabfold_env_pack_path=None,
    )
    _, result = _run(config)
    assert result.status == JobStatus.COMPLETED, result.metrics
    installed = config.databases_dir / "w_1"
    assert (installed / "weights.pt").read_bytes() == b"parameters"
    assert (installed / "weights.pt.sha256").read_text().split()[0] == good
    _, bad = _run(make([custom("w", "2", "weights.pt", "weights.pt", role="weights", recipe="file", sha256="0" * 64)],
                       colabfold_env_pack_path=None))
    assert bad.status == JobStatus.FAILED and "catalogue pins" in bad.metrics["error"]


def test_dry_run_downloads_nothing(db_env):
    make, custom = db_env["make"], db_env["custom"]
    config = make([custom("u", "a", "uniref_a.db.tar.gz", "uniref_a_db")], dry_run=True)
    _, result = _run(config)
    assert result.status == JobStatus.COMPLETED
    report = json.loads(Path(result.paths["install_report"]).read_text())
    entry = report["entries"][0]
    assert entry["installed"] is False and entry["archives"][0]["upstream"]["size_matches_catalog"]
    assert entry["download_bytes"] == entry["archives"][0]["size_bytes"]
    assert not any(method == "GET" for method, _, _ in db_env["server"].requests)
    assert not (config.archive_dir / "uniref_a.db.tar.gz").exists()


def test_lock_held_by_live_process_and_stale_reclaim(tmp_path):
    import socket

    from cadd_fold.locks import LockedError, exclusive_lock

    lock = tmp_path / "x.lock"
    lock.write_text(json.dumps({"host": socket.gethostname(), "pid": os.getppid(), "job_id": "other"}))
    with pytest.raises(LockedError, match="other"), exclusive_lock(lock, {"job_id": "me"}):
        pass
    lock.write_text(json.dumps({"host": socket.gethostname(), "pid": 2**22 + 12345, "job_id": "dead"}))
    with exclusive_lock(lock, {"job_id": "me"}):
        assert json.loads(lock.read_text())["job_id"] == "me"
    assert not lock.exists()


def test_installs_on_shares_that_reject_metadata_changes(db_env, monkeypatch):
    """CIFS/SMB: chmod/utime/copystat fail on shared paths; content copies must suffice."""
    import shutil

    from cadd_fold.databases import install

    make, custom, root = db_env["make"], db_env["custom"], db_env["root"]
    shared = (root / "archives", root / "databases")

    def rejecting(original):
        def wrapper(path, *args, **kwargs):
            if any(str(path).startswith(str(prefix)) for prefix in shared):
                raise PermissionError(1, "Operation not permitted", str(path))
            return original(path, *args, **kwargs)

        return wrapper

    monkeypatch.setattr(os, "chmod", rejecting(os.chmod))
    monkeypatch.setattr(os, "utime", rejecting(os.utime))
    monkeypatch.setattr(shutil, "copystat", lambda *a, **k: (_ for _ in ()).throw(PermissionError("copystat")))
    commands = []
    original_popen = install.subprocess.Popen

    def recording_popen(command, *args, **kwargs):
        commands.append(command)
        return original_popen(command, *args, **kwargs)

    monkeypatch.setattr(install.subprocess, "Popen", recording_popen)
    upstream = db_env["server"].root
    (upstream / "weights.pt").write_bytes(b"parameters")
    config = make([
        custom("u", "a", "uniref_a.db.tar.gz", "uniref_a_db"),
        custom("w", "1", "weights.pt", "weights.pt", role="weights", recipe="file"),
    ])
    _, result = _run(config)
    assert result.status == JobStatus.COMPLETED, result.metrics
    tar = next(command for command in commands if command[0] == "tar" and "-f" in command and "-" in command)
    assert {"--no-same-owner", "--no-same-permissions", "-m"} <= set(tar)


def test_free_space_reserve_stops_extraction(db_env, monkeypatch):
    from cadd_fold.databases import install

    monkeypatch.setattr(install, "_free_bytes", lambda path: 0)
    config = db_env["make"]([db_env["custom"]("u", "a", "uniref_a.db.tar.gz", "uniref_a_db")],
                            free_space_reserve_gib=1)
    _, result = _run(config)
    assert result.status == JobStatus.FAILED and "free-space reserve" in result.metrics["error"]
    assert not (config.databases_dir / "u_a").exists()
    assert not (config.databases_dir / "active.json").exists()


def test_corrupt_archive_is_quarantined_and_downloaded_again(db_env):
    server = db_env["server"]
    (server.root / "broken.tar.gz").write_bytes(b"this is not gzip data" * 100)
    config = db_env["make"]([db_env["custom"]("u", "a", "broken.tar.gz", "uniref_a_db")])
    _, result = _run(config)
    assert result.status == JobStatus.FAILED and "downloaded again" in result.metrics["error"]
    assert not (config.archive_dir / "broken.tar.gz").exists()
    assert not Path(f"{config.archive_dir}/broken.tar.gz.sha256").exists()
    assert list(config.archive_dir.glob("broken.tar.gz.corrupt-*"))
    gets = sum(1 for method, path, _ in server.requests if method == "GET" and path.endswith("broken.tar.gz"))
    _run(db_env["make"]([db_env["custom"]("u", "a", "broken.tar.gz", "uniref_a_db")]))
    assert sum(1 for method, path, _ in server.requests if method == "GET" and path.endswith("broken.tar.gz")) > gets


def test_interrupted_fasta_build_resumes(db_env, monkeypatch):
    import gzip

    make, custom = db_env["make"], db_env["custom"]
    (db_env["server"].root / "seqs.fasta.gz").write_bytes(gzip.compress(b">a\nMKV\n>b\nMKL\n"))
    entry = custom("pdb", "t", "seqs.fasta.gz", "pdb_t", role="templates", recipe="mmseqs_fasta")
    monkeypatch.setenv("FAKE_MMSEQS_FAIL", "makepaddedseqdb")
    _, failed = _run(make([entry]))
    assert failed.status == JobStatus.FAILED
    staging = make([entry]).databases_dir / ".staging" / "pdb_t"
    assert (staging / "pdb_t_tmp.dbtype").is_file() and not (staging / ".built-pdb_t").exists()
    monkeypatch.delenv("FAKE_MMSEQS_FAIL")
    _, resumed = _run(make([entry]))
    assert resumed.status == JobStatus.COMPLETED, resumed.metrics
    manifest = json.loads((make([entry]).databases_dir / "pdb_t" / "install_manifest.json").read_text())
    assert manifest["gpu_compatible"] is True
    assert not any(name.startswith(".") for name in manifest["files"])


def test_full_databases_volume_is_not_a_work_dir_problem(db_env, monkeypatch):
    from cadd_fold.databases import install

    make, custom, root = db_env["make"], db_env["custom"], db_env["root"]
    monkeypatch.setenv("FAKE_MMSEQS_ENOSPC", "createindex")
    staging_root = root / "databases"
    monkeypatch.setattr(
        install, "_free_bytes", lambda path: 0 if str(path).startswith(str(staging_root)) else 10**12
    )
    _, result = _run(make([custom("u", "a", "uniref_a.db.tar.gz", "uniref_a_db", index="cpu")]))
    assert result.status == JobStatus.FAILED and "databases volume" in result.metrics["error"]
    assert sum(1 for call in _calls(root) if call[0] == "createindex") == 1


def test_leased_locks_expire_across_hosts(tmp_path):
    from datetime import datetime, timedelta, timezone

    from cadd_fold.locks import LockedError, exclusive_lock

    lock = tmp_path / "x.lock"
    fresh = datetime.now(timezone.utc).isoformat()
    lock.write_text(json.dumps({"host": "other-node", "pid": 1, "job_id": "remote", "heartbeat_at": fresh,
                                "lease_seconds": 900}))
    with pytest.raises(LockedError, match="remote"), exclusive_lock(lock, {"job_id": "me"}):
        pass
    expired = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    lock.write_text(json.dumps({"host": "other-node", "pid": 1, "job_id": "killed", "heartbeat_at": expired,
                                "lease_seconds": 900}))
    with exclusive_lock(lock, {"job_id": "me"}, heartbeat_seconds=0.05):
        first = json.loads(lock.read_text())
        assert first["job_id"] == "me" and first["token"]
        import time

        time.sleep(0.2)
        assert json.loads(lock.read_text())["heartbeat_at"] > first["heartbeat_at"]
    assert not lock.exists()


def test_parameters_are_downloaded_into_their_installation(db_env):
    """Model parameters never occupy archive_dir; databases still keep their archive."""
    make, custom = db_env["make"], db_env["custom"]
    upstream = db_env["server"].root
    (upstream / "weights.pt").write_bytes(b"parameters")
    config = make(
        [
            custom("u", "a", "uniref_a.db.tar.gz", "uniref_a_db"),
            custom("w", "1", "weights.pt", "weights.pt", role="weights", recipe="file"),
        ]
    )
    _, result = _run(config)
    assert result.status == JobStatus.COMPLETED, result.metrics

    # The processed database keeps its archive: re-extraction must not re-download.
    assert (config.archive_dir / "uniref_a.db.tar.gz").is_file()
    assert (config.archive_dir / "uniref_a.db.tar.gz.sha256").is_file()

    # The parameter file exists exactly once, in its installation.
    installed = config.databases_dir / "w_1" / "weights.pt"
    assert installed.read_bytes() == b"parameters"
    assert not (config.archive_dir / "weights.pt").exists()
    manifest = json.loads((config.databases_dir / "w_1" / "install_manifest.json").read_text())
    assert manifest["details"]["obtained"] == {"weights.pt": "downloaded"}
    assert manifest["archives"][0]["path"] == str(installed)
    # Sidecar and download record are published with the file.
    assert (config.databases_dir / "w_1" / "weights.pt.download.json").is_file()
    assert (config.databases_dir / "w_1" / "weights.pt.sha256").read_text().split()[0] == manifest["archives"][0][
        "sha256"
    ]
    # No transfer state or advisory lock is published inside the installation.
    assert sorted(p.name for p in (config.databases_dir / "w_1").iterdir()) == [
        "READY",
        "install_manifest.json",
        "weights.pt",
        "weights.pt.download.json",
        "weights.pt.sha256",
    ]


def test_parameter_download_resumes_in_the_installation(db_env):
    """An interrupted parameter download resumes instead of restarting."""
    import hashlib

    make, custom = db_env["make"], db_env["custom"]
    upstream = db_env["server"].root
    payload = b"parameters" * 2048
    (upstream / "weights.pt").write_bytes(payload)
    config = make(
        [custom("w", "1", "weights.pt", "weights.pt", role="weights", recipe="file")],
        colabfold_env_pack_path=None,
    )
    staging = config.databases_dir / ".staging" / "w_1"
    staging.mkdir(parents=True)
    (staging / "weights.pt").write_bytes(payload)
    requests_before = len(db_env["server"].requests)
    _, result = _run(config)
    assert result.status == JobStatus.COMPLETED, result.metrics
    manifest = json.loads((config.databases_dir / "w_1" / "install_manifest.json").read_text())
    assert manifest["details"]["obtained"] == {"weights.pt": "staged"}
    assert manifest["archives"][0]["sha256"] == hashlib.sha256(payload).hexdigest()
    # The staged file was adopted and hashed, never fetched again.
    assert not any(
        method == "GET" for method, _, _ in db_env["server"].requests[requests_before:]
    )


def test_manually_provided_parameter_file_is_adopted(db_env):
    """A file already in archive_dir is taken over rather than downloaded again."""
    import hashlib

    make, custom = db_env["make"], db_env["custom"]
    upstream = db_env["server"].root
    payload = b"parameters"
    (upstream / "weights.pt").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    config = make(
        [custom("w", "1", "weights.pt", "weights.pt", role="weights", recipe="file")],
        colabfold_env_pack_path=None,
    )
    config.archive_dir.mkdir(parents=True)
    archive = config.archive_dir / "weights.pt"
    archive.write_bytes(payload)
    Path(f"{archive}.sha256").write_text(f"{digest}  weights.pt\n")
    inode = archive.stat().st_ino
    requests_before = len(db_env["server"].requests)

    _, result = _run(config)
    assert result.status == JobStatus.COMPLETED, result.metrics
    installed = config.databases_dir / "w_1" / "weights.pt"
    # Renamed, not copied: the provided inode is the installed file.
    assert installed.stat().st_ino == inode
    assert not archive.exists() and not Path(f"{archive}.sha256").exists()
    manifest = json.loads((config.databases_dir / "w_1" / "install_manifest.json").read_text())
    assert manifest["details"]["obtained"] == {"weights.pt": "adopted"}
    assert str(config.archive_dir) in manifest["archives"][0]["source"]
    assert not any(
        method == "GET" for method, _, _ in db_env["server"].requests[requests_before:]
    )


def test_adopting_a_parameter_file_falls_back_to_a_verified_copy(db_env, monkeypatch):
    """A rename over a filesystem boundary (EXDEV) still installs the file."""
    import errno
    import hashlib

    from cadd_fold.databases import install

    make, custom = db_env["make"], db_env["custom"]
    upstream = db_env["server"].root
    payload = b"parameters"
    (upstream / "weights.pt").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    original = os.replace

    def crossing(source, destination, *args, **kwargs):
        if str(source).endswith(("weights.pt", "weights.pt.sha256")):
            raise OSError(errno.EXDEV, "Invalid cross-device link", str(source))
        return original(source, destination, *args, **kwargs)

    config = make(
        [custom("w", "1", "weights.pt", "weights.pt", role="weights", recipe="file")],
        colabfold_env_pack_path=None,
    )
    config.archive_dir.mkdir(parents=True)
    archive = config.archive_dir / "weights.pt"
    archive.write_bytes(payload)
    Path(f"{archive}.sha256").write_text(f"{digest}  weights.pt\n")
    monkeypatch.setattr(install.os, "replace", crossing)

    _, result = _run(config)
    assert result.status == JobStatus.COMPLETED, result.metrics
    installed = config.databases_dir / "w_1" / "weights.pt"
    assert installed.read_bytes() == payload
    assert not archive.exists(), "the source must not be left behind after a fallback copy"
    assert json.loads(
        (config.databases_dir / "w_1" / "install_manifest.json").read_text()
    )["details"]["obtained"] == {"weights.pt": "adopted"}


def test_dry_run_reports_installed_parameters_as_local(db_env):
    """A published parameter file is not reported as pending download."""
    make, custom = db_env["make"], db_env["custom"]
    upstream = db_env["server"].root
    (upstream / "weights.pt").write_bytes(b"parameters")
    entry = custom("w", "1", "weights.pt", "weights.pt", role="weights", recipe="file")
    installed = make([entry], colabfold_env_pack_path=None)
    _, result = _run(installed)
    assert result.status == JobStatus.COMPLETED, result.metrics

    _, result = _run(
        make(
            [entry],
            colabfold_env_pack_path=None,
            archive_dir=installed.archive_dir,
            databases_dir=installed.databases_dir,
            dry_run=True,
        )
    )
    assert result.status == JobStatus.COMPLETED
    report = json.loads(Path(result.paths["install_report"]).read_text())["entries"][0]
    assert report["installed"] is True
    assert report["keep_archive"] is False
    assert report["archives"][0]["local"] is True and report["archives"][0]["local_verified"] is True
    assert report["download_bytes"] == 0
