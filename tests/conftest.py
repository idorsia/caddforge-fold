"""Shared fixtures: a fake OpenFold3 engine pack, ligands and MSAs."""

from __future__ import annotations

import hashlib
import shutil
import sys
import tarfile
from pathlib import Path

import pytest

HERE = Path(__file__).parent
SEQUENCE = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ"
LIGANDS = {
    "alanine_like": "C[C@H](N)C(=O)O",
    "phenol": "Oc1ccccc1",
    "acetamide_ammonium": "CC(=O)NCC[NH3+]",
}


def build_engine_pack(
    tmp_path: Path, *, version: str = "0.5.1", name: str = "of3.tar.gz", marker: str = ""
) -> Path:
    """conda-pack-like archive whose interpreter is the test interpreter."""
    prefix = tmp_path / f"pack_{version}"
    bin_dir, site = prefix / "bin", prefix / "site"
    bin_dir.mkdir(parents=True)
    (prefix / "marker.txt").write_text(marker)
    (site / f"openfold3-{version}.dist-info").mkdir(parents=True)
    (site / f"openfold3-{version}.dist-info" / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: openfold3\nVersion: {version}\n"
    )
    shutil.copyfile(HERE / "fake_openfold.py", site / "fake_openfold.py")
    root = 'ROOT="$(cd "$(dirname "$0")/.." && pwd)"'
    (bin_dir / "python").write_text(
        f'#!/bin/sh\n{root}\nPYTHONPATH="$ROOT/site" exec "{sys.executable}" "$@"\n'
    )
    (bin_dir / "run_openfold").write_text(
        f'#!/bin/sh\n{root}\nexec "$ROOT/bin/python" "$ROOT/site/fake_openfold.py" "$@"\n'
    )
    for script in bin_dir.iterdir():
        script.chmod(0o755)
    archive = tmp_path / name
    with tarfile.open(archive, "w:gz") as handle:
        for path in sorted(prefix.rglob("*")):
            handle.add(path, arcname=str(path.relative_to(prefix)), recursive=False)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    Path(f"{archive}.sha256").write_text(f"{digest}  {archive.name}\n")
    return archive


def build_tool_pack(tmp_path: Path, *, name: str = "colabfold.tar.gz") -> Path:
    """conda-pack-like ColabFold environment with the fake MMseqs2."""
    prefix = tmp_path / "pack_colabfold"
    bin_dir, site = prefix / "bin", prefix / "site"
    bin_dir.mkdir(parents=True)
    site.mkdir()
    shutil.copyfile(HERE / "fake_mmseqs.py", site / "fake_mmseqs.py")
    shutil.copytree(HERE / "fake_colabfold", site, dirs_exist_ok=True)
    (prefix / "share" / "mmseqs2").mkdir(parents=True)
    (prefix / "share" / "mmseqs2" / "RELEASE").write_text("release=20-ae60e\nasset=fake\n")
    root = 'ROOT="$(cd "$(dirname "$0")/.." && pwd)"'
    (bin_dir / "python").write_text(f'#!/bin/sh\n{root}\nPYTHONPATH="$ROOT/site" exec "{sys.executable}" "$@"\n')
    (bin_dir / "mmseqs").write_text(f'#!/bin/sh\n{root}\nexec "$ROOT/bin/python" "$ROOT/site/fake_mmseqs.py" "$@"\n')
    for script in bin_dir.iterdir():
        script.chmod(0o755)
    archive = tmp_path / name
    with tarfile.open(archive, "w:gz") as handle:
        for path in sorted(prefix.rglob("*")):
            handle.add(path, arcname=str(path.relative_to(prefix)), recursive=False)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    Path(f"{archive}.sha256").write_text(f"{digest}  {archive.name}\n")
    return archive


def build_prebuilt_archive(path: Path, db_name: str, *, gpu: bool = True, nested: str = "") -> Path:
    """Tar archive with a ColabFold-style profile database (fake contents)."""
    import io

    flag = (8 << 16) if gpu else 0
    files: dict[str, bytes] = {}
    for component, dbtype in ((db_name, 2 | flag), (f"{db_name}_h", 12), (f"{db_name}_seq", 0),
                              (f"{db_name}_aln", 5), (f"{db_name}_seq_h", 12)):
        files[component] = f"{component} data".encode()
        files[f"{component}.index"] = b"0\t0\t10\n"
        files[f"{component}.dbtype"] = dbtype.to_bytes(4, "little")
    files[f"{db_name}_mapping"] = b"1\t9606\n"
    files[f"{db_name}_taxonomy"] = b"taxonomy"
    with tarfile.open(path, "w:gz") as handle:
        for member, data in files.items():
            info = tarfile.TarInfo(f"{nested}{member}")
            info.size = len(data)
            handle.addfile(info, io.BytesIO(data))
    return path


class RangeServer:
    """Threaded HTTP server with HEAD, byte ranges and request accounting."""

    def __init__(self, root: Path):
        import http.server
        import threading

        self.root = root
        self.requests: list[tuple[str, str, str | None]] = []
        self.fail_ranges = 0
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):  # silence
                pass

            def _file(self) -> Path | None:
                path = server.root / self.path.lstrip("/")
                return path if path.is_file() else None

            def do_HEAD(self):
                server.requests.append(("HEAD", self.path, None))
                path = self._file()
                if path is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(path.stat().st_size))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("ETag", '"v1"')
                self.end_headers()

            def do_GET(self):
                header = self.headers.get("Range")
                server.requests.append(("GET", self.path, header))
                path = self._file()
                if path is None:
                    self.send_error(404)
                    return
                data = path.read_bytes()
                if header:
                    if server.fail_ranges > 0:
                        server.fail_ranges -= 1
                        self.send_error(503)
                        return
                    start, end = (int(v) for v in header.split("=", 1)[1].split("-"))
                    body = data[start : end + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                else:
                    body = data
                    self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def range_server(tmp_path, monkeypatch):
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    root = tmp_path / "upstream"
    root.mkdir()
    server = RangeServer(root)
    yield server
    server.close()


def write_ligands(path: Path, ligands: dict[str, str] = LIGANDS) -> Path:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    writer = Chem.SDWriter(str(path))
    for index, (name, smiles) in enumerate(ligands.items()):
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(molecule, randomSeed=7 + index)
        molecule.SetProp("_Name", name)
        writer.write(molecule)
    writer.close()
    return path


def write_a3m(path: Path, sequence: str = SEQUENCE) -> Path:
    homolog = sequence[:10] + "A" * 3 + sequence[13:]
    path.write_text(f"#{len(sequence)}\t1\n>101\n{sequence}\n>homolog\n{homolog}\n")
    return path


@pytest.fixture
def predict_inputs(tmp_path):
    """Everything a local fold/predict run needs, with the fake engine."""
    checkpoint = tmp_path / "of3-ob-test.pt"
    checkpoint.write_bytes(b"fake parameters")
    return {
        "pack": build_engine_pack(tmp_path),
        "checkpoint": checkpoint,
        "ligands": write_ligands(tmp_path / "ligands.sdf"),
        "msa": write_a3m(tmp_path / "receptor_A.a3m"),
        "root": tmp_path,
    }


@pytest.fixture
def predict_config(predict_inputs):
    from cadd_fold.predict import PredictConfig

    root = predict_inputs["root"]

    def make(**overrides):
        values = {
            "protein_chains": [
                {"chain_ids": ["A"], "sequence": SEQUENCE, "unpaired_msa_path": predict_inputs["msa"]}
            ],
            "ligands_path": predict_inputs["ligands"],
            "pocket_residues": ["A:12", "A:15"],
            "engines": [
                {
                    "engine": "openfold3",
                    "env_pack_path": predict_inputs["pack"],
                    "checkpoint_path": predict_inputs["checkpoint"],
                    "seeds": [3],
                    "diffusion_samples": 2,
                }
            ],
            "environment_cache_dir": root / "env-cache",
            "run_directory": root / "run",
            "registry_path": root / "registry.sqlite",
            # Serial by default so monkeypatched module functions apply; see the parallel test.
            "qc": {"run_posebusters": False, "workers": 1},
        }
        values.update(overrides)
        return PredictConfig.model_validate(values)

    return make
