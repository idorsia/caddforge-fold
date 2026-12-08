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


#: Fake engine packs: distribution, default version, console script and fake implementation.
FAKE_ENGINES = {
    "openfold3": ("openfold3", "0.5.1", "run_openfold", "fake_openfold.py"),
    "boltz": ("boltz-community", "2.15.2", "boltz", "fake_boltz.py"),
    "rf3": ("rc-foundry", "1.0.0", "rf3", "fake_rf3.py"),
}


def build_engine_pack(
    tmp_path: Path, *, version: str | None = None, name: str = "of3.tar.gz", marker: str = "",
    engine: str = "openfold3",
) -> Path:
    """conda-pack-like archive whose interpreter is the test interpreter."""
    distribution, default_version, script, fake = FAKE_ENGINES[engine]
    version = version or default_version
    prefix = tmp_path / f"pack_{engine}_{version}"
    bin_dir, site = prefix / "bin", prefix / "site"
    bin_dir.mkdir(parents=True)
    (prefix / "marker.txt").write_text(marker)
    # Installed dist-info directories use the normalized (underscore) project name.
    info = site / f"{distribution.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {distribution}\nVersion: {version}\n")
    for helper in (fake, "fake_structures.py"):
        shutil.copyfile(HERE / helper, site / helper)
    root = 'ROOT="$(cd "$(dirname "$0")/.." && pwd)"'
    (bin_dir / "python").write_text(
        f'#!/bin/sh\n{root}\nPYTHONPATH="$ROOT/site" exec "{sys.executable}" "$@"\n'
    )
    (bin_dir / script).write_text(
        f'#!/bin/sh\n{root}\nexec "$ROOT/bin/python" "$ROOT/site/{fake}" "$@"\n'
    )
    for item in bin_dir.iterdir():
        item.chmod(0o755)
    archive = tmp_path / name
    with tarfile.open(archive, "w:gz") as handle:
        for path in sorted(prefix.rglob("*")):
            handle.add(path, arcname=str(path.relative_to(prefix)), recursive=False)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    Path(f"{archive}.sha256").write_text(f"{digest}  {archive.name}\n")
    return archive


def build_mols_archive(path: Path) -> Path:
    """Tar archive shaped like Boltz's mols.tar (top-level ``mols/`` directory)."""
    import io

    with tarfile.open(path, "w") as handle:
        for member, data in (("mols/ALA.pkl", b"fake ccd ala"), ("mols/LIG.pkl", b"fake ccd lig")):
            info = tarfile.TarInfo(member)
            info.size = len(data)
            handle.addfile(info, io.BytesIO(data))
    return path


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


def write_template(
    path: Path,
    sequence: str = SEQUENCE,
    *,
    first: int = 1,
    missing: tuple[int, ...] = (),
    mutations: dict[int, str] | None = None,
    offset: int = 100,
    other_chain: str | None = None,
    hetero: bool = True,
) -> Path:
    """Template structure of ``sequence[first-1:]`` (author numbering shifted by ``offset``).

    Args:
        path: Output ``.pdb`` or ``.cif``.
        sequence: Declared sequence the template is derived from.
        first: First one-based declared position present (N-terminal truncation).
        missing: Declared positions left unresolved.
        mutations: Declared position to substituted one-letter code.
        offset: Added to author residue numbers (templates rarely share numbering).
        other_chain: Sequence of a second protein chain ``B``.
        hetero: Add a water and a ligand residue that normalization must drop.
    """
    import gemmi
    from fake_structures import THREE

    mutations = mutations or {}
    structure = gemmi.Structure()
    structure.name = "TPL1"
    model = gemmi.Model(1)

    def chain_of(name: str, letters: str, positions: list[int], y: float) -> gemmi.Chain:
        chain = gemmi.Chain(name)
        for position in positions:
            residue = gemmi.Residue()
            residue.name = THREE[mutations.get(position, letters[position - 1]) if name == "A" else letters[position - 1]]
            residue.seqid = gemmi.SeqId(position + offset, " ")
            residue.entity_type = gemmi.EntityType.Polymer
            for index, (atom_name, element) in enumerate((("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"), ("H", "H"))):
                atom = gemmi.Atom()
                atom.name, atom.element = atom_name, gemmi.Element(element)
                atom.pos = gemmi.Position(3.8 * position + 0.9 * index, y, 0.0)
                residue.add_atom(atom)
            chain.add_residue(residue)
        return chain

    positions = [p for p in range(first, len(sequence) + 1) if p not in missing]
    chain = chain_of("A", sequence, positions, 0.0)
    if hetero:
        for name, element in (("HOH", "O"), ("SO4", "S")):
            residue = gemmi.Residue()
            residue.name, residue.seqid = name, gemmi.SeqId(900 + len(chain), " ")
            residue.het_flag = "H"
            atom = gemmi.Atom()
            atom.name, atom.element, atom.pos = element, gemmi.Element(element), gemmi.Position(0, 5, 5)
            residue.add_atom(atom)
            chain.add_residue(residue)
    model.add_chain(chain)
    if other_chain:
        model.add_chain(chain_of("B", other_chain, list(range(1, len(other_chain) + 1)), 30.0))
    structure.add_model(model)
    structure.setup_entities()
    if path.suffix == ".pdb":
        structure.write_pdb(str(path))
    else:
        structure.make_mmcif_document().write_file(str(path))
    return path


@pytest.fixture
def predict_inputs(tmp_path):
    """Everything a local fold/predict run needs, with the fake engines."""
    checkpoint = tmp_path / "of3-ob-test.pt"
    checkpoint.write_bytes(b"fake parameters")
    boltz = tmp_path / "boltz2"
    boltz.mkdir()
    (boltz / "boltz2_conf.ckpt").write_bytes(b"fake boltz parameters")
    (boltz / "boltz2_aff.ckpt").write_bytes(b"fake boltz affinity parameters")
    rf3 = tmp_path / "rf3_test.ckpt"
    rf3.write_bytes(b"fake rf3 parameters")
    return {
        "pack": build_engine_pack(tmp_path),
        "checkpoint": checkpoint,
        "boltz_pack": build_engine_pack(tmp_path, engine="boltz", name="boltz.tar.gz"),
        "boltz_checkpoint": boltz / "boltz2_conf.ckpt",
        "boltz_affinity": boltz / "boltz2_aff.ckpt",
        "boltz_mols": build_mols_archive(boltz / "mols.tar"),
        "rf3_pack": build_engine_pack(tmp_path, engine="rf3", name="rf3.tar.gz"),
        "rf3_checkpoint": rf3,
        "ligands": write_ligands(tmp_path / "ligands.sdf"),
        "msa": write_a3m(tmp_path / "receptor_A.a3m"),
        "root": tmp_path,
    }


@pytest.fixture
def engine_entry(predict_inputs):
    """Engine settings of one fake engine (one seed, two samples)."""

    def make(engine: str = "openfold3", **overrides):
        paths = {
            "openfold3": {"env_pack_path": predict_inputs["pack"], "checkpoint_path": predict_inputs["checkpoint"]},
            "boltz": {
                "env_pack_path": predict_inputs["boltz_pack"],
                "checkpoint_path": predict_inputs["boltz_checkpoint"],
                "affinity_checkpoint_path": predict_inputs["boltz_affinity"],
                "mols_archive_path": predict_inputs["boltz_mols"],
            },
            "rf3": {"env_pack_path": predict_inputs["rf3_pack"], "checkpoint_path": predict_inputs["rf3_checkpoint"]},
        }[engine]
        return {"engine": engine, **paths, "seeds": [3], "diffusion_samples": 2, **overrides}

    return make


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
