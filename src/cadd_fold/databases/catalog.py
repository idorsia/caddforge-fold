"""Catalogue of installable search databases and model parameters.

The catalogue is part of the package release: "latest" always means the newest
entry shipped here and is never resolved online at runtime. Sizes are the
published ``Content-Length`` values (upstream publishes no checksums for the
ColabFold archives); SHA-256 digests are computed once on download and recorded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

COLABFOLD_BASE_URL = "https://opendata.mmseqs.org/colabfold"
_BOLTZ_BASE_URL = (
    "https://huggingface.co/boltz-community/boltz-2/resolve/6fdef46d763fee7fbb83ca5501ccceff43b85607"
)

Recipe = Literal["mmseqs_prebuilt", "mmseqs_fasta", "file"]
Role = Literal["uniref", "environmental", "templates", "weights"]

RECIPES: tuple[str, ...] = ("mmseqs_prebuilt", "mmseqs_fasta", "file")
#: Recipes whose installation requires the ``colabfold`` environment pack (MMseqs2).
MMSEQS_RECIPES = frozenset({"mmseqs_prebuilt", "mmseqs_fasta"})


@dataclass(frozen=True)
class Archive:
    """One downloadable file.

    Attributes:
        filename: Name in ``archive_dir``.
        url: Source URL.
        size_bytes: Published size; ``None`` when unknown (custom entries).
        sha256: Published digest; ``None`` when upstream publishes none.
        members: Archive members to extract; empty extracts everything.
    """

    filename: str
    url: str
    size_bytes: int | None = None
    sha256: str | None = None
    members: tuple[str, ...] = ()


@dataclass(frozen=True)
class CatalogEntry:
    """One installable database version.

    Attributes:
        name: Database alias (key in ``active.json``).
        version: Upstream version label.
        role: Use of the database in MSA/template search or prediction.
        recipe: Installation recipe.
        archives: Files to download, in installation order.
        db_name: MMseqs2 database (or file) name after installation.
        gpu_compatible: Whether the installed database uses the padded layout
            required by MMseqs2-GPU (also searchable on CPUs).
        published: Upstream publication date (``Last-Modified``).
        licence: Licence statement for review; never inferred.
        sources: Upstream data sources.
        notes: Installation notes.
    """

    name: str
    version: str
    role: Role
    recipe: Recipe
    archives: tuple[Archive, ...]
    db_name: str
    gpu_compatible: bool = True
    published: str = ""
    licence: str = ""
    sources: tuple[str, ...] = ()
    notes: str = ""
    deprecated: bool = False

    @property
    def entry_id(self) -> str:
        """Directory name of the installed version."""
        return f"{self.name}_{self.version}"

    def to_dict(self) -> dict[str, object]:
        """JSON-serializable description (for manifests and dry runs)."""
        return {
            "name": self.name,
            "version": self.version,
            "role": self.role,
            "recipe": self.recipe,
            "db_name": self.db_name,
            "gpu_compatible": self.gpu_compatible,
            "published": self.published,
            "licence": self.licence,
            "sources": list(self.sources),
            "notes": self.notes,
            "archives": [
                {"filename": a.filename, "url": a.url, "size_bytes": a.size_bytes, "sha256": a.sha256,
                 "members": list(a.members)}
                for a in self.archives
            ],
        }


def _cf(filename: str, size: int, **kwargs) -> Archive:
    return Archive(filename=filename, url=f"{COLABFOLD_BASE_URL}/{filename}", size_bytes=size, **kwargs)


_UNIREF_LICENCE = "CC BY 4.0 (UniProt UniRef); verify current UniProt terms"
_ENV_LICENCE = "Review required: aggregate of upstream metagenomic resources with their own terms"

CATALOG: tuple[CatalogEntry, ...] = (
    CatalogEntry(
        name="uniref30",
        version="2601",
        role="uniref",
        recipe="mmseqs_prebuilt",
        archives=(_cf("uniref30_2601.db.tar.gz", 142_924_026_818),),
        db_name="uniref30_2601_db",
        published="2026-08-18",
        licence=_UNIREF_LICENCE,
        sources=("UniRef30 2026_01 (UniProt, clustered with HH-suite)",),
        notes="Prebuilt MMseqs2 profile database (padded; CPU and GPU search).",
    ),
    CatalogEntry(
        name="uniref30",
        version="2302",
        role="uniref",
        recipe="mmseqs_prebuilt",
        archives=(
            _cf("uniref30_2302.db.tar.gz", 106_729_528_496),
            # Rebuilt taxonomy/pairing files (ColabFold MSA server history, 2025-08-04).
            _cf("uniref30_2302_newtaxonomy.tar.gz", 1_975_608_472),
        ),
        db_name="uniref30_2302_db",
        published="2025-04-10",
        licence=_UNIREF_LICENCE,
        sources=("UniRef30 2023_02 (UniProt, clustered with HH-suite)",),
        notes="Previous default of ColabFold 1.5/1.6; kept for regression comparisons.",
        deprecated=True,
    ),
    CatalogEntry(
        name="colabfold_envdb",
        version="2023",
        role="environmental",
        recipe="mmseqs_prebuilt",
        archives=(_cf("colabfold_envdb_2023.tar.gz", 185_955_001_229),),
        # Unlike older releases the database basename has no "_db" suffix.
        db_name="colabfold_envdb_2023",
        published="2025-04-09",
        licence=_ENV_LICENCE,
        sources=("ColabFold environmental database 2023 (see ColabFold database history)",),
        notes=(
            "Prebuilt MMseqs2 database (no TSV conversion). Its member list is not "
            "published; the installer verifies the profile layout and padded flag."
        ),
    ),
    CatalogEntry(
        name="colabfold_envdb",
        version="202108",
        role="environmental",
        recipe="mmseqs_prebuilt",
        archives=(_cf("colabfold_envdb_202108.db.tar.gz", 128_576_661_224),),
        db_name="colabfold_envdb_202108_db",
        published="2025-04-10",
        licence=_ENV_LICENCE,
        sources=("BFD", "MGnify", "MetaEuk", "SMAG", "TOPAZ", "MGV", "GPD"),
        notes="Previous default; kept for regression comparisons.",
        deprecated=True,
    ),
    CatalogEntry(
        name="pdb100",
        version="230517",
        role="templates",
        recipe="mmseqs_fasta",
        archives=(
            _cf("pdb100_230517.fasta.gz", 28_432_889),
            _cf(
                "pdb100_foldseek_230517.tar.gz",
                19_189_110_724,
                members=("pdb100_a3m.ffdata", "pdb100_a3m.ffindex"),
            ),
        ),
        db_name="pdb100_230517",
        published="2025-07-20",
        licence="PDB data CC0 1.0 (wwPDB); verify current terms",
        sources=("RCSB PDB 100% sequence clusters, 2023-05-17",),
        notes="Template search database (padded); mmCIF files are not part of this entry.",
    ),
    CatalogEntry(
        name="openfold3_weights",
        version="of3-ob-2025-06-30-174k",
        role="weights",
        recipe="file",
        archives=(
            Archive(
                filename="of3-ob-2025-06-30-174k.pt",
                url="https://openfold3-data.s3.amazonaws.com/openfold3-parameters/of3-ob-2025-06-30-174k.pt",
                size_bytes=2_287_872_989,
                sha256="bd43301c011d5f87580d3e8b548658869433e4488399feb03035ba248f8e29e4",
            ),
        ),
        db_name="of3-ob-2025-06-30-174k.pt",
        gpu_compatible=False,
        published="2025-06-30",
        licence="See the OpenFold3 parameter licence (review before use)",
        sources=("OpenFold3 OpenBind-0 parameters",),
        notes="Model parameters for fold/predict (checkpoint_path).",
    ),
    CatalogEntry(
        name="boltz2_weights",
        version="hf-6fdef46d",
        role="weights",
        recipe="file",
        archives=(
            # Pinned Hugging Face revision; digests are the published LFS SHA-256 values.
            Archive(
                filename="boltz2_conf.ckpt",
                url=f"{_BOLTZ_BASE_URL}/boltz2_conf.ckpt",
                size_bytes=2_286_561_469,
                sha256="090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1",
            ),
            Archive(
                filename="boltz2_aff.ckpt",
                url=f"{_BOLTZ_BASE_URL}/boltz2_aff.ckpt",
                size_bytes=2_062_139_170,
                sha256="dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e",
            ),
            Archive(
                filename="mols.tar",
                url=f"{_BOLTZ_BASE_URL}/mols.tar",
                size_bytes=1_855_662_080,
                sha256="39e076d96dbec6b4e86982bbda16f3a53a2a60c9bdc17828d88f6f9a0c7d1fd7",
            ),
        ),
        db_name="boltz2_conf.ckpt",
        gpu_compatible=False,
        published="2025-06-06",
        licence="MIT (boltz-community/boltz-2 model card); review before use",
        sources=("Boltz-2 structure, affinity and CCD molecule files (boltz-community Hugging Face mirror)",),
        notes=(
            "Boltz engine assets for fold/predict: checkpoint_path (boltz2_conf.ckpt), "
            "affinity_checkpoint_path (boltz2_aff.ckpt) and mols_archive_path (mols.tar)."
        ),
    ),
    CatalogEntry(
        name="rf3_weights",
        version="rf3-foundry-01-24-latest",
        role="weights",
        recipe="file",
        archives=(
            Archive(
                filename="rf3_foundry_01_24_latest_remapped.ckpt",
                url="https://files.ipd.uw.edu/pub/rf3/rf3_foundry_01_24_latest_remapped.ckpt",
                size_bytes=3_038_876_446,
            ),
        ),
        db_name="rf3_foundry_01_24_latest_remapped.ckpt",
        gpu_compatible=False,
        published="2025-12-03",
        licence="BSD-3-Clause (rc-foundry LICENSE.md covers code and weights); review before use",
        sources=("RoseTTAFold3 'latest' parameters, training cutoff 2024-01 (Institute for Protein Design)",),
        notes="RF3 engine checkpoint_path. Upstream publishes no digest; SHA-256 is computed on download.",
    ),
    CatalogEntry(
        name="rf3_weights",
        version="rf3-foundry-09-21-preprint",
        role="weights",
        recipe="file",
        archives=(
            Archive(
                filename="rf3_foundry_09_21_preprint_remapped.ckpt",
                url="https://files.ipd.uw.edu/pub/rf3/rf3_foundry_09_21_preprint_remapped.ckpt",
                size_bytes=3_039_286_562,
            ),
        ),
        db_name="rf3_foundry_09_21_preprint_remapped.ckpt",
        gpu_compatible=False,
        published="2025-12-03",
        licence="BSD-3-Clause (rc-foundry LICENSE.md covers code and weights); review before use",
        sources=("RoseTTAFold3 benchmark parameters, training cutoff 2021-09 (Institute for Protein Design)",),
        notes="For benchmarks against models with a 2021-09 cutoff; not the default.",
        deprecated=True,
    ),
)


def find_entry(name: str, version: str) -> CatalogEntry | None:
    """Catalogue entry for ``name``/``version``."""
    for entry in CATALOG:
        if entry.name == name and entry.version == version:
            return entry
    return None


def latest(name: str) -> CatalogEntry:
    """Newest non-deprecated catalogue entry for ``name`` (first listed)."""
    for entry in CATALOG:
        if entry.name == name and not entry.deprecated:
            return entry
    raise KeyError(f"No catalogue entry for {name!r}")


def names() -> tuple[str, ...]:
    """Catalogued database aliases in catalogue order."""
    seen: list[str] = []
    for entry in CATALOG:
        if entry.name not in seen:
            seen.append(entry.name)
    return tuple(seen)
