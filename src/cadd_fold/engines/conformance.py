"""Conformance checks every cofolding-engine adapter must pass.

The checks encode the adapter contract of :mod:`cadd_fold.engines.base` that
``fold/predict`` and ``fold/cofoldia`` rely on, independent of the engine:

* settings: the ``engine`` discriminator matches the registry key, disabled
  entries need no paths, enabled entries name their pack and assets, and the
  ``show-config`` example exposes every field;
* inputs: every alignment and template the engine reads is a staged copy (never
  the source file), and an unsupported pocket constraint or template is
  reported, not dropped;
* invocations: one process for all seeds or one per seed as the capabilities
  declare, distinct output directories, and no MSA server or remote URL;
* outputs: parsed members are exactly a subset of the expected members, native
  ranking metrics are numeric, and sample indices are one-based;
* provenance: the fields campaign records and audits read.

Each check raises :class:`ConformanceError` with the violated rule. The test
suite runs every check for every registered engine against its fake engine, so
a new adapter is covered as soon as it is registered.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .base import BaseEngine, ComplexRequest, EngineCapabilities, RawPrediction
from .registry import ENGINES, example_settings
from .settings import EngineSettingsBase

#: Provenance keys every adapter must record.
REQUIRED_PROVENANCE = frozenset(
    {"engine", "assets", "seeds", "sample_meaning", "capabilities", "unsupported_inputs", "staged_msas"}
)
_REMOTE = re.compile(r"https?://", re.IGNORECASE)
_MSA_SERVER = re.compile(r"msa[_-]?server", re.IGNORECASE)


class ConformanceError(AssertionError):
    """An adapter violates the engine contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConformanceError(message)


def fake_environment(root: Path, executables: tuple[str, ...]) -> Any:
    """Minimal stand-in for an acquired environment pack (no subprocess is run).

    Args:
        root: Directory that plays the unpacked pack.
        executables: Console scripts the adapter resolves.

    Returns:
        object: Has the ``root``, ``bin_dir``, ``python`` and ``pack_path`` attributes adapters use.
    """
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name in ("python", *executables):
        (bin_dir / name).touch()
    return SimpleNamespace(root=root, bin_dir=bin_dir, python=bin_dir / "python", pack_path=root / "pack.tar.gz")


# ---------------------------------------------------------------------------------------- settings
def check_settings(engine_id: str, enabled: dict[str, Any]) -> EngineSettingsBase:
    """Settings-model rules.

    Args:
        engine_id: Registry key.
        enabled: Valid settings of an enabled engine (paths that exist).

    Returns:
        EngineSettingsBase: The validated enabled settings.
    """
    settings_cls, engine_cls = ENGINES[engine_id]
    _require(engine_cls.engine_id == engine_id, f"{engine_id}: adapter engine_id is {engine_cls.engine_id!r}")
    _require(bool(engine_cls.distribution), f"{engine_id}: adapter declares no distribution")
    _require(bool(engine_cls.supported_versions), f"{engine_id}: adapter declares no supported version")
    _require(settings_cls.model_fields["engine"].default == engine_id,
             f"{engine_id}: settings discriminator default differs from the registry key")
    disabled = settings_cls(enabled=False)
    _require(not disabled.enabled, f"{engine_id}: enabled: false does not disable the engine")
    try:
        settings_cls.model_validate({key: value for key, value in enabled.items() if key != "env_pack_path"})
    except ValueError:
        pass
    else:
        raise ConformanceError(f"{engine_id}: an enabled engine without env_pack_path validates")
    example = example_settings(engine_id)
    _require(set(example) == set(settings_cls.model_fields),
             f"{engine_id}: show-config example lacks {sorted(set(settings_cls.model_fields) - set(example))}")
    settings = settings_cls.model_validate(enabled)
    names = [asset.name for asset in settings.assets()]
    _require(bool(names) and len(set(names)) == len(names), f"{engine_id}: asset names must be unique and non-empty")
    _require(all(Path(asset.path).is_absolute() for asset in settings.assets()),
             f"{engine_id}: asset paths must be absolute")
    _require(settings.samples_per_seed() >= 1, f"{engine_id}: samples_per_seed must be at least 1")
    return settings


# ---------------------------------------------------------------------------------------- inputs
def check_inputs(engine: BaseEngine, requests: list[ComplexRequest], directory: Path) -> Path:
    """Input-writing rules; returns the main input path."""
    inputs = engine.write_inputs(requests, directory)
    _require(Path(inputs).exists(), f"{engine.engine_id}: write_inputs returned a missing path {inputs}")
    sources = {str(chain.unpaired_msa) for request in requests for chain in request.chains if chain.unpaired_msa}
    sources |= {str(chain.paired_msa) for request in requests for chain in request.chains if chain.paired_msa}
    written = "".join(path.read_text(errors="replace") for path in Path(directory).rglob("*")
                      if path.is_file() and path.suffix in {".json", ".yaml", ".yml", ".csv"})
    leaked = sorted(source for source in sources if source in written)
    _require(not leaked, f"{engine.engine_id}: native inputs reference source alignments directly: {leaked}")
    staged_sources = {str(item.source) for item in engine.staged_msas}
    _require(staged_sources <= sources, f"{engine.engine_id}: staged alignments not requested: "
                                        f"{sorted(staged_sources - sources)}")
    if any(request.use_msas for request in requests):
        _require(bool(engine.staged_msas), f"{engine.engine_id}: MSAs were supplied but none was staged")
    capabilities = engine.capabilities()
    _require(isinstance(capabilities, EngineCapabilities), f"{engine.engine_id}: capabilities() type")
    if any(request.pocket for request in requests) and not capabilities.pocket_constraint:
        _require(any("pocket" in note for note in engine.unsupported_inputs),
                 f"{engine.engine_id}: an unsupported pocket constraint was dropped without a note")
    check_templates(engine, requests, Path(directory), written)
    return Path(inputs)


def check_templates(engine: BaseEngine, requests: list[ComplexRequest], directory: Path, written: str) -> None:
    """Template rules: staged copies of the declared variant, never the user's file, never dropped silently."""
    templates = [template for request in requests for chain in request.chains for template in chain.templates]
    if not templates:
        return
    capabilities = engine.capabilities()
    if not capabilities.templates:
        _require(any("template" in note for note in engine.unsupported_inputs),
                 f"{engine.engine_id}: unsupported templates were dropped without a note")
        return
    _require(capabilities.template_variant in {"aligned", "identical"},
             f"{engine.engine_id}: unknown template variant {capabilities.template_variant!r}")
    sources = {str(template.source) for template in templates}
    sources |= {str(path) for template in templates for path in template.files.values()}
    leaked = sorted(source for source in sources if source in written)
    _require(not leaked, f"{engine.engine_id}: native inputs reference unstaged template files: {leaked}")
    staged = {record["staged"] for record in engine.staged_templates}
    _require(bool(staged), f"{engine.engine_id}: templates were supplied but none was staged")
    _require(all(name in written for name in staged), f"{engine.engine_id}: staged templates are not referenced")
    _require(all(record["variant"] == capabilities.template_variant for record in engine.staged_templates),
             f"{engine.engine_id}: staged a template variant other than {capabilities.template_variant}")
    _require(all(any(directory.rglob(name)) for name in staged),
             f"{engine.engine_id}: staged templates are outside the input tree")


# ---------------------------------------------------------------------------------------- invocations
def check_invocations(engine: BaseEngine, environment: Any, inputs: Path, output_dir: Path) -> list:
    """Process-layout and offline rules; returns the invocations."""
    invocations = engine.invocations(environment, inputs, output_dir)
    per = engine.capabilities().seeds_per_invocation
    seeds = list(engine.settings.seeds)  # type: ignore[attr-defined]
    expected = 1 if per is None else math.ceil(len(seeds) / per)
    _require(len(invocations) == expected,
             f"{engine.engine_id}: {len(invocations)} invocations for {len(seeds)} seeds (expected {expected})")
    outputs = [Path(item.output_dir).resolve() for item in invocations]
    _require(len(set(outputs)) == len(outputs), f"{engine.engine_id}: invocations share an output directory")
    _require(all(path == Path(output_dir).resolve() or Path(output_dir).resolve() in path.parents
                 for path in outputs), f"{engine.engine_id}: an invocation writes outside output_dir")
    names = [item.name for item in invocations]
    _require(len(set(names)) == len(names), f"{engine.engine_id}: invocation names must be unique")
    for item in invocations:
        argv = [str(part) for part in item.command]
        _require(not any(_REMOTE.search(part) for part in argv), f"{engine.engine_id}: remote URL in {argv}")
        for index, part in enumerate(argv):
            if _MSA_SERVER.search(part):
                value = part.split("=", 1)[1] if "=" in part else (argv[index + 1] if index + 1 < len(argv) else "")
                _require(part.startswith("--") and value.lower() in {"false", "0", "no"},
                         f"{engine.engine_id}: MSA server option {part!r} is not disabled")
    variables = engine.environment_variables(output_dir / "work")
    _require(all(isinstance(k, str) and isinstance(v, str) for k, v in variables.items()),
             f"{engine.engine_id}: environment variables must be strings")
    _require(not any(name.lower().endswith("_proxy") for name in variables),
             f"{engine.engine_id}: adapters must not override the offline proxy settings")
    return invocations


# ---------------------------------------------------------------------------------------- outputs
def check_predictions(engine: BaseEngine, predictions: list[RawPrediction], requests: list[ComplexRequest]) -> None:
    """Output-parsing rules for the structures an engine produced."""
    expected = engine.expected_members(requests)
    settings = engine.settings  # type: ignore[attr-defined]
    _require(len(expected) == len(requests) * len(settings.seeds) * settings.samples_per_seed(),
             f"{engine.engine_id}: expected_members does not cover requests x seeds x samples")
    members = [(item.query_id, item.seed, item.sample) for item in predictions]
    _require(len(set(members)) == len(members), f"{engine.engine_id}: duplicate parsed members")
    _require(set(members) <= expected, f"{engine.engine_id}: parsed unexpected members {sorted(set(members) - expected)[:3]}")
    for item in predictions:
        _require(Path(item.structure_path).is_file(), f"{engine.engine_id}: missing structure {item.structure_path}")
        _require(1 <= item.sample <= settings.samples_per_seed(), f"{engine.engine_id}: sample {item.sample} is not one-based")
        if item.ranking_metric is not None:
            _require(isinstance(item.ranking_score, float) and math.isfinite(item.ranking_score),
                     f"{engine.engine_id}: non-numeric ranking score for {item.ranking_metric}")
        _require(isinstance(item.confidence, dict), f"{engine.engine_id}: confidence must be a mapping")


def check_provenance(engine: BaseEngine) -> dict[str, Any]:
    """Provenance rules; returns the provenance."""
    provenance = engine.provenance()
    missing = sorted(REQUIRED_PROVENANCE - set(provenance))
    _require(not missing, f"{engine.engine_id}: provenance lacks {missing}")
    _require(provenance["engine"] == engine.engine_id, f"{engine.engine_id}: provenance engine differs")
    _require(set(provenance["assets"]) == set(engine.assets), f"{engine.engine_id}: provenance assets differ")
    _require(all(entry.get("sha256") for entry in provenance["assets"].values()),
             f"{engine.engine_id}: an asset has no digest in provenance")
    _require(isinstance(provenance["sample_meaning"], str) and provenance["sample_meaning"],
             f"{engine.engine_id}: sample_meaning must state what the sample index means")
    return provenance
