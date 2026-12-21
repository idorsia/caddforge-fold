"""Engine-independent request, asset and prediction records.

Adapters never import the engine itself: they describe the inputs to write, the
immutable assets to verify, the subprocess invocations to run and how to read
the native outputs back. ``fold/predict`` owns environment acquisition, asset
staging, execution, chemistry mapping, QC and publication, so adding an engine
means adding an adapter, a settings model and a pinned environment spec.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from caddforge.core.env_cache import PackedEnvironment

from ..chemistry import Microstate
from ..msa import StagedMSA, stage_a3m
from ..templates import PreparedTemplate


class EngineError(RuntimeError):
    """The engine environment or its execution cannot be used."""


@dataclass(frozen=True)
class EngineCapabilities:
    """What an engine's inference API accepts.

    Capabilities are facts about the engine, not preferences. They are recorded
    in provenance so a hypothesis states which conditioning it actually
    received, and they let the workflow report (never silently drop) inputs an
    engine cannot consume.

    Attributes:
        pocket_constraint: Accepts an explicit binding-site constraint.
        paired_msa: Accepts a precomputed cross-chain paired alignment. When
            false, a heteromer's pairing is whatever the engine derives itself.
        seeds_per_invocation: Seeds one process can run. ``None`` means any
            number; ``1`` means one process per seed.
        templates: Accepts user-supplied protein structure templates.
        template_variant: Normalized template variant the engine consumes:
            ``aligned`` (every aligned residue, template residue names; the engine
            aligns and featurizes it as a template) or ``identical`` (only residues
            identical to the declared sequence; the engine treats the coordinates
            as known coordinates of those query residues).
    """

    pocket_constraint: bool
    paired_msa: bool
    seeds_per_invocation: int | None
    templates: bool = False
    template_variant: str = "aligned"


@dataclass(frozen=True)
class EngineAsset:
    """One immutable file an engine needs (model parameters, reference data).

    Assets are digested when the job is submitted. Consumed assets are staged
    into the node-local, digest-keyed cache and verified again on the worker,
    so a prediction always names the bytes it read.

    Attributes:
        name: Stable key used in the reviewed-input record and provenance.
        path: Source on shared storage.
        sha256: Digest pinned in the configuration, if any.
        consumed: The engine reads the file. False marks a file an engine
            insists on finding but never loads for the configured run (for
            example Boltz's affinity checkpoint without affinity prediction):
            its digest is recorded at review, and the worker links it in place
            after checking its size instead of staging and re-hashing it.
    """

    name: str
    path: Path
    sha256: str | None = None
    consumed: bool = True


@dataclass(frozen=True)
class EngineInvocation:
    """One subprocess of an engine run.

    An engine that samples several seeds in one process returns a single
    invocation; an engine seeded per process returns one invocation per seed.
    Invocations of one run share the environment pack, the staged assets and
    the written inputs, and are executed in order on the same worker.

    Attributes:
        name: Log- and path-safe label (for example ``seed-42``).
        command: Argument vector.
        output_dir: Directory this invocation writes into.
        metadata: Provenance of the invocation (for example its seed).
    """

    name: str
    command: list[str]
    output_dir: Path
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChainInput:
    """One protein entity (possibly several identical copies) of a request.

    Attributes:
        chain_ids: Chain identifiers of all copies.
        sequence: One-letter amino-acid sequence.
        unpaired_msa: Validated unpaired A3M, if any.
        paired_msa: Validated paired A3M, if any.
        unpaired_msa_sha256: Reviewed digest of the unpaired A3M.
        paired_msa_sha256: Reviewed digest of the paired A3M.
        templates: Normalized user templates of this entity (numbered on the
            declared sequence, chain named after the first copy).
    """

    chain_ids: tuple[str, ...]
    sequence: str
    unpaired_msa: Path | None = None
    paired_msa: Path | None = None
    unpaired_msa_sha256: str | None = None
    paired_msa_sha256: str | None = None
    templates: tuple[PreparedTemplate, ...] = ()


@dataclass(frozen=True)
class ComplexRequest:
    """One receptor-ligand complex to predict.

    Attributes:
        query_id: Engine-safe query name.
        microstate: Authoritative ligand chemistry.
        chains: Protein entities.
        ligand_chain: Chain id assigned to the ligand.
        pocket: Pocket residues as (chain id, one-based sequence position).
        use_msas: False for explicit single-sequence prediction.
    """

    query_id: str
    microstate: Microstate
    chains: tuple[ChainInput, ...]
    ligand_chain: str
    pocket: tuple[tuple[str, int], ...] = ()
    use_msas: bool = True


@dataclass(frozen=True)
class RawPrediction:
    """One predicted structure as produced by the engine.

    Attributes:
        query_id: Request query name.
        seed: Model seed.
        sample: One-based sample index within the seed. Engines that order
            their samples by confidence report a rank here; ``sample_meaning``
            of the adapter's provenance states which it is.
        structure_path: Predicted complex.
        confidence: Native aggregated confidence metrics.
        ranking_metric: Name of the engine's native per-sample ranking metric.
        ranking_score: Value of that metric; comparable only within the engine.
    """

    query_id: str
    seed: int
    sample: int
    structure_path: Path
    confidence: dict[str, Any] = field(default_factory=dict)
    ranking_metric: str | None = None
    ranking_score: float | None = None


def read_confidence(path: Path) -> dict[str, Any]:
    """Native confidence JSON, or a record of why it could not be read.

    Args:
        path: Confidence file written by the engine.

    Returns:
        dict: Parsed metrics; empty when the file does not exist.
    """
    import json

    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return {"unreadable": f"{type(error).__name__}: {error}"}
    return value if isinstance(value, dict) else {"unreadable": "not a JSON object"}


def ranked_prediction(
    query_id: str, seed: int, sample: int, structure: Path, confidence: dict[str, Any], metric: str
) -> RawPrediction:
    """Prediction record carrying the engine's native ranking score when it is numeric."""
    score = confidence.get(metric)
    numeric = isinstance(score, (int, float)) and not isinstance(score, bool)
    return RawPrediction(
        query_id=query_id,
        seed=seed,
        sample=sample,
        structure_path=structure,
        confidence=confidence,
        ranking_metric=metric if numeric else None,
        ranking_score=float(score) if numeric else None,
    )


class CofoldEngine(Protocol):
    """Adapter contract; adapters never import the engine itself."""

    engine_id: str
    distribution: str
    supported_versions: frozenset[str]

    def capabilities(self) -> EngineCapabilities:
        """Conditioning and seeding the engine's inference API supports."""

    def prepare(self, work_dir: Path, cache_root: Path) -> None:
        """Materialize derived node-local inputs (for example unpacked reference data)."""

    def version_command(self, environment: PackedEnvironment) -> list[str]:
        """Command printing the installed engine version."""

    def write_inputs(self, requests: list[ComplexRequest], directory: Path) -> Path:
        """Write native inputs for all requests and return the main input path."""

    def invocations(
        self, environment: PackedEnvironment, inputs: Path, output_dir: Path
    ) -> list[EngineInvocation]:
        """Subprocesses predicting every request, in execution order."""

    def environment_variables(self, work_dir: Path) -> dict[str, str]:
        """Engine-specific environment variables for offline execution."""

    def parse(self, output_dir: Path, requests: list[ComplexRequest]) -> list[RawPrediction]:
        """Return every structure the engine produced for the requests."""

    def expected_members(self, requests: list[ComplexRequest]) -> set[tuple[str, int, int]]:
        """Every (query id, seed, sample) the configured settings must produce."""

    def provenance(self) -> dict[str, Any]:
        """Settings-derived provenance (asset identities, sampling settings)."""


class BaseEngine:
    """Shared adapter behaviour: version probing and alignment staging.

    Subclasses declare ``engine_id``, ``distribution`` and
    ``supported_versions`` and implement the input, invocation and parsing
    parts of :class:`CofoldEngine`.
    """

    engine_id: str = ""
    distribution: str = ""
    supported_versions: frozenset[str] = frozenset()

    def __init__(self, assets: dict[str, Path], digests: dict[str, str]):
        """Bind the engine to its verified, resolved assets.

        Args:
            assets: Asset name to the path whose digest was verified.
            digests: Asset name to that verified digest.
        """
        self.assets = dict(assets)
        self.digests = dict(digests)
        self.staged_msas: list[StagedMSA] = []
        self.derived_msas: list[dict[str, Any]] = []
        self.unsupported_inputs: list[str] = []
        self.staged_templates: list[dict[str, Any]] = []
        self._staged_by_input: dict[tuple[str, Path, str | None], StagedMSA] = {}

    def prepare(self, work_dir: Path, cache_root: Path) -> None:
        """No derived inputs by default."""

    def version_command(self, environment: PackedEnvironment) -> list[str]:
        """Print the installed distribution version from the pack's interpreter."""
        return [
            str(environment.python),
            "-c",
            f"import importlib.metadata as m; print(m.version({self.distribution!r}))",
        ]

    def executable(self, environment: PackedEnvironment, name: str) -> Path:
        """Resolve one console script of the pack.

        Args:
            environment: Acquired environment pack.
            name: Console-script name.

        Returns:
            Path: Executable inside the pack.

        Raises:
            EngineError: If the pack does not provide it.
        """
        path = environment.bin_dir / name
        if not path.exists():
            raise EngineError(
                f"{self.engine_id} environment {environment.pack_path} has no {name} executable; "
                f"rebuild the pack from envs/ and repack it with `caddforge pack-env`"
            )
        return path

    def stage_alignment(
        self, source: Path, expected: str | None, root: Path, role: str, name: str
    ) -> Path:
        """Stage one alignment under its own role and source-content identity.

        Keying by role and source digest (never by sequence) preserves the
        binding from each chain entry to its own alignment, including chains
        with identical sequences in different pairing roles.

        Args:
            source: Validated A3M.
            expected: Reviewed digest, if any.
            root: Staging root for this run.
            role: ``unpaired`` or ``paired``.
            name: File name the engine expects.

        Returns:
            Path: Staged alignment.
        """
        key = (role, Path(source), expected)
        if key in self._staged_by_input:
            return self._staged_by_input[key].destination
        digest = expected or hashlib.sha256(Path(source).read_bytes()).hexdigest()
        staged = stage_a3m(source, root / role / digest[:16] / name, expected_sha256=digest)
        self._staged_by_input[key] = staged
        self.staged_msas.append(staged)
        return staged.destination

    def note_unsupported(self, description: str) -> None:
        """Record an input the engine cannot consume (reported, never dropped silently)."""
        if description not in self.unsupported_inputs:
            self.unsupported_inputs.append(description)

    def template_stage_name(self, template: PreparedTemplate) -> str:
        """File name of the staged template in the engine's flat template directory.

        The default keeps the normalized file's name. Engines that derive template
        identities from the file stem override this when the engine's stem contract
        differs (OpenFold3, for example, parses each template entry id as exactly
        ``<stem>_<chain>``, so its stems must not contain underscores).

        Args:
            template: Prepared template.

        Returns:
            str: File name for the staged copy.
        """
        return template.files[self.capabilities().template_variant].name

    def stage_template(self, template: PreparedTemplate, root: Path) -> Path:
        """Copy the engine's normalized template variant into its input tree.

        All templates of a run share one flat directory (OpenFold3 resolves them
        by file stem there; Boltz names them by stem). Stems are unique because
        they carry the template/chain content key.

        Args:
            template: Prepared template.
            root: Directory for the staged files.

        Returns:
            Path: Staged, verified copy.

        Raises:
            EngineError: If the normalized file changed since it was written.
        """
        variant = self.capabilities().template_variant
        source = template.files[variant]
        destination = root / self.template_stage_name(template)
        expected = template.file_sha256[variant]
        if not destination.is_file():
            root.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        if digest != expected:
            raise EngineError(f"Normalized template {source} changed after preparation (sha256 {digest})")
        record = {"variant": variant, "staged": destination.name, **template.record()}
        if record not in self.staged_templates:
            self.staged_templates.append(record)
        return destination

    def write_derived_msa(self, root: Path, name: str, data: bytes, record: dict[str, Any]) -> Path:
        """Write an engine-format alignment derived from staged alignments.

        The file is content-addressed and its derivation (source digests, row
        counts) is recorded in provenance.

        Args:
            root: Staging root for this run.
            name: File name the engine expects.
            data: Derived bytes.
            record: Derivation details (source digests, row counts).

        Returns:
            Path: Written file.
        """
        digest = hashlib.sha256(data).hexdigest()
        path = root / "derived" / digest[:16] / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        entry = {"file": str(path.relative_to(root)), "sha256": digest, **record}
        if entry not in self.derived_msas:
            self.derived_msas.append(entry)
        return path

    def staged_msa_provenance(self) -> list[dict[str, Any]]:
        """Identities of every alignment the engine consumed."""
        return [
            {
                "source": str(item.source),
                "source_sha256": item.source_sha256,
                "staged": item.destination.name,
                "staged_sha256": item.staged_sha256,
                "role": item.destination.parent.parent.name,
            }
            for item in self.staged_msas
        ]

    def asset_provenance(self) -> dict[str, dict[str, str]]:
        """Verified identity of every asset the engine read."""
        return {
            name: {"path": str(path), "sha256": self.digests.get(name, "")}
            for name, path in sorted(self.assets.items())
        }
