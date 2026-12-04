"""Engine-independent request and prediction records."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from caddforge.core.env_cache import PackedEnvironment

from ..chemistry import Microstate


class EngineError(RuntimeError):
    """The engine environment or its execution cannot be used."""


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
    """

    chain_ids: tuple[str, ...]
    sequence: str
    unpaired_msa: Path | None = None
    paired_msa: Path | None = None
    unpaired_msa_sha256: str | None = None
    paired_msa_sha256: str | None = None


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
        sample: One-based sample index within the seed.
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


class CofoldEngine(Protocol):
    """Adapter contract; adapters never import the engine itself."""

    engine_id: str
    supported_versions: frozenset[str]

    def version_command(self, environment: PackedEnvironment) -> list[str]:
        """Command printing the installed engine version."""

    def write_inputs(self, requests: list[ComplexRequest], directory: Path) -> Path:
        """Write native inputs for all requests and return the main input file."""

    def command(self, environment: PackedEnvironment, inputs: Path, output_dir: Path) -> list[str]:
        """Native command predicting all requests in one model load."""

    def environment_variables(self, work_dir: Path) -> dict[str, str]:
        """Engine-specific environment variables for offline execution."""

    def parse(self, output_dir: Path, requests: list[ComplexRequest]) -> list[RawPrediction]:
        """Return every structure the engine produced for the requests."""

    def expected_members(self, requests: list[ComplexRequest]) -> set[tuple[str, int, int]]:
        """Every (query id, seed, sample) the configured settings must produce."""

    def provenance(self) -> dict[str, Any]:
        """Settings-derived provenance (checkpoint identity, sampling settings)."""
