"""Validated configuration for ``fold/colabfold-search``."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

from caddforge.config import BaseConfig
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..runtime import node_local_path
from ..sequences import normalize_sequence, read_fasta, validate_chain_ids

_QUERY_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _expand(value: Path | str) -> Path:
    return Path(os.path.expandvars(str(value))).expanduser().resolve()


class SearchChain(BaseModel):
    """One protein entity of a query; several chain ids declare identical copies."""

    model_config = ConfigDict(extra="forbid")

    chain_ids: list[str] = Field(min_length=1, examples=[["A"]])
    sequence: str = Field(
        description="One-letter amino-acid sequence.",
        examples=["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ"],
    )

    @field_validator("sequence")
    @classmethod
    def _sequence(cls, value: str) -> str:
        return normalize_sequence(value)

    @field_validator("chain_ids")
    @classmethod
    def _chain_ids(cls, value: list[str]) -> list[str]:
        return validate_chain_ids(value)


class SearchQuery(BaseModel):
    """One protein (complex) whose chains need MSAs; ligands are never part of a query."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Query name (letters, digits, '_', '.', '-').", examples=["receptor"])
    chains: list[SearchChain] = Field(min_length=1)

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not _QUERY_NAME.match(value):
            raise ValueError("query names use letters, digits, '_', '.', '-' and at most 64 characters")
        return value

    @model_validator(mode="after")
    def _chains(self) -> SearchQuery:
        chain_ids = [chain_id for chain in self.chains for chain_id in chain.chain_ids]
        if len(set(chain_ids)) != len(chain_ids):
            raise ValueError(f"Query {self.name}: chain ids must be unique")
        sequences = [chain.sequence for chain in self.chains]
        if len(set(sequences)) != len(sequences):
            raise ValueError(
                f"Query {self.name}: entries with identical sequences must be one entry with several chain_ids"
            )
        return self

    @property
    def heteromer(self) -> bool:
        """Several distinct entities (paired MSAs are searched)."""
        return len(self.chains) > 1


class MSAMode(BaseModel):
    """Where alignments are computed."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["local", "server"] = Field(
        default="local",
        description=(
            "local: MMseqs2 against local databases. server: send the protein sequences to "
            "server_url (ColabFold MSA API); the user is responsible for what is sent."
        ),
    )
    server_url: str | None = Field(
        default=None, description="ColabFold-compatible MSA server; required in server mode only."
    )
    allow_insecure_http: bool = Field(
        default=False, description="Permit a plain-http server_url (sequences are sent unencrypted)."
    )

    @model_validator(mode="after")
    def _server(self) -> MSAMode:
        if self.mode == "server":
            if not self.server_url or not re.match(r"^https?://[^\s/]+", self.server_url):
                raise ValueError("msa.mode: server requires an https msa.server_url")
            if self.server_url.startswith("http://") and not self.allow_insecure_http:
                raise ValueError("msa.server_url must use https (or set msa.allow_insecure_http: true)")
        elif self.server_url is not None:
            raise ValueError("msa.server_url is used only with msa.mode: server")
        return self


class DatabaseSelection(BaseModel):
    """A database alias from ``active.json``, optionally pinned to a version."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Database alias in active.json.")
    version: str | None = Field(
        default=None, description="Installed version to use; the active version when null."
    )


class SearchDatabases(BaseModel):
    """Local databases installed by fold/databases."""

    model_config = ConfigDict(extra="forbid")

    uniref: DatabaseSelection = Field(default_factory=lambda: DatabaseSelection(name="uniref30"))
    environmental: DatabaseSelection | None = Field(
        default_factory=lambda: DatabaseSelection(name="colabfold_envdb"),
        description="Environmental database; null searches UniRef only (search.use_env must be false).",
    )


class SearchSettings(BaseModel):
    """ColabFold search parameters (defaults of colabfold_search 1.6.3)."""

    model_config = ConfigDict(extra="forbid")

    use_env: bool = Field(default=True, description="Also search the environmental database (unpaired MSAs).")
    filter: bool = Field(default=True, description="ColabFold diversity filter for unpaired MSAs.")
    filter_paired: bool = Field(default=False, description="Also filter paired MSAs (colabfold --filter 2).")
    pairing_strategy: Literal["greedy", "complete"] = Field(
        default="greedy", description="greedy: pair any subset of chains; complete: only all chains."
    )
    prefilter_mode: Literal[0, 1, 2] = Field(
        default=0, description="0: k-mer, 1: ungapped, 2: exhaustive (CPU search only)."
    )
    sensitivity: float = Field(default=8.0, ge=1.0, le=8.5, description="MMseqs2 -s (CPU search only).")
    gpu: bool = Field(default=False, description="MMseqs2-GPU search (Turing or newer; padded databases).")
    db_load_mode: Literal[0, 1, 2, 3] = Field(
        default=0, description="MMseqs2 --db-load-mode; ColabFold forces 0 without a precomputed index."
    )

    def cache_identity(self) -> dict[str, Any]:
        """Settings that change alignments (threads and load mode do not)."""
        identity: dict[str, Any] = {
            "use_env": self.use_env,
            "filter": self.filter,
            "gpu": self.gpu,
            # The GPU search always uses the ungapped prefilter at maximum sensitivity.
            "prefilter_mode": 1 if self.gpu else self.prefilter_mode,
            "sensitivity": None if self.gpu else self.sensitivity,
        }
        return identity

    def paired_identity(self) -> dict[str, Any]:
        """Settings that change paired alignments."""
        return {
            "filter_paired": self.filter_paired,
            "pairing_strategy": self.pairing_strategy,
            "gpu": self.gpu,
            "prefilter_mode": 1 if self.gpu else self.prefilter_mode,
            "sensitivity": None if self.gpu else self.sensitivity,
        }


class ColabFoldSearchConfig(BaseConfig):
    """Per-chain MSAs (unpaired, and paired for heteromers) with an immutable cache."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    queries: list[SearchQuery] = Field(
        default_factory=list,
        description="Queries declared inline; combined with the records of fasta_paths.",
    )
    fasta_paths: list[Path] = Field(
        default_factory=list,
        description=(
            "FASTA files whose records are additional queries: the header's first word is the "
            "query name (other characters than letters, digits, '_', '.', '-' become '_'); "
            "':' separates the chains of a complex (ColabFold convention), which get chain "
            "ids A, B, ... with identical chains as copies of one entity."
        ),
    )
    msa: MSAMode = Field(default_factory=MSAMode)
    databases_dir: Path | None = Field(
        default=None, description="fold/databases installation directory (local mode)."
    )
    databases: SearchDatabases = Field(default_factory=SearchDatabases)
    search: SearchSettings = Field(default_factory=SearchSettings)
    colabfold_env_pack_path: Path = Field(description="ColabFold environment pack (colabfold + MMseqs2).")
    environment_cache_dir: Path | None = Field(
        default=None, description="Node-local cache for the unpacked environment pack."
    )
    msa_cache_dir: Path | None = Field(
        default=None, description="Shared MSA cache; null disables caching (always search)."
    )
    lock_wait_minutes: float = Field(
        default=240.0, ge=0, description="Wait this long for alignments another job is computing."
    )
    threads: int | None = Field(default=None, ge=1, description="MMseqs2 threads; defaults to the allocated CPUs.")

    @field_validator("databases_dir", "colabfold_env_pack_path", "msa_cache_dir")
    @classmethod
    def _paths(cls, value: Path | None) -> Path | None:
        return None if value is None else _expand(value)

    @field_validator("fasta_paths")
    @classmethod
    def _fasta_paths(cls, value: list[Path]) -> list[Path]:
        paths = [_expand(path) for path in value]
        if len(set(paths)) != len(paths):
            raise ValueError("fasta_paths must be unique")
        return paths

    @field_validator("environment_cache_dir")
    @classmethod
    def _node_local(cls, value: Path | None) -> Path | None:
        return None if value is None else node_local_path(value)

    @model_validator(mode="after")
    def _validate(self) -> ColabFoldSearchConfig:
        if not self.queries and not self.fasta_paths:
            raise ValueError("Declare at least one query in queries or fasta_paths")
        names = [query.name for query in self.queries]
        if len(set(names)) != len(names):
            raise ValueError("Query names must be unique")
        if self.msa.mode == "local":
            if self.databases_dir is None:
                raise ValueError("databases_dir is required with msa.mode: local")
            if self.search.use_env and self.databases.environmental is None:
                raise ValueError("search.use_env requires databases.environmental (or set use_env: false)")
        return self

    def search_queries(self) -> list[SearchQuery]:
        """Inline queries followed by the records of every FASTA file, in order.

        FASTA files are read when called (submission and execution, which verifies
        the reviewed digests), not when the configuration is validated.

        Raises:
            ValueError: For unreadable or malformed FASTA files and duplicate names.
        """
        queries = list(self.queries)
        origin = {query.name: "queries" for query in queries}
        for path in self.fasta_paths:
            if not path.is_file():
                raise ValueError(f"FASTA file not found: {path}")
            for record in read_fasta(path):
                if record.name in origin:
                    raise ValueError(
                        f"{path}:{record.line}: query name {record.name!r} is also declared in {origin[record.name]}"
                    )
                origin[record.name] = f"{path}:{record.line}"
                try:
                    queries.append(SearchQuery(
                        name=record.name,
                        chains=[SearchChain(chain_ids=list(ids), sequence=sequence) for ids, sequence in record.chains],
                    ))
                except ValueError as error:
                    raise ValueError(f"{path}:{record.line}: {error}") from error
        return queries

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        """Editable example; ``server_url`` is never filled in."""
        example = super().example_dict()
        example.update(
            {
                "queries": [
                    {
                        "name": "receptor",
                        "chains": [
                            {"chain_ids": ["A"], "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQ"}
                        ],
                    }
                ],
                "databases_dir": "/path/to/colabfold/databases",
                "fasta_paths": ["sequences/targets.fasta"],
                "colabfold_env_pack_path": "/path/to/envs/cadd-fold-colabfold-1.6.3.tar.gz",
                "msa_cache_dir": "/path/to/colabfold/msa_cache",
            }
        )
        return example
