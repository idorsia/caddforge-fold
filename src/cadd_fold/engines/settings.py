"""Settings shared by every cofolding engine.

Each engine is configured as one entry of ``engines``. Entries are selected by
the ``engine`` discriminator, so ``fold/predict`` and ``fold/cofoldia`` accept
any installed engine without the core knowing the engine names.

Every engine runs in its own pinned environment pack, because engine Python and
torch requirements conflict with each other and with the CADDForge worker
environment. There is no default pack and no interpreter override: an enabled
engine names its own ``env_pack_path``.

Engines are opted out with ``enabled: false``, which keeps the engine's fields
visible in ``show-config`` and documents the choice in the persisted job
configuration. Paths of a disabled engine are not required and not validated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .base import EngineAsset


def normalize_sha256(value: str | None) -> str | None:
    """Lower-case a pinned SHA-256 and reject malformed values.

    Raises:
        ValueError: If the value is not 64 hexadecimal characters.
    """
    if value is None:
        return None
    value = value.strip().lower()
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError("SHA-256 digests must be 64 hexadecimal characters")
    return value


class EngineSettingsBase(BaseModel):
    """Fields and validation common to all engine settings models."""

    model_config = ConfigDict(extra="forbid")

    #: Engines whose parameters are a single file named in the configuration.
    requires_checkpoint: ClassVar[bool] = True

    enabled: bool = Field(
        default=True,
        description=(
            "Run this engine. The default ensemble uses every catalogued engine; "
            "set false to opt out without deleting its settings."
        ),
    )
    env_pack_path: Path | None = Field(
        default=None,
        description=(
            "conda-pack archive of this engine's environment, with a `.sha256` sidecar "
            "written by `caddforge pack-env`. Required when the engine is enabled."
        ),
    )
    checkpoint_path: Path | None = Field(
        default=None,
        description="Model parameters this engine loads.",
    )
    checkpoint_sha256: str | None = Field(
        default=None,
        description="Expected SHA-256 of the checkpoint; the computed digest is always recorded.",
    )
    seeds: list[int] = Field(
        default_factory=lambda: [42, 43],
        min_length=1,
        description=(
            "Model seeds. Seeds add more ensemble diversity than samples within one seed; "
            "each seed yields this engine's configured number of samples."
        ),
    )

    @field_validator("checkpoint_sha256")
    @classmethod
    def _digest(cls, value: str | None) -> str | None:
        return normalize_sha256(value)

    @field_validator("seeds")
    @classmethod
    def _unique_seeds(cls, value: list[int]) -> list[int]:
        if len(set(value)) != len(value):
            raise ValueError("seeds must be unique")
        return value

    @field_validator("env_pack_path", "checkpoint_path")
    @classmethod
    def _absolute(cls, value: Path | None) -> Path | None:
        return None if value is None else Path(value).expanduser().resolve()

    @model_validator(mode="after")
    def _required_when_enabled(self) -> EngineSettingsBase:
        if not self.enabled:
            return self
        engine = getattr(self, "engine", type(self).__name__)
        if self.env_pack_path is None:
            raise ValueError(
                f"engine {engine}: env_pack_path is required when the engine is enabled "
                f"(build it with envs/<engine>/build.sh and `caddforge pack-env`), "
                f"or set enabled: false"
            )
        if type(self).requires_checkpoint and self.checkpoint_path is None:
            raise ValueError(
                f"engine {engine}: checkpoint_path is required when the engine is enabled "
                f"(provision it with `caddforge run fold databases`), or set enabled: false"
            )
        return self

    # ------------------------------------------------------------------ accessors
    @property
    def pack_path(self) -> Path:
        """Environment pack of an enabled engine.

        Raises:
            ValueError: If the engine is disabled or has no pack.
        """
        if self.env_pack_path is None:
            raise ValueError(f"engine {getattr(self, 'engine', '?')} has no env_pack_path")
        return self.env_pack_path

    def samples_per_seed(self) -> int:
        """Structures the engine produces per seed."""
        raise NotImplementedError

    def assets(self) -> tuple[EngineAsset, ...]:
        """Immutable files to digest at submission and verify on the worker."""
        raise NotImplementedError

    def sampling_provenance(self) -> dict[str, Any]:
        """Engine-specific sampling settings recorded with every prediction."""
        return {"seeds": list(self.seeds), "samples_per_seed": self.samples_per_seed()}


def reject_owned_options(values: list[str], owned: dict[str, str]) -> list[str]:
    """Reject advanced options the adapter controls.

    Args:
        values: User-supplied command-line fragments.
        owned: Option prefix to the setting that owns it.

    Returns:
        list[str]: ``values`` unchanged.

    Raises:
        ValueError: If an option is owned by the adapter.
    """
    for value in values:
        name = value.split("=", 1)[0].strip()
        for prefix, owner in owned.items():
            if name == prefix:
                raise ValueError(f"{value!r} must not be set here; it is controlled by {owner}")
    return values
