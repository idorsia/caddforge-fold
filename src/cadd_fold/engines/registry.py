"""Registry of cofolding engines.

Adding an engine means one adapter module (settings model with an ``engine``
literal discriminator plus an engine class), one entry here, a pinned
environment spec under ``envs/`` and fake-engine tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field

from .base import BaseEngine
from .boltz import BoltzEngine, BoltzSettings
from .openfold3 import OpenFold3Engine, OpenFold3Settings
from .rf3 import RF3Engine, RF3Settings
from .settings import EngineSettingsBase

#: Engine id to (settings model, adapter), in ensemble order.
ENGINES: dict[str, tuple[type[EngineSettingsBase], type[BaseEngine]]] = {
    "openfold3": (OpenFold3Settings, OpenFold3Engine),
    "boltz": (BoltzSettings, BoltzEngine),
    "rf3": (RF3Settings, RF3Engine),
}

#: One entry of an ``engines`` list, selected by its ``engine`` field.
EngineSettings = Annotated[
    OpenFold3Settings | BoltzSettings | RF3Settings,
    Field(discriminator="engine"),
]

#: Placeholder paths used by ``show-config`` examples (no site defaults).
EXAMPLE_SETTINGS: dict[str, dict[str, str]] = {
    "openfold3": {
        "env_pack_path": "/path/to/envs/cadd-fold-openfold3-0.5.1.tar.gz",
        "checkpoint_path": "/path/to/weights/of3-ob-2025-06-30-174k.pt",
    },
    "boltz": {
        "env_pack_path": "/path/to/envs/cadd-fold-boltz-community-2.15.2.tar.gz",
        "checkpoint_path": "/path/to/weights/boltz2/boltz2_conf.ckpt",
        "mols_archive_path": "/path/to/weights/boltz2/mols.tar",
        "affinity_checkpoint_path": "/path/to/weights/boltz2/boltz2_aff.ckpt",
    },
    "rf3": {
        "env_pack_path": "/path/to/envs/cadd-fold-rf3-foundry-1.0.0.tar.gz",
        "checkpoint_path": "/path/to/weights/rf3/rf3_foundry_01_24_latest_remapped.ckpt",
    },
}


def engine_ids() -> tuple[str, ...]:
    """Registered engine ids in ensemble order."""
    return tuple(ENGINES)


def settings_class(engine_id: str) -> type[EngineSettingsBase]:
    """Settings model of one engine.

    Raises:
        KeyError: For an unregistered engine.
    """
    return ENGINES[engine_id][0]


def create_engine(settings: EngineSettingsBase, assets: dict[str, Path], digests: dict[str, str]) -> BaseEngine:
    """Adapter bound to verified assets.

    Args:
        settings: Engine settings (an enabled entry).
        assets: Asset name to verified path.
        digests: Asset name to verified digest.

    Returns:
        BaseEngine: The adapter.
    """
    _, engine_cls = ENGINES[settings.engine]  # type: ignore[attr-defined]
    return engine_cls(settings, assets, digests)  # type: ignore[call-arg]


def example_settings(engine_id: str) -> dict:
    """Schema-valid example of one engine's settings exposing every field."""
    settings = settings_class(engine_id).model_validate(EXAMPLE_SETTINGS[engine_id])
    return settings.model_dump(mode="json")
