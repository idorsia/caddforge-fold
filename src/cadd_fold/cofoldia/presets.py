"""Named Cofoldia default bundles for the optional phases.

A preset decides the ``enabled`` switch of every optional phase that the author
left unset (absent or ``null``). It is resolved before field validation, so:

* the validated model, ``show-config`` and the persisted ``config.json`` hold
  concrete values, not a preset name to be interpreted later, and
* a resumed campaign re-validates a fully resolved configuration, so changing a
  preset definition in a later version cannot alter what it runs.

An author's ``enabled`` always wins, and a preset never decides anything that
cannot be guessed safely: which engines a site installed, environment packs,
parameter files, the GNINA executable, sampling, protein-state assignments and
compute profiles all stay with the author.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

#: Preset names in the order they are documented.
PRESET_NAMES = ("fast", "standard", "prediction_only", "custom")

#: Optional phases a preset governs; all other fields are never touched.
PHASE_FIELDS = (
    "clustering_pre_docking",
    "docking",
    "clustering_post_docking",
    "minimization",
    "clustering_post_minimization",
)

#: ``enabled`` of each optional phase per preset. ``custom`` decides nothing, so
#: unset phases keep their model default.
PRESETS: dict[str, dict[str, bool]] = {
    # Cofold, cluster and clean up the representatives; no docking.
    "fast": {
        "clustering_pre_docking": True,
        "docking": False,
        "clustering_post_docking": False,
        "minimization": True,
        "clustering_post_minimization": False,
    },
    # The documented default: every phase.
    "standard": {
        "clustering_pre_docking": True,
        "docking": True,
        "clustering_post_docking": True,
        "minimization": True,
        "clustering_post_minimization": True,
    },
    # Cofolded poses only, for inspecting raw model output.
    "prediction_only": {
        "clustering_pre_docking": False,
        "docking": False,
        "clustering_post_docking": False,
        "minimization": False,
        "clustering_post_minimization": False,
    },
    "custom": {},
}


def preset_switches(name: str) -> dict[str, bool]:
    """Phase switches of one preset.

    Args:
        name: Preset name.

    Returns:
        dict: Phase field name to ``enabled``; empty for ``custom``.

    Raises:
        ValueError: If the preset is unknown.
    """
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; available: {', '.join(PRESET_NAMES)}")
    return dict(PRESETS[name])


def apply(name: str, data: dict[str, Any]) -> dict[str, Any]:
    """Resolve a preset into submitted configuration data.

    A phase whose ``enabled`` the author omitted or set to ``null`` takes the
    preset's value; a phase the preset does not decide keeps the model default
    (its ``null`` is dropped). Every other field is left untouched.

    Args:
        name: Preset name.
        data: Submitted configuration mapping.

    Returns:
        dict: A copy of ``data`` with the phase switches resolved.
    """
    switches = preset_switches(name)
    resolved = dict(data)
    for field in PHASE_FIELDS:
        phase = resolved.get(field)
        if phase is None:
            phase = {}
        elif isinstance(phase, dict):
            phase = deepcopy(phase)
        else:
            continue  # an already-built model keeps its own value
        if phase.get("enabled") is None:
            phase.pop("enabled", None)
            if field in switches:
                phase["enabled"] = switches[field]
        resolved[field] = phase
    return resolved
