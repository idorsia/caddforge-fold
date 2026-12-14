"""Minimal stand-in for the GNINA executable (docking/gnina tests of Cofoldia).

Writes ``num_modes`` poses of the input ligand centred on the autobox ligand,
shifted by 0.3 Å per mode, with GNINA's score properties. Environment:

- FAKE_GNINA_FAIL: exit with an error.
- FAKE_GNINA_LOG: append the argument vector as one JSON line.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from rdkit import Chem


def _value(argv: list[str], flag: str, default: str | None = None) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv else default


def main(argv: list[str]) -> int:
    if os.environ.get("FAKE_GNINA_LOG"):
        with open(os.environ["FAKE_GNINA_LOG"], "a", encoding="utf-8") as handle:
            handle.write(json.dumps(argv) + "\n")
    if "--version" in argv:
        print("gnina v1.3.3 fake")
        return 0
    if os.environ.get("FAKE_GNINA_FAIL"):
        sys.stderr.write("fake gnina failure\n")
        return 3
    ligand = Chem.MolFromMolFile(_value(argv, "-l"), removeHs=False)
    box = Chem.MolFromMolFile(_value(argv, "--autobox_ligand"), removeHs=False)
    center = box.GetConformer().GetPositions().mean(axis=0)
    modes = int(_value(argv, "--num_modes", "9"))
    writer = Chem.SDWriter(_value(argv, "-o"))
    for mode in range(modes):
        pose = Chem.Mol(ligand)
        conformer = pose.GetConformer()
        xyz = conformer.GetPositions()
        xyz = xyz - xyz.mean(axis=0) + center + np.array([0.3 * mode, 0.0, 0.0])
        for index, position in enumerate(xyz):
            conformer.SetAtomPosition(index, position.tolist())
        pose.SetProp("minimizedAffinity", f"{-7.0 + 0.5 * mode:.2f}")
        pose.SetProp("CNNscore", f"{0.9 - 0.1 * mode:.3f}")
        pose.SetProp("CNNaffinity", f"{6.5 - 0.2 * mode:.3f}")
        writer.write(pose)
    writer.close()
    log = _value(argv, "--log")
    if log:
        with open(log, "w", encoding="utf-8") as handle:
            handle.write("fake gnina log\n")
    print("mode |   affinity")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
