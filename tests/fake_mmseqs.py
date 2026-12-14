"""Minimal MMseqs2 stand-in for installer and search tests.

Implements only the subcommands the tools call and records every invocation in
``$FAKE_MMSEQS_LOG``. ``FAKE_MMSEQS_ENOSPC`` makes commands whose arguments
contain that substring fail like a full disk.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

GPU_FLAG = 8 << 16


def _write_db(path: Path, payload: bytes, dbtype: int) -> None:
    path.write_bytes(payload)
    Path(f"{path}.index").write_text(f"0\t0\t{len(payload)}\n")
    Path(f"{path}.dbtype").write_bytes(dbtype.to_bytes(4, "little"))


def _move_db(source: str, target: str) -> None:
    for suffix in ("", ".index", ".dbtype", ".lookup"):
        if Path(source + suffix).exists():
            os.replace(source + suffix, target + suffix)


def _remove_db(name: str) -> None:
    for suffix in ("", ".index", ".dbtype", ".lookup"):
        Path(name + suffix).unlink(missing_ok=True)


def main(argv: list[str]) -> int:
    log = os.environ.get("FAKE_MMSEQS_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"argv": argv, "cwd": os.getcwd(), "tmpdir": os.environ.get("TMPDIR")}) + "\n")
    enospc = os.environ.get("FAKE_MMSEQS_ENOSPC")
    if enospc and any(enospc in argument for argument in argv):
        sys.stderr.write("Error: write failed: No space left on device\n")
        return 1
    if os.environ.get("FAKE_MMSEQS_FAIL") == argv[0]:
        sys.stderr.write(f"fake mmseqs: {argv[0]} failed\n")
        return 1
    command, arguments = argv[0], argv[1:]
    if command == "version":
        print("ae60ef6964f3de689139bcfe290d9fad18f70b06")
    elif command == "indexdb" and "--help" in arguments:
        print("--index-subset INT  0: full index 2: no ungapped 8: no sequence lookup")
    elif command == "createbintaxmapping":
        Path(arguments[1]).write_bytes(b"\x13\x00\x17\x0c" + Path(arguments[0]).read_bytes())
    elif command == "createindex":
        Path(arguments[1]).mkdir(parents=True, exist_ok=True)
        (Path(arguments[1]) / "tmpfile").write_text("x")
        _write_db(Path(f"{arguments[0]}.idx"), b"index", 9)
    elif command == "createdb":
        sequences = Path(arguments[0]).read_bytes()
        _write_db(Path(arguments[1]), sequences, 0)
        _write_db(Path(f"{arguments[1]}_h"), b"headers", 12)
    elif command == "makepaddedseqdb":
        _write_db(Path(arguments[1]), Path(arguments[0]).read_bytes(), 0 | GPU_FLAG)
        _write_db(Path(f"{arguments[1]}_h"), b"headers", 12)
    elif command == "mvdb":
        _move_db(arguments[0], arguments[1])
        _move_db(f"{arguments[0]}_h", f"{arguments[1]}_h")
    elif command == "rmdb":
        _remove_db(arguments[0])
    else:
        sys.stderr.write(f"fake mmseqs: unsupported command {command}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
