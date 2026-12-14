"""Fake ColabFold MSA server client recording the destination."""

from __future__ import annotations

import json
import os


def run_mmseqs2(x, prefix, use_env=True, use_filter=True, use_templates=False, filter=None, use_pairing=False,
                pairing_strategy="greedy", host_url="https://api.colabfold.com", user_agent=""):
    path = os.environ.get("FAKE_COLABFOLD_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": "server", "host_url": host_url, "count": len(x),
                                     "pairing": use_pairing, "use_env": use_env}) + "\n")
    sequences = [x] if isinstance(x, str) else list(x)
    return [f">101\n{sequence}\n>server_hit\n{sequence}\n" for sequence in sequences]
