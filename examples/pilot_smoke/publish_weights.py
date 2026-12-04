"""Verify a downloaded checkpoint and publish it with a SHA-256 sidecar.

Interim helper until ``fold/databases`` provisions weights.

Usage:
    python publish_weights.py <downloaded-file> <destination-file> --expected-size <bytes>
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from caddforge.core.filesystem import copy_verified, file_sha256

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--expected-size", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    size = args.source.stat().st_size
    if size != args.expected_size:
        raise SystemExit(f"Size {size} differs from expected {args.expected_size}")
    digest = file_sha256(args.source)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    copy_verified(args.source, args.destination)
    Path(f"{args.destination}.sha256").write_text(f"{digest}  {args.destination.name}\n")
    logger.info("Published %s (%d bytes, sha256 %s)", args.destination, size, digest)


if __name__ == "__main__":
    main()
