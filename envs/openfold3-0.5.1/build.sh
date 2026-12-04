#!/usr/bin/env bash
# Build and pack the OpenFold3 0.5.1 engine environment.
#
# Usage:
#   build.sh <work-dir> <output-archive> [--from-lock]
#
# Example:
#   build.sh /path/to/local_scratch/cadd_fold_build \
#     /path/to/envs/cadd-fold-openfold3-0.5.1_$(date +%F).tar.gz --from-lock
#
# The environment is created under <work-dir>; package caches and temporary
# files are kept there as well. The archive and its .sha256 sidecar are written
# with `caddforge pack-env` (run from the CADDForge environment). With
# --from-lock, requirements.lock.txt reproduces a previously validated build;
# otherwise requirements.in is resolved and a new lock is written next to it.
set -euo pipefail

work=${1:?work directory required}
archive=${2:?output archive required}
mode=${3:-}
here="$(cd "$(dirname "$0")" && pwd)"
prefix="$work/env-openfold3-0.5.1"

mkdir -p "$work/tmp" "$work/pkgs" "$work/pip-cache"
export TMPDIR="$work/tmp" CONDA_PKGS_DIRS="$work/pkgs" MAMBA_PKGS_DIRS="$work/pkgs"
export PIP_CACHE_DIR="$work/pip-cache" PIP_INDEX_URL="https://pypi.org/simple"
unset PYTHONPATH PIP_EXTRA_INDEX_URL

if [[ -e "$prefix" ]]; then
  echo "Environment prefix already exists: $prefix" >&2
  exit 1
fi
micromamba create -y -p "$prefix" -c conda-forge --override-channels python=3.12 pip
if [[ "$mode" == "--from-lock" ]]; then
  micromamba run -p "$prefix" python -m pip install --no-deps -r "$here/requirements.lock.txt"
  micromamba run -p "$prefix" python -m pip check
else
  micromamba run -p "$prefix" python -m pip install -r "$here/requirements.in"
  # Packages installed by micromamba appear as "name @ file://..."; they are
  # recreated by `micromamba create` and must not enter the pip lock.
  micromamba run -p "$prefix" python -m pip freeze --exclude-editable | grep -v ' @ file://' > "$here/requirements.lock.txt"
fi
micromamba run -p "$prefix" python -c "import importlib.metadata as m; print('openfold3', m.version('openfold3'))"
micromamba run -p "$prefix" run_openfold --help > /dev/null
micromamba run -n caddforge caddforge pack-env --prefix "$prefix" --output "$archive"
