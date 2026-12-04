#!/usr/bin/env bash
# Build a development Slurm *worker* environment pack for the fold/predict pilot.
#
# Workers cannot see editable checkouts, so this packs non-editable wheels of the
# working-tree caddforge-core (env_cache) and caddforge-fold together with the
# published caddforge-md and the fold runtime dependencies. Development only: the
# local version labels (+fold.pilot) mark unreleased sources.
#
# Usage:
#   build_worker_pack.sh <work-dir> <output-archive>
set -euo pipefail

work=${1:?work directory required}
archive=${2:?output archive required}
root="$(cd "$(dirname "$0")/../../.." && pwd)"
prefix="$work/env-fold-worker-dev"
wheels="$work/worker-wheels"

mkdir -p "$work/tmp" "$work/pkgs" "$work/pip-cache" "$wheels"
export TMPDIR="$work/tmp" CONDA_PKGS_DIRS="$work/pkgs" MAMBA_PKGS_DIRS="$work/pkgs"
export PIP_CACHE_DIR="$work/pip-cache" PIP_INDEX_URL="https://pypi.org/simple"
unset PYTHONPATH PIP_EXTRA_INDEX_URL

if [[ -e "$prefix" ]]; then
  echo "Environment prefix already exists: $prefix" >&2
  exit 1
fi
rm -f "$wheels"/*.whl
SETUPTOOLS_SCM_PRETEND_VERSION="0.26.0.dev0+fold.pilot" \
  micromamba run -n caddforge python -m pip wheel --no-deps -w "$wheels" "$root/caddforge-core"
SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0.dev0+fold.pilot" \
  micromamba run -n caddforge python -m pip wheel --no-deps -w "$wheels" "$root/caddforge-fold"

micromamba create -y -p "$prefix" -c conda-forge --override-channels python=3.10 pip
micromamba run -p "$prefix" python -m pip install "$wheels"/caddforge_core-*.whl
micromamba run -p "$prefix" python -m pip install \
  "caddforge-md==0.15.0" "gemmi==0.7.5" "posebusters==0.6.5" "rdkit==2024.9.6" "numpy>=1.26" "pyyaml>=6.0"
# The fold floor names the unreleased core 0.26.0; the dev core wheel provides its APIs.
micromamba run -p "$prefix" python -m pip install --no-deps "$wheels"/caddforge_fold-*.whl
micromamba run -p "$prefix" python -c \
  "import cadd_fold.tool, caddforge.core.env_cache, cadd_md.ligand_chemistry, posebusters; print('imports ok')"
micromamba run -p "$prefix" caddforge list-tools | grep -q predict
micromamba run -p "$prefix" python -m pip freeze > "$work/worker-dev.lock.txt"
micromamba run -n caddforge caddforge pack-env --prefix "$prefix" --output "$archive"
