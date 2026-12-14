#!/usr/bin/env bash
# Shared builder for pinned engine environment packs.
#
# Sourced by envs/<engine>/build.sh after it sets:
#   ENV_NAME        prefix directory name, for example env-boltz-community-2.15.2
#   PYTHON_VERSION  interpreter of the engine environment, for example 3.12
#   PIP_EXTRA_ARGS  optional array of extra pip arguments (for example an
#                   additional torch index); applied to resolve and lock installs
#   engine_smoke    shell function run after installation with "$prefix"
#
# Usage of an engine script:
#   build.sh <work-dir> <output-archive> [--from-lock]
#
# The environment is created under <work-dir>; package caches and temporary
# files are kept there as well. The archive and its .sha256 sidecar are written
# with `caddforge pack-env` (run from the CADDForge environment). With
# --from-lock, requirements.lock.txt reproduces a previously validated build;
# otherwise requirements.in is resolved and a new lock is written next to it.
# PACK_THREADS (default 8) sets the compression threads of `caddforge pack-env`.
set -euo pipefail

work=${1:?work directory required}
archive=${2:?output archive required}
mode=${3:-}
prefix="$work/$ENV_NAME"
PIP_EXTRA_ARGS=("${PIP_EXTRA_ARGS[@]+"${PIP_EXTRA_ARGS[@]}"}")

mkdir -p "$work/tmp" "$work/pkgs" "$work/pip-cache"
export TMPDIR="$work/tmp" CONDA_PKGS_DIRS="$work/pkgs" MAMBA_PKGS_DIRS="$work/pkgs"
export PIP_CACHE_DIR="$work/pip-cache" PIP_INDEX_URL="https://pypi.org/simple"
unset PYTHONPATH PIP_EXTRA_INDEX_URL

if [[ -e "$prefix" ]]; then
  echo "Environment prefix already exists: $prefix" >&2
  exit 1
fi
micromamba create -y -p "$prefix" -c conda-forge --override-channels "python=$PYTHON_VERSION" pip
# Engine requirements pin setuptools (for example torch 2.11: setuptools<82). Leave it
# to pip: a pip-replaced conda setuptools makes conda-pack reject the environment.
if micromamba list -p "$prefix" --json | grep -q '"name": *"setuptools"'; then
  micromamba remove -y -p "$prefix" --force setuptools
fi
if [[ "$mode" == "--from-lock" ]]; then
  micromamba run -p "$prefix" python -m pip install --no-deps "${PIP_EXTRA_ARGS[@]}" -r "$here/requirements.lock.txt"
else
  micromamba run -p "$prefix" python -m pip install "${PIP_EXTRA_ARGS[@]}" -r "$here/requirements.in"
  # Packages installed by micromamba appear as "name @ file://..."; they are
  # recreated by `micromamba create` and must not enter the pip lock.
  micromamba run -p "$prefix" python -m pip freeze --exclude-editable | grep -v ' @ file://' > "$here/requirements.lock.txt"
fi
micromamba run -p "$prefix" python -m pip check
micromamba run -p "$prefix" python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
engine_smoke "$prefix"
micromamba run -n caddforge caddforge pack-env --prefix "$prefix" --output "$archive" --threads "${PACK_THREADS:-8}"
