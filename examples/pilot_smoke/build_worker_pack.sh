#!/usr/bin/env bash
# Build a development Slurm *worker* environment pack for the Cofoldia pilot.
#
# Workers cannot see editable checkouts, so this packs non-editable wheels of the
# working-tree caddforge-core, caddforge-md (md/cluster-complexes, md/minimize) and
# caddforge-fold, plus the published caddforge-docking (docking/gnina), AmberTools and
# ParmEd (md/minimize preparation) and the fold runtime dependencies. Development
# only: the local version labels (+fold.pilot) mark unreleased sources.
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
SETUPTOOLS_SCM_PRETEND_VERSION="0.15.1.dev0+fold.pilot" \
  micromamba run -n caddforge python -m pip wheel --no-deps -w "$wheels" "$root/caddforge-md"
SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0.dev0+fold.pilot" \
  micromamba run -n caddforge python -m pip wheel --no-deps -w "$wheels" "$root/caddforge-fold"

micromamba create -y -p "$prefix" -c conda-forge --override-channels python=3.10 pip \
  "ambertools=24.8" "parmed=4.3.1"
micromamba run -p "$prefix" python -m pip install "$wheels"/caddforge_core-*.whl
micromamba run -p "$prefix" python -m pip install "$wheels"/caddforge_md-*.whl \
  "caddforge-docking==0.8.0" "gemmi==0.7.5" "posebusters==0.6.5" "rdkit==2024.9.6" "numpy>=1.26" "pyyaml>=6.0" \
  "openmm>=8.2,<9" "scipy>=1.11"
# The fold floor names the unreleased core 0.26.0; the dev core wheel provides its APIs.
micromamba run -p "$prefix" python -m pip install --no-deps "$wheels"/caddforge_fold-*.whl
micromamba run -p "$prefix" python -c \
  "import cadd_fold.tool, caddforge.core.env_cache, cadd_md.cluster_complexes, cadd_md.minimize.preparation, cadd_docking.gnina, posebusters, openmm, parmed; print('imports ok')"
# md/minimize (Cofoldia minimization phase) runs AmberTools from the worker environment.
for tool in pdb4amber antechamber sqm parmchk2 tleap; do
  [[ -x "$prefix/bin/$tool" ]] || { echo "AmberTools executable missing: $tool" >&2; exit 1; }
done
micromamba run -p "$prefix" caddforge list-tools > "$work/worker-tools.txt"
grep -q predict "$work/worker-tools.txt" && grep -q cluster-complexes "$work/worker-tools.txt" && grep -q gnina "$work/worker-tools.txt"
micromamba run -p "$prefix" python -m pip freeze > "$work/worker-dev.lock.txt"
micromamba run -n caddforge caddforge pack-env --prefix "$prefix" --output "$archive" --threads "${PACK_THREADS:-8}"
