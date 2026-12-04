#!/usr/bin/env bash
# Refresh the caddforge-core, caddforge-md and caddforge-fold wheels in an existing
# development worker environment built by build_worker_pack.sh, verify the tools and
# repack it. Faster than a full rebuild when only the checkout code changed.
#
# Usage:
#   refresh_worker_pack.sh <work-dir> <output-archive>
set -euo pipefail

work=${1:?work directory required}
archive=${2:?output archive required}
root="$(cd "$(dirname "$0")/../../.." && pwd)"
prefix="$work/env-fold-worker-dev"
wheels="$work/worker-wheels"
[[ -d "$prefix" ]] || { echo "No worker environment at $prefix; run build_worker_pack.sh" >&2; exit 1; }

export TMPDIR="$work/tmp" PIP_CACHE_DIR="$work/pip-cache" PIP_INDEX_URL="https://pypi.org/simple"
unset PYTHONPATH PIP_EXTRA_INDEX_URL
rm -f "$wheels"/caddforge_core-*.whl "$wheels"/caddforge_fold-*.whl "$wheels"/caddforge_md-*.whl
SETUPTOOLS_SCM_PRETEND_VERSION="0.26.0.dev0+fold.pilot" \
  micromamba run -n caddforge python -m pip wheel --no-deps -w "$wheels" "$root/caddforge-core"
SETUPTOOLS_SCM_PRETEND_VERSION="0.15.1.dev0+fold.pilot" \
  micromamba run -n caddforge python -m pip wheel --no-deps -w "$wheels" "$root/caddforge-md"
SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0.dev0+fold.pilot" \
  micromamba run -n caddforge python -m pip wheel --no-deps -w "$wheels" "$root/caddforge-fold"
"$prefix/bin/python" -m pip install --no-deps --force-reinstall \
  "$wheels"/caddforge_core-*.whl "$wheels"/caddforge_md-*.whl "$wheels"/caddforge_fold-*.whl
"$prefix/bin/python" -c "import cadd_fold.cofoldia.collectors, cadd_md.cluster_complexes, cadd_docking.gnina; print('imports ok')"
"$prefix/bin/python" -m pip freeze > "$work/worker-dev.lock.txt"
micromamba run -n caddforge caddforge pack-env --prefix "$prefix" --output "$archive" --threads "${PACK_THREADS:-8}"
