#!/usr/bin/env bash
# Build and pack the Boltz-2 (boltz-community 2.15.2) engine environment.
#
# Usage:
#   build.sh <work-dir> <output-archive> [--from-lock]
#
# Example:
#   build.sh /path/to/local_scratch/cadd_fold_build \
#     /path/to/envs/cadd-fold-boltz-community-2.15.2_$(date +%F).tar.gz --from-lock
#
# Model parameters and the CCD molecule library are not part of the pack; they
# are provisioned with `caddforge run fold databases` (boltz2_weights,
# boltz2_mols) and referenced from the fold/predict engine settings.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
ENV_NAME="env-boltz-community-2.15.2"
PYTHON_VERSION="3.12"
PIP_EXTRA_ARGS=()

engine_smoke() {
  local prefix=$1
  micromamba run -p "$prefix" python -c "import importlib.metadata as m; print('boltz-community', m.version('boltz-community'))"
  micromamba run -p "$prefix" python -c "import cuequivariance_torch, cuequivariance_ops_torch; print('cuequivariance ok')"
  micromamba run -p "$prefix" boltz predict --help > /dev/null
}

# shellcheck source=../build_engine_pack.sh
source "$here/../build_engine_pack.sh"
