#!/usr/bin/env bash
# Build and pack the RoseTTAFold3 (rc-foundry 1.0.0) engine environment.
#
# Usage:
#   build.sh <work-dir> <output-archive> [--from-lock]
#
# Example:
#   build.sh /path/to/local_scratch/cadd_fold_build \
#     /path/to/envs/cadd-fold-rf3-foundry-1.0.0_$(date +%F).tar.gz --from-lock
#
# Model parameters are not part of the pack; they are provisioned with
# `caddforge run fold databases` (rf3_weights) and referenced from the
# fold/predict engine settings.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
ENV_NAME="env-rf3-foundry-1.0.0"
PYTHON_VERSION="3.12"
PIP_EXTRA_ARGS=(--extra-index-url "https://download.pytorch.org/whl/cu128")

engine_smoke() {
  local prefix=$1
  micromamba run -p "$prefix" python -c "import importlib.metadata as m; print('rc-foundry', m.version('rc-foundry'))"
  # Installed mode: the Hydra configs must ship inside the rf3 package.
  micromamba run -p "$prefix" python -c "import pathlib, rf3; assert (pathlib.Path(rf3.__file__).parent / 'configs' / 'inference.yaml').is_file(); print('rf3 configs ok')"
  micromamba run -p "$prefix" python -c "import cuequivariance_torch, cuequivariance_ops_torch; print('cuequivariance ok')"
  micromamba run -p "$prefix" rf3 fold --help > /dev/null
}

# shellcheck source=../build_engine_pack.sh
source "$here/../build_engine_pack.sh"
