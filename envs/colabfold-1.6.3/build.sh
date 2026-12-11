#!/usr/bin/env bash
# Build and pack the ColabFold search environment (colabfold_search + MMseqs2).
#
# Usage:
#   build.sh <work-dir> <output-archive> [--from-lock]
#
# Example:
#   build.sh /path/to/local_scratch/cadd_fold_build \
#     /path/to/envs/cadd-fold-colabfold-1.6.3_$(date +%F).tar.gz --from-lock
#
# Contents: Python 3.12, colabfold==1.6.3 without AlphaFold/JAX extras, pigz,
# and the official MMseqs2 release binary pinned below. The MMseqs2 GPU build
# (CUDA 12, mostly static, NVIDIA driver >= 525.60.13, glibc >= 2.29) also runs
# CPU searches; GPU search requires a Turing or newer GPU (not Pascal/Volta).
# The archive and its .sha256 sidecar are written with `caddforge pack-env`.
set -euo pipefail

MMSEQS_RELEASE="20-ae60e"
MMSEQS_ASSET="mmseqs-linux-gpu.tar.gz"
# Digest published by GitHub for the release asset.
MMSEQS_SHA256="68ec3177bdcfa6b4c4a68a920becb6175f3172bc43a968ca39159152c786e4ed"

work=${1:?work directory required}
archive=${2:?output archive required}
mode=${3:-}
here="$(cd "$(dirname "$0")" && pwd)"
prefix="$work/env-colabfold-1.6.3"

mkdir -p "$work/tmp" "$work/pkgs" "$work/pip-cache" "$work/downloads"
export TMPDIR="$work/tmp" CONDA_PKGS_DIRS="$work/pkgs" MAMBA_PKGS_DIRS="$work/pkgs"
export PIP_CACHE_DIR="$work/pip-cache" PIP_INDEX_URL="https://pypi.org/simple"
unset PYTHONPATH PIP_EXTRA_INDEX_URL

if [[ -e "$prefix" ]]; then
  echo "Environment prefix already exists: $prefix" >&2
  exit 1
fi

binary_archive="$work/downloads/mmseqs-${MMSEQS_RELEASE}-${MMSEQS_ASSET}"
if [[ ! -f "$binary_archive" ]]; then
  curl -fL --retry 3 -o "$binary_archive.part" \
    "https://github.com/soedinglab/MMseqs2/releases/download/${MMSEQS_RELEASE}/${MMSEQS_ASSET}"
  mv "$binary_archive.part" "$binary_archive"
fi
echo "${MMSEQS_SHA256}  ${binary_archive}" | sha256sum -c -

micromamba create -y -p "$prefix" -c conda-forge --override-channels python=3.12 pip pigz
if [[ "$mode" == "--from-lock" ]]; then
  micromamba run -p "$prefix" python -m pip install --no-deps -r "$here/requirements.lock.txt"
  micromamba run -p "$prefix" python -m pip check
else
  micromamba run -p "$prefix" python -m pip install -r "$here/requirements.in"
  # Packages installed by micromamba appear as "name @ file://..."; they are
  # recreated by `micromamba create` and must not enter the pip lock.
  micromamba run -p "$prefix" python -m pip freeze --exclude-editable | grep -v ' @ file://' > "$here/requirements.lock.txt"
fi

unpacked="$work/tmp/mmseqs-${MMSEQS_RELEASE}"
rm -rf "$unpacked"
mkdir -p "$unpacked"
tar -xzf "$binary_archive" -C "$unpacked" --no-same-owner --no-same-permissions
install -m 0755 "$unpacked/mmseqs/bin/mmseqs" "$prefix/bin/mmseqs"
mkdir -p "$prefix/share/mmseqs2"
printf '%s\n' "release=${MMSEQS_RELEASE}" "asset=${MMSEQS_ASSET}" "sha256=${MMSEQS_SHA256}" \
  > "$prefix/share/mmseqs2/RELEASE"
for file in LICENSE.md README.md; do
  [[ -f "$unpacked/mmseqs/$file" ]] && install -m 0644 "$unpacked/mmseqs/$file" "$prefix/share/mmseqs2/$file"
done
rm -rf "$unpacked"

micromamba run -p "$prefix" python -c "import importlib.metadata as m; print('colabfold', m.version('colabfold'))"
micromamba run -p "$prefix" python -c "import colabfold.mmseqs.search"
micromamba run -p "$prefix" mmseqs version
# No `| grep -q` under pipefail: grep's early exit would SIGPIPE mmseqs.
micromamba run -p "$prefix" mmseqs --help > "$work/tmp/mmseqs-help.txt"
grep -q gpuserver "$work/tmp/mmseqs-help.txt"
micromamba run -n caddforge caddforge pack-env --prefix "$prefix" --output "$archive"
