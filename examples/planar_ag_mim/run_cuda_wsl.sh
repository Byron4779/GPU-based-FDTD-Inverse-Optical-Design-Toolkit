#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

export FDTDZ_MIM_PLATFORM="${FDTDZ_MIM_PLATFORM:-cuda}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

python examples/planar_ag_mim/check_environment.py
python examples/planar_ag_mim_3d.py "$@"
