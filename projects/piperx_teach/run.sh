#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
umask 077
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
if [ ! -x .venv/bin/python ] || ! sha256sum -c --status .venv/installed.sha256 2>/dev/null; then
    bash setup.sh
fi
exec .venv/bin/python -u practice.py "$@"
