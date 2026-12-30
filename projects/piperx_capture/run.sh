#!/usr/bin/env bash
set -eu
here="$(cd -- "$(dirname -- "$0")" && pwd)"
python="$here/../../.venv/bin/python"
export PYTHONPATH="$here/.deps:$here/.."
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
if [ "${1:-}" = test ]; then
    shift
    exec "$python" -m pytest -q "$here/tests" "$@"
fi
exec "$python" -m piperx_capture "$@"
