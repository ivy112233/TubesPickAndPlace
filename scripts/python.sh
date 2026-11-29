#!/usr/bin/env bash
set -euo pipefail
system_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
version="${1:-}"
case "$version" in
  V1.6) source_dir="$system_root/V1.6" ;;
  V4) source_dir="$system_root/V4/src" ;;
  *) printf 'Usage: %s V1.6|V4 [python arguments...]\n' "$0" >&2; exit 2 ;;
esac
shift
cd -- "$system_root/$version"
exec env -u PYTHONPATH PYTHONPATH="$source_dir" PYTHONNOUSERSITE=1 \
  PYTHONDONTWRITEBYTECODE=1 "$system_root/.venv/bin/python" "$@"
