#!/usr/bin/env bash
set -euo pipefail
system_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
version="${1:-}"
case "$version" in
  V4) project_dir="$system_root/projects/tube_sorting"; source_dir="$project_dir/src" ;;
  *) printf 'Usage: %s V4 [python arguments...]\n' "$0" >&2; exit 2 ;;
esac
shift
cd -- "$project_dir"
exec env -u PYTHONPATH PYTHONPATH="$source_dir:$system_root/projects" PYTHONNOUSERSITE=1 \
  PYTHONDONTWRITEBYTECODE=1 "$system_root/.venv/bin/python" "$@"
