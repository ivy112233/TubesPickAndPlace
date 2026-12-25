#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$script_dir/../../../scripts/python.sh" V4 -m wrist_tube_sorter.interface.cycle_gui "$@"
