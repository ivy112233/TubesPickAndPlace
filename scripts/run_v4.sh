#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ${1:-} == --legacy ]]; then
    shift
    exec "$script_dir/../projects/tube_sorting/scripts/run_visual_servo.sh" "$@"
fi
exec "$script_dir/../projects/tube_sorting/scripts/run_ppo.sh" "$@"
