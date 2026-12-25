#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_runner="$script_dir/../../../scripts/python.sh"

if (( $# == 0 )); then
    exec "$python_runner" V4 -m ppo.weights
fi
if [[ $# != 1 || $1 == -h || $1 == --help ]]; then
    printf '用法  %s [actor.pt]\n不传文件时只核对当前权重。安装前请关闭工作站，仅使用可信的 Grid02 TorchScript 文件。\n' "${0##*/}"
    if (( $# != 1 )); then exit 2; fi
    exit 0
fi

# The shared Python launcher changes directory. Resolve the caller's path first.
actor="$(realpath -e -- "$1")"
if [[ ! -f "$actor" || ! -r "$actor" ]]; then
    printf '无法读取权重文件 %s\n' "$actor" >&2
    exit 1
fi
exec "$python_runner" V4 -m ppo.weights "$actor"
