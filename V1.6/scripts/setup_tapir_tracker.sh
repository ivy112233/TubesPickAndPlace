#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"
venv_dir="${project_dir}/../.venv"
checkpoint_dir="${project_dir}/models"
checkpoint_path="${checkpoint_dir}/causal_bootstapir_checkpoint.pt"
checkpoint_url="https://storage.googleapis.com/dm-tapnet/bootstap/causal_bootstapir_checkpoint.pt"
tapnet_revision="730cda1c730877cfedbe01bf87fb1cadb78a565d"

python3 -m venv --system-site-packages "${venv_dir}"
"${venv_dir}/bin/python" -m pip install --upgrade pip wheel "setuptools<80"
"${venv_dir}/bin/python" -m pip install \
  --index-url https://download.pytorch.org/whl/cu128 \
  torch torchvision
"${venv_dir}/bin/python" -m pip install dm-tree einshape
"${venv_dir}/bin/python" -m pip install --no-deps \
  "git+https://github.com/google-deepmind/tapnet.git@${tapnet_revision}"
"${venv_dir}/bin/python" -m pip install --no-deps -e "${project_dir}"

mkdir -p "${checkpoint_dir}"
if [[ ! -s "${checkpoint_path}" ]]; then
  "${venv_dir}/bin/python" - "${checkpoint_url}" "${checkpoint_path}" <<'PY'
from pathlib import Path
import sys
import urllib.request

url = sys.argv[1]
destination = Path(sys.argv[2])
temporary = destination.with_suffix(destination.suffix + ".partial")
urllib.request.urlretrieve(url, temporary)
temporary.replace(destination)
PY
fi

cd "${project_dir}"
"${venv_dir}/bin/python" -m wrist_tube_sorter.benchmark_tracker \
  --checkpoint "${checkpoint_path}" \
  --minimum-fps 20 \
  --live-camera \
  --config "${project_dir}/config/wrist_only.yaml"
