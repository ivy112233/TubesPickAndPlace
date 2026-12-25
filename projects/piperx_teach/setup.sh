#!/usr/bin/env bash
# Only prepares this directory. No system packages, hardware access or network.
set -euo pipefail
cd -- "$(dirname -- "$0")"
umask 077
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INDEX=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/python3.10 -c 'import platform; assert platform.machine()=="x86_64"'
sha256sum --check --quiet deps.sha256
if [ ! -x .venv/bin/python ]; then
    /usr/bin/python3.10 -m venv --without-pip .venv
fi
py=.venv/bin/python
if ! "$py" -m pip --version >/dev/null 2>&1; then
    installer=vendor/pip-24.3.1-py3-none-any.whl
    PYTHONPATH="$PWD/$installer" "$py" -m pip install --ignore-installed --no-index --no-deps "$installer"
fi
"$py" -m pip install --no-index --find-links wheelhouse wheelhouse/*.whl vendor/pyagxarm-1.0.0-py3-none-any.whl
"$py" -m pip check
"$py" - <<'PY'
from pathlib import Path
import sys
import can, h5py, numpy, PIL, pyAgxArm, pyrealsense2
for mod in (can, h5py, numpy, PIL, pyAgxArm, pyrealsense2):
    assert Path(mod.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),mod
print("独立 Python 环境就绪，未打开设备。")
PY
sha256sum deps.sha256 > .venv/installed.sha256
