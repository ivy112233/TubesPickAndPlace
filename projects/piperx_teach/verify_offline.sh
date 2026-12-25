#!/usr/bin/env bash
# Verification only. All CAN and both image sources are synthetic.
set -euo pipefail
cd -- "$(dirname -- "$0")"
umask 077
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
sha256sum -c --quiet code.sha256
sha256sum -c --quiet deps.sha256
d="validation/offline_$(date +%Y%m%d_%H%M%S_%N)"
mkdir "$d"
echo "$d"
cp code.sha256 "$d"/
./run.sh A --demo --output "$d" | tee "$d/demo.log"
py=.venv/bin/python
(
    export PYTHONPATH="$PWD/validation/testlib"
    "$py" -m pytest -q -p no:cacheprovider --disable-warnings --tb=short test_guide.py test_data.py test_station.py test_gripper_off.py | tee "$d/unit.log"
    "$py" -u simulate.py | tee "$d/gravity.log"
    "$py" -u passive_check.py "$d" | tee "$d/passive.log"
)
"$py" -u virtual_check.py > "$d/virtual.log" 2>&1 || { tail -25 "$d/virtual.log"; exit 1; }
tail -1 "$d/virtual.log"
"$py" -u -c 'import integration,sys;integration.test(sys.argv[1])' "$d" > "$d/integration.log" 2>&1 || { tail -25 "$d/integration.log";exit 1; }
tail -5 "$d/integration.log"
echo "PASS. Offline results in $d"
