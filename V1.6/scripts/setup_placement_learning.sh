#!/usr/bin/env bash
# Optional, offline-only dependencies. No camera, CAN or robot process.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
task_python="${PLACEMENT_PYTHON:-../.venv/bin/python}"
"$task_python" -c 'import torch, torchvision; assert tuple(int(x) for x in torch.__version__.split(".")[:2]) >= (2, 5), "PyTorch >= 2.5 required"'
"$task_python" -m pip install -r requirements-placement.txt

ensure_checkout() {
    local task_url="$1" task_directory="$2" task_revision="$3"
    if [[ ! -d "$task_directory/.git" ]]; then
        git clone --filter=blob:none "$task_url" "$task_directory"
        git -C "$task_directory" checkout "$task_revision"
    fi
    if [[ "$(git -C "$task_directory" rev-parse HEAD)" != "$task_revision" ]]; then
        printf 'Existing checkout has a different revision: %s\n' "$task_directory" >&2
        return 1
    fi
}

mkdir -p learning_models/vendor
ensure_checkout https://github.com/facebookresearch/sam2.git \
    learning_models/vendor/sam2 2b90b9f5ceec907a1c18123530e92e794ad901a4
ensure_checkout https://github.com/cvg/DeepLSD.git \
    learning_models/vendor/DeepLSD f7d9d6258c0cd25d4f6eea882853565403d289be
git -C learning_models/vendor/DeepLSD submodule update --init --recursive third_party/pytlsd

# The official optimizer is unused (optimize=False). Import it only on demand
# so line inference does not require Ceres and Progressive-X. No detector math
# or pretrained weights are modified. Refuse an unexpected source layout.
task_patch="$(pwd)/scripts/deeplsd_lazy_refinement.patch"
if git -C learning_models/vendor/DeepLSD apply --check "$task_patch" 2>/dev/null; then
    git -C learning_models/vendor/DeepLSD apply "$task_patch"
else
    git -C learning_models/vendor/DeepLSD apply --reverse --check "$task_patch"
fi

SAM2_BUILD_CUDA=0 "$task_python" -m pip install --no-deps --no-build-isolation \
    -e learning_models/vendor/sam2
"$task_python" -m pip install --no-deps --no-build-isolation \
    learning_models/vendor/DeepLSD/third_party/pytlsd
"$task_python" -m pip install --no-deps --no-build-isolation -e learning_models/vendor/DeepLSD
"$task_python" -m wrist_tube_sorter.placement_learning download-models
"$task_python" -c 'import cv2, numpy, torch, onnx, onnxruntime, sam2, pytlsd; from deeplsd.models.deeplsd import DeepLSD; print("Placement dependencies PASS; NumPy", numpy.__version__, "OpenCV", cv2.__version__, "CUDA", torch.cuda.is_available())'
