"""Alternative learned semantic rack corners feeding the same CAD geometry."""

import json
from pathlib import Path

import cv2
import numpy as np

from ..grasp.center import decode_heatmaps
from tube_sorting.common.workflow.errors import TaskError


class LearnedRackLocator:
    def __init__(self, path):
        if path is None:
            raise TaskError("recognition", "rack_model_missing", "Select a trained semantic rack-keypoint model")
        import onnxruntime as ort
        self.metadata = json.loads(Path(path).with_suffix(".json").read_text())
        if self.metadata.get("schema") != "piper-v4-rack-keypoints-v1":
            raise ValueError("Expected V4 semantic rack-keypoint model")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def correspondences(self, frame, rack):
        h, w = frame.color.shape[:2]
        size = self.metadata["input_size"]
        image = cv2.cvtColor(cv2.resize(frame.color, (size, size)), cv2.COLOR_BGR2RGB)
        outputs = self.session.run(None, {self.session.get_inputs()[0].name: image.astype(np.float32).transpose(2, 0, 1)[None]/255.})
        points = decode_heatmaps(outputs[0][0])*[w-1, h-1]
        visible = np.asarray(outputs[2]).ravel() > 0
        semantic = rack.data["keypoints_m"]
        obj, img = [], []
        for name, point, present in zip(self.metadata["keypoints"], points, visible):
            if present and name in semantic:
                obj.append(semantic[name]); img.append(point)
        if len(obj) < 4:
            raise TaskError("recognition", "rack_pose_missing", "Fewer than four semantic rack keypoints available")
        return obj, img
