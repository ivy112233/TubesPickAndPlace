"""One observation estimates rack pose; slot numbering comes from geometry."""

import json
import time
from dataclasses import replace

import cv2
import numpy as np

from .geometry import RackGeometry
from ..grasp.center import roi_size_from_pitch
from tube_sorting.common.workflow.errors import TaskError


class ArucoLocator:
    def __init__(self, dictionary="DICT_4X4_50"):
        if not hasattr(cv2, "aruco") or not dictionary.startswith("DICT_"):
            raise RuntimeError("Marker detection requires an OpenCV ArUco dictionary")
        aruco = cv2.aruco
        constant = getattr(aruco, dictionary, None)
        if constant is None:
            raise ValueError(f"Unknown OpenCV marker dictionary: {dictionary}")
        self.dictionary_name = dictionary
        self.dictionary = aruco.getPredefinedDictionary(constant)
        self.parameters = aruco.DetectorParameters_create() if hasattr(aruco, "DetectorParameters_create") else aruco.DetectorParameters()
        # Keep fully visible survey markers detectable close to the image edge.
        self.parameters.minDistanceToBorder = 1
        self.parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX

    def correspondences(self, frame, rack):
        if rack.data.get("marker_dictionary", self.dictionary_name) != self.dictionary_name:
            raise ValueError("Configured marker dictionary differs from rack geometry")
        if hasattr(cv2.aruco, "ArucoDetector"):
            detector = cv2.aruco.ArucoDetector(self.dictionary, self.parameters)
            corners, ids, _ = detector.detectMarkers(frame.color)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(frame.color, self.dictionary, parameters=self.parameters)
        object_points, image_points = [], []
        tags = rack.data.get("tags", {})
        if ids is not None:
            for image, identifier in zip(corners, ids.ravel()):
                if str(identifier) not in tags:
                    continue
                metric = np.asarray(tags[str(identifier)]["corners_m"], float)
                if metric.shape != (4, 3):
                    raise ValueError("Each tag needs four metric corners in detector corner order")
                object_points.extend(metric)
                image_points.extend(image.reshape(4, 2))
        if len(object_points) < 4:
            raise TaskError("recognition", "rack_pose_missing", "No configured rack tag was visible in the observation frame")
        return object_points, image_points


class AprilTagLocator(ArucoLocator):
    def __init__(self, family="tag36h11"):
        names = {"tag36h11": "DICT_APRILTAG_36h11", "tag25h9": "DICT_APRILTAG_25h9", "tag16h5": "DICT_APRILTAG_16h5"}
        if family not in names:
            raise ValueError(f"Unknown AprilTag family: {family}")
        super().__init__(names[family])


def make_locator(config):
    settings = config["observation"]
    if settings["backend"] == "aruco":
        return ArucoLocator(settings["aruco_dictionary"])
    if settings["backend"] == "apriltag":
        return AprilTagLocator(settings["tag_family"])
    if settings["backend"] == "learned":
        from .learned import LearnedRackLocator
        return LearnedRackLocator(config.path(settings["keypoint_model"]))
    raise ValueError("Unknown rack locator backend")


class Observation:
    def __init__(self, config, cameras, center_estimator, locator=None):
        self.config, self.cameras, self.center_estimator = config, cameras, center_estimator
        data = json.loads(config.path(config["observation"]["rack_geometry_path"]).read_text())
        self.racks = {str(k): RackGeometry(v) for k, v in data["racks"].items()}
        self.locator = locator if locator is not None else make_locator(config)

    def locate(self, box, slot):
        if str(box) not in self.racks:
            raise TaskError("recognition", "rack_geometry_missing", f"Import measured/CAD geometry for box {box}")
        rack = self.racks[str(box)]
        if rack.mouth_height_m is None:
            raise TaskError("recognition", "mouth_height_missing",
                            "Import the measured tube mouth height above the rack grid")
        frame = self.cameras.get("wrist", captured_after=time.monotonic())
        obj, img = self.locator.correspondences(frame, rack)
        camera = rack.data.get("camera", {})
        if camera:
            from .inputs import normalize_camera
            camera = normalize_camera(
                camera, serial=frame.serial if "serial" in camera else None,
                image_size=(frame.color.shape[1], frame.color.shape[0]) if "width" in camera else None,
            )
        points = rack.project(obj, img, intrinsics=camera.get("matrix"),
                              distortion=camera.get("distortion"), plane="mouth")
        hint = points[slot]
        height, width = frame.color.shape[:2]
        if not 0 <= hint[0] < width or not 0 <= hint[1] < height:
            raise TaskError("recognition", "target_outside_image", "Projected source slot is outside the observation image", slot=slot)
        pitch = min(float(np.linalg.norm(point-hint)) for name, point in points.items() if name != slot)
        settings = self.config["grasp"]
        size = roi_size_from_pitch(pitch, maximum=settings["roi_size_px"],
                                   minimum=settings["roi_min_px"], fraction=settings["roi_pitch_fraction"])
        center = self.center_estimator.estimate(frame, hint, size)
        diagnostics = dict(center.diagnostics, roi_size_px=size, projected_pitch_px=pitch,
                           projection_plane="mouth", tube_mouth_height_m=rack.mouth_height_m,
                           projected_mouth_hint_px=hint.tolist())
        radius = float(np.clip(pitch*settings["query_radius_pitch_fraction"], 1.01, .49*size))
        center = replace(center, radius_px=radius, diagnostics=diagnostics)
        return frame, center, points
