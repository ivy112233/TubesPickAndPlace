"""Create paired RGB crops and full target-slot masks from recorded insertion frames."""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from tube_sorting.common.calibration.camera.records import camera_signature, checked_reference, file_reference
from tube_sorting.common.calibration.camera.transforms import from_pose, inverse, rigid
from tube_sorting.common.vision.observation.slot_boundary import BoundaryOptions
from tube_sorting.common.vision.observation.slot_local_sides import _intersection
from tube_sorting.common.vision.observation.target_boundary import saved_inputs, slot_plane_homography


CROP_SIZE_WH_PX = (192, 256)
CROP_WIDTH_PITCHES = 3.25
TARGET_VERTICAL_FRACTION = .31
PITCH_PX = BoundaryOptions().pitch_px
RECTIFIED_SIZE_PX = 4 * PITCH_PX


def read_json(path):
    return json.loads(path.read_text())


def rack_signal(patch):
    """Use the grid around the target, excluding red caps and dark foreground."""
    hue, saturation, value = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    red = ((hue <= 15) | (hue >= 165)) & (saturation >= 70)
    invalid = cv2.dilate((red | (value < 38)).astype(np.uint8), np.ones((9, 9), np.uint8))
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), .9), invalid == 0


@dataclass
class SlotReference:
    slot: str
    camera: dict
    prior: dict
    pitch_m: list
    half_clear_height_px: float
    clear_width_pitch: float
    quad_rectified_px: np.ndarray
    gray: np.ndarray
    valid_pixels: np.ndarray
    sources: dict

    @classmethod
    def load(cls, session: Path, report: dict):
        preparation = session / "preparation"
        if report.get("reused_alignment") is not None:
            preparation = checked_reference(report["reused_alignment"], session).parent
        aligned = read_json(preparation / "aligned_pose.json")
        index = aligned["aligned_step_index"]
        if type(index) is not int or index < 0 or aligned["servo_status"] != "aligned":
            raise ValueError("No successful empty-gripper alignment step")
        step = preparation / "servo" / f"step_{index:03d}"
        image, homography, _, width, source = saved_inputs(step, BoundaryOptions(), .482)
        boundary_path = step / "boundary/boundary.json"
        boundary = read_json(boundary_path)
        if (boundary["status"] != "candidate" or any(item["slot"] != report["slot"]
                    for item in (aligned, boundary, source))
                or not np.allclose(homography, boundary["image_to_rectified"])
                or boundary["sources"]["image"]["sha256"] != source["sources"]["image"]["sha256"]):
            raise ValueError("Empty-gripper boundary and reference image do not match this slot")
        refs = source["sources"]
        prior = read_json(Path(refs["prior"]["path"]))
        camera = read_json(Path(refs["camera"]["path"]))
        if camera_signature(camera) != prior["camera_signature"]:
            raise ValueError("Reference camera differs from the slot projection camera")
        rack = read_json(Path(refs["geometry"]["path"]))["racks"]["2"]
        pitch_m = rack["slot_pitch_m"]
        height_px = PITCH_PX * rack["slot_clear_width_m"] / pitch_m[0]
        bottom = boundary["lines_rectified"]["lower"]
        top = {**bottom, "intercept": bottom["intercept"] - height_px}
        left, right = (boundary["global_sides"][name]["line"] for name in ("left", "right"))
        quad = np.array([_intersection(edge, side) for edge, side in
                         ((top, left), (top, right), (bottom, right), (bottom, left))], dtype=float)
        if quad.shape != (4, 2) or not np.isfinite(quad).all():
            raise ValueError("Cannot complete the reference slot quadrilateral")
        patch = cv2.warpPerspective(image, homography, (RECTIFIED_SIZE_PX, RECTIFIED_SIZE_PX))
        gray, valid = rack_signal(patch)
        return cls(report["slot"], camera, prior, pitch_m, height_px / 2, width, quad, gray, valid,
                   {**refs, "boundary": file_reference(boundary_path)})

    def render(self, image: np.ndarray, pose):
        """Use the frame pose for coarse geometry, then register the surrounding grid."""
        if image is None or image.shape != (self.camera["height"], self.camera["width"], 3):
            raise ValueError("Insertion image resolution differs from the reference camera")
        camera_rack = (inverse(from_pose(pose) @ rigid(self.prior["T_flange_camera"]))
                       @ rigid(self.prior["T_base_rack"]))
        homography = slot_plane_homography(self.prior["rack_xyz_m"], self.pitch_m, camera_rack,
                                          self.camera, PITCH_PX)
        patch = cv2.warpPerspective(image, homography, (RECTIFIED_SIZE_PX, RECTIFIED_SIZE_PX))
        gray, valid = rack_signal(patch)
        valid &= self.valid_pixels
        centre = RECTIFIED_SIZE_PX / 2
        half_width = PITCH_PX * self.clear_width_pitch / 2
        margin = PITCH_PX // 5
        valid[:margin] = valid[-margin:] = False
        valid[:, :margin] = valid[:, -margin:] = False
        # Exclude the projected opening and the central strip below it that the tube travels through.
        valid[round(centre - self.half_clear_height_px):,
              round(centre - half_width - 6):round(centre + half_width + 6)] = False
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 120, 1e-6)
        score, transform = cv2.findTransformECC(self.gray, gray, np.eye(2, 3, dtype=np.float32),
                                               cv2.MOTION_TRANSLATION, criteria, valid.astype(np.uint8)*255, 5)
        shift = transform[:, 2]
        # The rack repeats every slot pitch. Beyond half a pitch correspondence is ambiguous.
        if not np.isfinite([score, *shift]).all() or np.any(abs(shift) >= PITCH_PX / 2):
            raise ValueError("Registration correction exceeds the target slot neighbourhood")
        fitted = cv2.transform(self.quad_rectified_px[None], transform)[0]
        predicted = np.array([[centre-half_width, centre-self.half_clear_height_px],
                              [centre+half_width, centre-self.half_clear_height_px],
                              [centre+half_width, centre+self.half_clear_height_px],
                              [centre-half_width, centre+self.half_clear_height_px]])
        raw_quad, original_quad = cv2.perspectiveTransform(
            np.array([fitted, predicted]), np.linalg.inv(homography))
        if (not np.isfinite(raw_quad).all() or np.any(raw_quad < 0)
                or np.any(raw_quad >= np.array(image.shape[1::-1]))):
            raise ValueError("Registered target slot extends outside the wrist image")

        width, height = CROP_SIZE_WH_PX
        clear_width_px = (np.linalg.norm(raw_quad[1] - raw_quad[0])
                          + np.linalg.norm(raw_quad[2] - raw_quad[3])) / 2
        if clear_width_px <= 0:
            raise ValueError("Registered target has no usable width")
        scale = width / (CROP_WIDTH_PITCHES * clear_width_px / self.clear_width_pitch)
        offset = [width / 2, height * TARGET_VERTICAL_FRACTION] - scale * raw_quad.mean(axis=0)
        raw_to_crop = np.array([[scale, 0, offset[0]], [0, scale, offset[1]]])
        crop = cv2.warpAffine(image, raw_to_crop, CROP_SIZE_WH_PX, flags=cv2.INTER_LINEAR)
        crop_quad = cv2.transform(raw_quad[None], raw_to_crop)[0]
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(crop_quad).astype(np.int32), 255)
        return crop, mask, {"status": "registered", "slot": self.slot, "size_wh_px": list(CROP_SIZE_WH_PX),
                            "original_target_quad_raw_px": original_quad.tolist(),
                            "target_quad_raw_px": raw_quad.tolist(), "target_quad_crop_px": crop_quad.tolist(),
                            "raw_to_crop": raw_to_crop.tolist(), "ecc": float(score),
                            "registration_shift_rectified_px": shift.tolist(),
                            "boundary_basis": "reference_lower_and_sides_with_nominal_top_transferred_by_grid"}
