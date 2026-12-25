"""Real D435 + D415 inputs. Images at this module's boundary are RGB."""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

from tube_sorting.common.calibration.camera.marker import detect_marker_corners, rack_marker
from tube_sorting.common.calibration.camera.rack_pose import solve_placement_poses
from tube_sorting.common.calibration.camera.transforms import rigid
from tube_sorting.common.vision.observation.inputs import normalize_camera
from tube_sorting.common.vision.observation.rack_refinement import _project
from tube_sorting.common.vision.observation.red_occupancy import estimate_occupancy

from .policy import ROOT, digest, order, require, rgb
from .calibration import wrist

GEOMETRY = Path("data/geometry/central_aruco/rack_geometry_m.json")
HAND_EYE = Path("data/calibration/handeye_wrist_d435_20261015_circles_session_01_park_r02.json")
CALIBRATION = json.loads((ROOT / "calibration/registration.json").read_bytes())
SERIAL = ("801212071416", "211622069098")


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def save_rgb(path: Path, image: np.ndarray) -> None:
    require(cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)), "Image write failed")


def check_camera(camera: dict, side: bool) -> dict:
    c = normalize_camera(camera, serial=SERIAL[int(side)], image_size=(640, 480))
    expected = CALIBRATION["side" if side else "wrist"]["K"]
    require(np.allclose(c["matrix"], expected, rtol=0, atol=1e-4)
            and not np.any(c["distortion"]), "Calibration changed")
    return c


def check_frame(frame: np.ndarray) -> None:
    require(frame.shape == (480, 640, 3) and frame.dtype == np.uint8, "Bad RGB profile")


class SideFields(NamedTuple):
    shift: np.ndarray
    offsets: tuple
    counts: list
    reliable: np.ndarray


def side_fields(side: np.ndarray) -> SideFields:
    """Register the entire side frame once, before the operator chooses slots."""
    check_frame(side)
    if hasattr(cv2.aruco, "ArucoDetector"):
        shift = rgb.tag_center(side) - rgb.project(rgb.TAG)
    else:
        params = cv2.aruco.DetectorParameters_create()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_CONTOUR
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        corners, ids, _ = cv2.aruco.detectMarkers(
            cv2.cvtColor(side, cv2.COLOR_RGB2GRAY), dictionary, parameters=params)
        require(ids is not None, "D415 central tag missing")
        ref = rgb.project(rgb.TAG)
        centers = [p[0].mean(0) for p, i in zip(corners, ids.ravel())
                   if i == 4 and np.linalg.norm(p[0].mean(0) - ref) < np.linalg.norm(p[0, 0] - p[0, 2])]
        require(len(centers) == 1, "D415 tag ambiguity")
        shift = centers[0] - ref
    return SideFields(shift, *rgb.side_registration(side, shift))


def select_side(fields_at_obs3: SideFields, pair: tuple[str, str]) -> rgb.Instruction:
    """Read the chosen rim and cell from the OBS3 planes."""
    shift, fields, counts, reliable = fields_at_obs3
    a, b = map(rgb.NAMES.index, pair)
    uv = np.array([rgb.project(rgb.lattice(rgb.RIM)[a]) + fields[0][a],
                   rgb.project(rgb.lattice(rgb.CELL)[b]) + fields[1][b]])
    return rgb.Instruction(pair, uv, fields[0][a], shift, fields[1][b], counts, bool(reliable[a]), False)


def side_marks(side: np.ndarray, pair: tuple[str, str]) -> rgb.Instruction:
    """V5 two-plane registration with an OpenCV 4.5 compatible tag detector."""
    pair = order(*pair)
    fields = side_fields(side)
    marks = select_side(fields, pair)
    for name, plane, field, p in zip(pair, (rgb.RIM, rgb.CELL), fields.offsets, marks.uv, strict=True):
        grid = rgb.lattice(plane)
        require(rgb.selected_pixel(p, grid, field) == name, "D415 identity mismatch")
        require(rgb.selected_pixel(p, grid, np.zeros((200, 2))) == name,
                "Camera/rack moved beyond the commissioned cell")
    return marks


def destination_signal(side: np.ndarray, marks: rgb.Instruction) -> dict:
    """A credible annulus at mouth height can veto a slot, never prove it empty."""
    fields, _, direct = rgb.side_registration(side, marks.tag_offset)
    i = rgb.NAMES.index(marks.pair[1])
    return dict(destination_rim_direct=bool(direct[i]),
                destination_rim_uv=rgb.project(rgb.lattice(rgb.RIM)[i]) + fields[0][i])


class Survey:
    def __init__(self, pair: tuple[str, str], camera: dict, side_camera: dict,
                 handeye: Path = HAND_EYE):
        self.pair = order(*pair)
        self.camera = check_camera(camera, False)
        check_camera(side_camera, True)
        require(digest(handeye) == CALIBRATION["hashes"]["A/handeye.json"], "Hand-eye changed")
        require(digest(GEOMETRY) == "b0991c4658c88176409285b734344d8226e94b04b4226f9e9a63438d01600538",
                "Geometry changed")
        self.hand = rigid(read(handeye)["T_flange_camera"])
        self.geometry = read(GEOMETRY)
        self.slots = {}
        self.present = {}
        self.poses = {}

    def register(self, image: np.ndarray, side: np.ndarray, flange: np.ndarray, out: Path) -> dict:
        check_frame(image)
        self.marks = side_marks(side, self.pair)
        signal = destination_signal(side, self.marks)
        require(self.marks.direct_rim, "Unconfirmed D415 source rim at survey")
        require(not signal["destination_rim_direct"], "D415 saw a rim at the destination")
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        target, _ = rack_marker(self.geometry["racks"]["1"])
        corners = detect_marker_corners(bgr, target, roi=(280, 180, 120, 120))
        by_box = {key[0]: key[1:] for key in self.pair}
        _, pose = solve_placement_poses(bgr, self.camera, self.geometry, {"4": corners}, 4,
                                        max_reprojection_px=1., target_slot=by_box["B"],
                                        source_slot=by_box["A"])
        fit = pose["refinement"]
        require(fit["status"] == "refined" and set(fit["supported_boxes"]) == {"1", "2"},
                "Wrist survey lacks both visual fits")
        transform = rigid(pose["T_camera_rack"])
        overlay = image.copy()
        targets = {}
        for rack, box in zip("AB", ("1", "2")):
            geometry = self.geometry["racks"][box]
            self.poses[rack] = rigid(flange) @ self.hand @ transform
            slots = self.slots[rack] = np.array([geometry["slots_m"][n] for n in wrist.NAMES])
            top = slots + [0., 0., geometry["tube_mouth_height_m"]]
            uv = _project(top, transform, self.camera)
            pitch = cKDTree(uv).query(uv, k=2)[0][:, 1]
            _, records = estimate_occupancy(bgr, wrist.NAMES, uv, pitch)
            self.present[rack] = np.array([r["occupied"] is True and not r["review_reasons"]
                                            for r in records])
            i = wrist.NAMES.index(by_box[rack])
            src = rack == self.pair[0][0]
            require(records[i]["occupied"] is src and not records[i]["review_reasons"],
                    f"{rack}{by_box[rack]} occupancy uncertain or incorrect")
            p = (uv if src else _project(slots, transform, self.camera))[i]
            name = rack + by_box[rack]
            targets[name] = dict(pixel_uv=p, occupied=src)
            pos = tuple(np.rint(p).astype(int))
            col = rgb.PICK if src else rgb.PLACE
            cv2.drawMarker(overlay, pos, col, cv2.MARKER_CROSS if src else cv2.MARKER_DIAMOND, 17, 2)
            cv2.putText(overlay, name, (pos[0] + 10, pos[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, .6, col, 2)
        save_rgb(out / "survey_wrist.png", overlay)
        save_rgb(out / "survey_side.png", self.marks.mark(side, True))
        return dict(wrist=targets, refinement=fit, side=dict(self.marks.record(), **signal))
