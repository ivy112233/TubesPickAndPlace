"""Station-specific V4 integration for the raised, forward-shifted A arm."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack, contextmanager
from pathlib import Path
import time

import cv2
import numpy as np

from tube_sorting.common.calibration.camera.transforms import from_pose
from tube_sorting.common.hardware import can_binding
from tube_sorting.common.hardware.live_camera import LiveCamera
from tube_sorting.common.hardware.ownership import DeviceLease
from tube_sorting.common.hardware.slot_approach import shared_wrist
from tube_sorting.common.workflow import central_auto, central_heights
from tube_sorting.common.workflow import slot_approach_common as slot_approach
from tube_sorting.common.workflow.central_settings import grasp_settings
from tube_sorting.common.workflow.config import Config

from .camera_check import camera, intrinsics
from .control import LOCAL_SPEED, TRANSFER_SPEED, TIP, speed
from .policy import ROOT, require
from .preflight import OBS2, REFERENCE, v4_profile
from .replay import PAIR, save
from .vision import GEOMETRY, HAND_EYE, Survey, destination_signal, save_rgb, side_marks

TUBE_CAN = "002100445547570420303135"


def binding() -> dict:
    if not any((p / "type").read_text().strip() == "280" for p in Path("/sys/class/net").iterdir()):
        raise RuntimeError("No SocketCAN adapter")
    link = can_binding.tube_transport("can0")
    require(link["serial"] == TUBE_CAN, "Only the commissioned tube adapter is allowed")
    return link


def cap_speeds(options: dict) -> None:
    for key, value in options.items():
        if isinstance(value, dict):
            cap_speeds(value)
        elif key.endswith("speed_percent"):
            require(type(value) is int and 1 <= value <= 100, "Invalid V4 speed")
            options[key] = min(LOCAL_SPEED, value)


def archive_settings() -> tuple:
    """Use V4's observation 2 and taught offsets, with in-memory speed caps only."""
    print("读取原 V4 配置，随后应用部署限速。")
    cfg, grasp, height = grasp_settings(argparse.Namespace(
        base_forward_75mm=True, observation_run=OBS2, center_marker_roi=None))
    cap_speeds(grasp)
    cap_speeds(cfg.values)
    # V4 reads this dedicated key only for the high loaded horizontal MoveL.
    cfg.values["central_grasp"]["loaded_transfer_speed_percent"] = speed(TRANSFER_SPEED, transfer=True)
    print(f"高位转运 {TRANSFER_SPEED}%，抓取、放置和按压 {LOCAL_SPEED}%，观察与伺服上限 {LOCAL_SPEED}%。")
    require(np.allclose(grasp["tcp_offset_flange_m"], TIP) and height == .279, "Wrong TCP or Z")
    profile = v4_profile(PAIR)
    require(set(central_auto.insertion_speeds(profile).values()) == {LOCAL_SPEED},
            "V4 insertion/press speed does not match the deployment")
    central_auto.check_grasp(profile, grasp)
    pcfg = Config.load(overrides={"observation": {"rack_geometry_path": str(GEOMETRY)}}).with_observation("3")
    pcfg.values["survey_seed"] = central_heights.observation_target(
        pcfg, pcfg["survey_seed"], "tcp_pose", x_shift_mm=central_heights.SURVEY_X_SHIFT_MM)
    cap_speeds(pcfg.values)
    p = slot_approach.load_settings(pcfg.path("config/slot_approach.yaml"))
    p.pop("rack_pose", None)
    p.pop("teaching_grip", None)
    limit = p.pop("slot_projection_pose")["max_reprojection_px"]
    p.update(auto_source=PAIR[0][1:], center_marker_roi=[280, 180, 120, 120],
             center_marker_max_reprojection_px=limit, base_rise_mm=central_heights.BASE_RISE_MM,
             observation_x_shift_mm=central_heights.SURVEY_X_SHIFT_MM, observation_position="3",
             speed_percent=LOCAL_SPEED, coarse_speed_percent=LOCAL_SPEED, central_placement=True,
             central_action="align", observation_gripper_width_m=0., gripper_width_m=.040,
             target_flange_z_m=.257, transit_flange_z_m=.257, placement_demo={"enabled": False})
    for box in p["occupancy"].values():
        box.update(offset_x_px=0., offset_y_px=0.)
    servo = p["servo"]
    servo.update(capture_window_s=.8, capture_joint_span_rad=.002, confirmation_window_s=.2,
                 reuse_arrival_view=True, rolling_stationary=True, consistent_recheck=True,
                 near_target_min_step_m=servo["central_near_min_step_m"],
                 geometric_reserve_px=servo["tolerance_px"] + servo["alignment_stability_px"],
                 tolerance_px=servo["central_tolerance_px"], live_preview=False,
                 enabled=True, reference_path=str(REFERENCE.resolve()), reuse_reference_at_changed_width=False)
    cap_speeds(p)
    for options in (p, grasp):
        require(cfg.path(options["handeye_path"]) == HAND_EYE.resolve(), "Hand-eye path mismatch")
    return cfg, grasp, profile, pcfg, p


class UnpairedFrame(ValueError):
    """At rest, discard one unmatched exposure without advancing the GRU."""


class Rig:
    def __init__(self, config, out: Path):
        self.config, self.out = config, out
        self.side_buffer = deque(maxlen=60)
        self.latest = [-1, -1]
        self.skipped_wrist = []
        self.stopped = False

    def is_set(self) -> bool:
        if self.stopped or (ROOT / "STOP").exists():
            self.stopped = True
        return self.stopped

    def set(self) -> None:
        self.stopped = True

    def check(self) -> None:
        require(not self.is_set(), "Operator stop")
        for stream in (self.wrist, self.side):
            if stream.error is not None:
                raise RuntimeError("RGB stream failed") from stream.error
            frame = stream.latest
            require(frame is not None and 0 <= time.monotonic() - frame.timestamp < .25,
                    "Stale camera stream")

    def closest(self, timestamp: float, device_ms: float, *, after_number=-1):
        # Include the first D415 exposure after the wrist frame as a candidate.
        self.check()
        if (self.side.latest.timestamp < timestamp or
                self.side.latest.source_frame_number <= after_number):
            self.side.capture()

        def skew(f):
            return max(abs(f.timestamp - timestamp), abs(f.source_timestamp_ms - device_ms) / 1000)

        frames = self.side_buffer.copy()
        candidates = [f for f in frames if f.source_frame_number > after_number]
        require(candidates, "No new D415 frame")
        side = min(candidates, key=skew)
        if skew(side) > 1 / 30:
            raise UnpairedFrame("Unpaired frames")
        # The cameras free-run. At a phase crossing, the best D415 frame may
        # already be used. Wait for a new wrist exposure, do not reuse a frame.
        if any(f.source_frame_number == after_number and skew(f) < skew(side) for f in frames):
            raise UnpairedFrame("Closest D415 frame already used")
        return side

    def next_pair(self) -> tuple:
        last_w = self.latest[0]
        for attempt in range(2):
            w = self.wrist.capture()
            require(w.source_frame_number > last_w, "Duplicate or regressing frame")
            try:
                s = self.closest(w.timestamp, w.source_timestamp_ms, after_number=self.latest[1])
            except UnpairedFrame as exc:
                self.skipped_wrist.append(dict(frame=w.source_frame_number, reason=str(exc)))
                if attempt:
                    raise
                self.check()
                last_w = w.source_frame_number
                continue
            self.latest = [w.source_frame_number, s.source_frame_number]
            self.check()
            return w, s

    @contextmanager
    def session(self):
        with ExitStack() as stack:
            lease = DeviceLease(self.config)
            stack.callback(lease.close)
            cameras = []
            for side in (False, True):
                raw = camera(self.config, side)
                raw.start()
                stream = LiveCamera(raw, self.side_buffer.append if side else lambda _: None)
                stack.callback(stream.stop)
                cameras.append(stream)
            self.wrist, self.side = cameras
            self.side.capture()
            w, s = self.next_pair()
            self.survey = Survey(PAIR, intrinsics(self.config, self.wrist, w, False),
                                 intrinsics(self.config, self.side, s, True))
            preview = cv2.cvtColor(s.color, cv2.COLOR_BGR2RGB)
            save_rgb(self.out / "before_motion.png", preview)
            self.preview = destination_signal(preview, side_marks(preview, PAIR))
            save(self.out / "preview.json", self.preview)
            try:
                with shared_wrist(self.config, self.wrist, lease, self.check):
                    yield self
            finally:
                save(self.out / "unpaired.json", dict(skipped_wrist=self.skipped_wrist))
