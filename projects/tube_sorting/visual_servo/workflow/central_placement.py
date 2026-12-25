"""Central placement teaching with an optional removable alignment tube."""

import json
from pathlib import Path
from time import time_ns

import numpy as np

from tube_sorting.common.calibration.camera.rack_pose import load_observation
from tube_sorting.common.calibration.camera.records import checked_reference, file_reference
from tube_sorting.common.calibration.camera.transforms import from_pose, pose_distance
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow.central_heights import pixel_context_matches
from .placement_servo import ServoMotion
from .placement_teaching import FeedbackXYTeaching


def context(settings: dict) -> dict:
    return {key: settings[key] for key in (
        "target_flange_z_m", "target_flange_rpy_rad", "gripper_width_m", "tcp_offset_flange_m")}


def _require_same_pose(before, after):
    distance, angle = pose_distance(from_pose(before), from_pose(after))
    if distance > .0005 or angle > .01:
        raise ValueError("张爪前后或移除试管期间法兰发生偏移，停止保存，请重新示教")


class CentralTeaching(FeedbackXYTeaching):
    """The operator confirms physical alignment and the detected boundary on the same frame."""

    mode = "central_placement"

    def __init__(self, config, settings, devices, target, output):
        options = settings["servo"]
        super().__init__(config, settings, devices, target, output,
                         step_m=settings["teaching_step_m"], max_offset_m=options["maximum_travel_m"])
        self.jog_options = options
        self.jog_limit_key = "near_target_max_step_m"
        # Use the full stationary window required for a reusable observation.
        capture = dict(settings, servo=dict(options, capture_window_s=.8, capture_joint_span_rad=.002))
        self.motion = ServoMotion(config, capture, devices, target, output, None)
        self.observation = None

    def freeze_pair(self):
        self._stalled_step = None
        directory = self.output / "teaching" / str(time_ns())
        self.observation, frame, camera = self.motion.capture_view(directory)
        return frame, camera, directory / "current/frame.json"

    def save_reference(self, frame_path: Path) -> Path:
        observation = self.observation
        detection = observation["detection"]
        if (detection["status"] != "candidate" or detection["slot"] != self.target["slot"]
                or observation["frame"] != file_reference(frame_path)):
            raise ValueError("冻结帧与目标槽或下边界不一致，请重新采图")
        actual = self.checked_snapshot()
        distance, angle = pose_distance(from_pose(actual.tcp_pose), from_pose(observation["pose"]))
        if distance > .0005 or angle > .01:
            raise ValueError("冻结后机械臂发生移动，请按 R 重新示教")
        boundary = frame_path.parent.parent / "boundary/boundary.json"
        record = {
            "kind": "central_empty_jaw_placement", "schema_version": 1,
            "box_id": 2, "slot": self.target["slot"], "context": context(self.settings),
            "operator_confirmed_physically_aligned": True, "target_feature": "lower_boundary_midpoint",
            "desired_uv": detection["midpoint_uv"], "camera_signature": observation["camera_signature"],
            "frame": observation["frame"], "boundary": file_reference(boundary),
            "handeye": file_reference(self.config.path(self.settings["handeye_path"])),
            "flange_pose_m_rad": actual.tcp_pose, "joint_rad": actual.joint_rad,
            "actual_gripper_width_m": actual.gripper_m,
        }
        if self.settings.get("teaching_grip"):
            record["tube_alignment"] = file_reference(self.output / "tube_alignment.json")
        path = self.output / "placement_reference.json"
        atomic_json(path, record)
        return path


class TubeTeaching(CentralTeaching):
    """Grip only at the target. Once released, XY stays locked even during retakes."""

    def __init__(self, config, settings, devices, target, output):
        super().__init__(config, dict(settings), devices, target, output)
        self.open_width = self.settings["gripper_width_m"]
        self.tube_phase = "loading"
        self.tube_events = {}

    def _settled(self):
        self.devices.arm.driver.wait_for_tcp_still(timeout_s=self.settings["servo"]["capture_timeout_s"])
        return self.checked_snapshot()

    def _record(self, name, snapshot):
        self.tube_events[name] = {
            "flange_pose_m_rad": snapshot.tcp_pose, "joint_rad": snapshot.joint_rad,
            "gripper_width_m": snapshot.gripper_m, "force_n": snapshot.force_n,
            "captured_at": snapshot.captured_at,
        }
        atomic_json(self.output / "tube_alignment.json", {
            "slot": self.target["slot"], "grip": self.settings["teaching_grip"], **self.tube_events})

    def grip_tube(self) -> float:
        if self.tube_phase != "loading":
            raise ValueError("本次示教已夹过试管")
        before = self._settled()
        grip = self.settings["teaching_grip"]
        self.devices.arm.move_gripper(grip["width_m"], grip["force_n"], grasp=True)
        # Contact can stop the fingers before the commanded gap. Keep O
        # available for a supported release if the gap is outside tolerance.
        self.settings["gripper_width_m"] = self.devices.snapshot().gripper_m
        after = self._settled()
        _require_same_pose(before.tcp_pose, after.tcp_pose)
        self._record("after_grip", after)
        if abs(after.gripper_m - grip["width_m"]) <= self.settings["gripper_tolerance_m"]:
            self.settings["gripper_width_m"] = grip["width_m"]
            self.tube_phase = "gripped"
        else:
            self.tube_phase = "release_only"
        return after.gripper_m

    def confirm_grip(self) -> None:
        if self.tube_phase != "gripped":
            raise ValueError("请先夹管")
        self._record("confirmed_clear", self.checked_snapshot())
        self.tube_phase = "xy"

    def move(self, axis: int, sign: int) -> dict:
        if self.tube_phase != "xy":
            raise ValueError("仅在确认夹稳且管底悬空后允许微调，张爪后 XY 锁定")
        return super().move(axis, sign)

    def release_tube(self) -> str:
        if self.tube_phase not in ("xy", "gripped", "release_only"):
            raise ValueError("当前阶段不能张爪")
        aligned = self.tube_phase == "xy"
        self.tube_phase = "releasing"
        before = self._settled()
        self._record("before_release", before)
        self.devices.arm.move_gripper(self.open_width, self.settings["gripper_force_n"],
                                      tolerance_m=self.settings["gripper_tolerance_m"])
        self.settings["gripper_width_m"] = self.open_width
        after = self._settled()
        self._record("after_release", after)
        _require_same_pose(before.tcp_pose, after.tcp_pose)
        self.tube_phase = "released" if aligned else "aborted"
        return self.tube_phase

    def _check_released(self):
        if self.tube_phase != "released":
            raise ValueError("请先完成持管对准并原位张爪")
        _require_same_pose(self.tube_events["before_release"]["flange_pose_m_rad"],
                           self.checked_snapshot().tcp_pose)

    def freeze_pair(self):
        self._check_released()
        pair = super().freeze_pair()
        _require_same_pose(self.tube_events["before_release"]["flange_pose_m_rad"], self.observation["pose"])
        return pair

    def save_reference(self, frame_path: Path) -> Path:
        self._check_released()
        return super().save_reference(frame_path)


def load_central_reference(config, settings: dict) -> dict:
    """Validate the confirmed reference against the original close frame before enabling IO."""
    path = config.path(settings["servo"]["reference_path"])
    record = json.loads(path.read_text())
    if (record.get("kind") != "central_empty_jaw_placement" or record.get("schema_version") != 1
            or record.get("box_id") != 2 or not pixel_context_matches(
                record.get("context"), context(settings), "target_flange_z_m", 270)
            or record.get("operator_confirmed_physically_aligned") is not True
            or record.get("target_feature") != "lower_boundary_midpoint"):
        raise ValueError("需要同高度、姿态和开度的中央码空爪下边界示教记录")
    frame_path = checked_reference(record["frame"], path.parent)
    frame = load_observation(frame_path, allow_projection_frame=True)
    boundary_path = checked_reference(record["boundary"], path.parent)
    boundary = json.loads(boundary_path.read_text())
    sources = boundary["sources"]
    if (boundary["status"] != "candidate" or boundary["slot"] != record["slot"]
            or boundary["box_id"] != 2 or sources["frame"] != record["frame"]
            or sources["image"] != frame["image"] or sources["camera"] != frame["camera"]
            or frame["camera_signature"] != record["camera_signature"]
            or sources["geometry"]["sha256"] != file_reference(
                config.path(config["observation"]["rack_geometry_path"]))["sha256"]
            or record["handeye"]["sha256"] != file_reference(config.path(settings["handeye_path"]))["sha256"]):
        raise ValueError("示教图像、目标槽或标定与当前放置条件不一致")
    from tube_sorting.common.calibration.camera.pixel_reference import pixel
    desired = pixel(record["desired_uv"], frame["camera_data"])
    if not np.allclose(desired, boundary["midpoint_uv"], rtol=0., atol=1e-7):
        raise ValueError("示教参考点与保存的下边界中点不一致")
    pose = np.asarray(record["flange_pose_m_rad"], float)
    if "tube_alignment" in record:
        evidence = json.loads(checked_reference(record["tube_alignment"], path.parent).read_text())
        if evidence["slot"] != record["slot"] or "confirmed_clear" not in evidence:
            raise ValueError("持管示教记录与目标槽或确认阶段不一致")
        before = evidence["before_release"]["flange_pose_m_rad"]
        _require_same_pose(before, evidence["after_release"]["flange_pose_m_rad"])
        _require_same_pose(before, pose)
    distance, angle = pose_distance(from_pose(pose), frame["T_base_flange"])
    nominal = from_pose([*pose[:2], record["context"]["target_flange_z_m"], *settings["target_flange_rpy_rad"]])
    dz, rotation = pose_distance(from_pose(pose), nominal)
    if (distance > .0005 or angle > .01 or dz > config["arm"]["motion_position_tolerance_m"]
            or rotation > config["arm"]["motion_orientation_tolerance_rad"]
            or not abs(record["actual_gripper_width_m"] - settings["gripper_width_m"]) <= settings["gripper_tolerance_m"]):
        raise ValueError("示教位姿或开度异常")
    return {"profile": file_reference(path), "taught_context": record["context"], "desired_uv": desired.tolist(),
            "camera_signature": record["camera_signature"], "teaching_slot": record["slot"],
            "width_transfer_unverified": False}


def teach_placement(config, settings, devices, target, output) -> Path | None:
    from ..interface.placement_teaching import PlacementTeachingWindow

    controller = TubeTeaching if settings.get("teaching_grip") else CentralTeaching
    teaching = controller(config, settings, devices, target, output)
    teaching.checked_snapshot()
    window = PlacementTeachingWindow(config, devices, teaching, None, None, target["slot"])
    try:
        window.run()
        return window.saved_profiles[-1] if window.saved_profiles else None
    finally:
        window.shutdown()
