"""Observe box 1 at observation 2, approach vertically, and teach fixed-pose XY."""

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import yaml

from tube_sorting.common.calibration.camera.handeye import validate_calibration
from tube_sorting.common.calibration.camera.records import camera_signature, file_reference
from tube_sorting.common.calibration.camera.transforms import from_pose, pose_distance
from tube_sorting.common.vision.grasp.approach import plan_approach
from tube_sorting.common.vision.grasp.observation2_reseed import projected_hint
from tube_sorting.common.vision.grasp.inner_rim import InnerRimCenter as RimCenter
from tube_sorting.common.vision.observation.capture import color_intrinsics
from tube_sorting.common.recording.paths import output_directory
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.workflow.errors import ExecutionCancelled
from .grasp_observation_test import localize_tube_top, validate_observation_pose
from tube_sorting.common.workflow.grasp_reference import VERTICAL_RPY, grasp_context, save_grasp_reference
from .placement_teaching import FeedbackXYTeaching
from tube_sorting.common.workflow.slot_approach_common import camera_contract
from tube_sorting.common.workflow.types import Frame, slot_indices

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)


def load_settings(config, path: Path | None = None) -> dict:
    """Keep grasp settings separate from unchanged placement teaching settings."""
    from .grasp_only import load_settings as load_grasp
    options = yaml.safe_load((path or config.path("config/grasp_teaching.yaml")).read_text())
    if options.get("schema_version") != 1:
        raise ValueError("Expected grasp teaching schema 1")
    settings = load_grasp(config, config.path(options["grasp_settings_path"]))
    from tube_sorting.common.vision.grasp.inner_rim import METHOD
    settings["mouth_detector_method"] = METHOD
    context = grasp_context(config)
    width = context["gripper_width_m"]
    settings.update(target_flange_z_m=context["flange_z_m"], target_flange_rpy_rad=VERTICAL_RPY.copy(),
                    gripper_width_m=width, tracking_preopen_width_m=width,
                    speed_percent=options["speed_percent"], coarse_speed_percent=options["speed_percent"],
                    run_timeout_s=options["run_timeout_s"], teaching=options,
                    max_reprojection_px=settings["slot_projection_pose"]["max_reprojection_px"])
    settings["grasp"].update(high_speed_percent=options["speed_percent"],
                              approach_speed_percent=options["speed_percent"])
    if (type(options["speed_percent"]) is not int or not 1 <= options["speed_percent"] <= 100
            or not np.isfinite(options["run_timeout_s"]) or options["run_timeout_s"] <= 0):
        raise ValueError("Invalid grasp teaching speed/timeout")
    return settings


class GraspTeaching(FeedbackXYTeaching):
    """Use the placement GUI/jog implementation with a mouth-feature save hook."""

    mode = "grasp"

    def __init__(self, *args, prior: dict, camera: dict, geometry: dict, **kwargs):
        super().__init__(*args, **kwargs)
        self.prior, self.camera, self.geometry = prior, camera, geometry
        self.jog_options = self.settings["grasp"]
        self.jog_limit_key = "final_maximum_step_m"

    def capture_context(self, center: dict) -> dict:
        return grasp_context(self.config)

    def freeze_pair(self):
        self._stalled_step = None
        from tube_sorting.common.hardware.handeye_capture import acquire_settled_pair
        from tube_sorting.common.vision.observation.target_projection import save_current_pair
        self.checked_snapshot()
        sample, feedback, measured, quality = acquire_settled_pair(
            self.devices.arm.driver.robot, self.devices.camera, timeout_s=10.,
            check=self.devices.arm.driver._check_cancelled)
        actual = self.checked_snapshot()
        shift, angle = pose_distance(measured, from_pose(actual.tcp_pose))
        if shift > .0005 or angle > .01:
            raise ValueError("Arm moved after the grasp teaching image")
        camera = color_intrinsics(self.devices.camera, sample, self.config["camera"])
        from time import time_ns
        path = self.output / "aligned_frames" / str(time_ns())
        frame = save_current_pair(self.config, path, sample, feedback, measured, quality, camera)
        return sample, camera, frame

    def save_profile(self, config, sample, camera, point, center, center_path, paired_frame, slot):
        """Use the click to select the mouth; save the same fitted feature as servo."""
        self.checked_snapshot()
        paired = json.loads(Path(paired_frame).read_text())
        matrix = np.asarray(paired["T_base_flange"])
        from scipy.spatial.transform import Rotation
        pose = np.r_[matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3]).as_euler("xyz")]
        _, pitch = projected_hint(self.prior, camera, self.geometry, pose)
        frame = Frame("wrist", str(self.config["camera"]["serial"]), sample.source_frame_number,
                      sample.timestamp, sample.color)
        detector = RimCenter(self.settings["detector"])
        mouth = detector.estimate(frame, np.asarray(point, float), pitch)
        if np.linalg.norm(mouth.center_px - point) > 5.:
            raise ValueError("请点击目标管口中心附近（距拟合中心不超过5px），避免选到相邻槽")
        from time import time_ns
        measurement_path = Path(paired_frame).parent / f"mouth_measurement_{time_ns()}.json"
        atomic_json(measurement_path, mouth.diagnostics)
        metadata = {"slot": slot, "box_id": 1, "aligned_frame": file_reference(paired_frame),
                    "mouth_measurement": file_reference(measurement_path),
                    "source_run_directory": str(self.output), "locked_flange_pose_m_rad": self.anchor.tolist(),
                    "xy_step_m": self.step_m, "max_xy_offset_m": self.max_offset_m,
                    "operator_selected_pixel": list(point),
                    "approach_target": file_reference(self.output / "source/coarse_target.json"),
                    "rack_pose": file_reference(self.output / "source/source_prior.json")}
        return save_grasp_reference(config, sample, camera, center, center_path, self.capture_context(center),
                                    mouth.center_px, mouth.diagnostics, metadata)


def run_teaching(config, settings: dict, slot: str, center: dict, center_path: Path, *, output=None,
                 devices_factory=None, window_factory=None, step_m=.0005, max_offset_m=.030) -> dict:
    """Move only to observation/coarse pose, then expose bounded manual XY teaching."""
    from .observation2_cycle import move_to_observation
    slot = slot.upper()
    slot_indices(slot)
    if not .0001 <= step_m <= .005 or not step_m <= max_offset_m <= .05:
        raise ValueError("Invalid XY teaching step or envelope")
    saved_path = config.path(settings["teaching"]["observation_2_path"])
    from tube_sorting.common.workflow.central_heights import grasp_observation_target
    saved = validate_observation_pose(config, json.loads(saved_path.read_text()), observation_index=2)
    saved = grasp_observation_target(config, saved, saved_path)
    calibration = json.loads(config.path(settings["handeye_path"]).read_text())
    if calibration.get("accepted") is not True:
        raise ValueError("Accepted hand-eye calibration required")
    output = Path(output or output_directory("runs", "calibration", root=config.root,
                                            label=f"box1_{slot}_grasp_teaching")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"kind": "grasp_parallax_teaching_run", "mode": "grasp", "box_id": 1, "slot": slot,
              "status": "running", "phase": "preflight", "settings": settings, "output": str(output),
              "center_profile": file_reference(center_path), "original_center_context": center["context"],
              "capture_context": grasp_context(config), "center_context_transfer_unverified": True,
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "cleanup": []}
    devices = window = None
    try:
        atomic_json(output / "run_report.json", report)
        if devices_factory is None:
            from tube_sorting.common.hardware.grasp_only import GraspDevices
            devices_factory = GraspDevices
        devices = devices_factory(config, settings)
        devices.open(calibration)
        frame = devices.camera.capture()
        camera = color_intrinsics(devices.camera, frame, config["camera"])
        if camera_signature(camera) != center["camera_signature"]:
            raise ValueError("Actual camera differs from reused gripper center")
        validate_calibration(calibration, camera_contract(config, camera), require_same_target=False)
        with devices.monitor():
            report["phase"] = "observation_2"
            logger.debug("[grasp-teaching] move to saved grasp observation 2; fresh ID4 PnP")
            observation = move_to_observation(config, settings, devices, saved, output)
            report["phase"] = "fresh_id4_pnp"
            target, prior, _ = localize_tube_top(config, settings, observation["frame"], slot, output / "source")
            width = settings["gripper_width_m"]
            z = settings["target_flange_z_m"]
            report["phase"] = f"precheck_and_open_{width * 1000:g}mm"
            plan = plan_approach(config, settings, devices.snapshot(), target)
            atomic_json(output / "approach_plan.json", plan)
            devices.arm.move_gripper(width, settings["gripper_force_n"],
                                     tolerance_m=settings["gripper_tolerance_m"])
            report["phase"] = f"vertical_coarse_{z * 1000:g}mm"
            logger.debug("[grasp-teaching] vertical RPY; flange Z=%gmm; jaws=%gmm", z * 1000, width * 1000)
            devices.approach(plan)
            report["arrival"] = devices.verify_arrival(target)
            geometry = json.loads(config.path(config["observation"]["rack_geometry_path"]).read_text())
            teaching = GraspTeaching(config, settings, devices, target, output, step_m=step_m,
                                     max_offset_m=max_offset_m, prior=prior, camera=camera, geometry=geometry)
            teaching.checked_snapshot()
            if window_factory is None:
                from ..interface.placement_teaching import PlacementTeachingWindow
                window_factory = PlacementTeachingWindow
            report["phase"] = "manual_xy_teaching"
            atomic_json(output / "run_report.json", report)
            window = window_factory(config, devices, teaching, center, center_path, slot)
            try:
                window.run()
            finally:
                window.shutdown()
            report["profiles"] = [str(path) for path in window.saved_profiles]
            report["status"] = "completed" if window.saved_profiles else "cancelled"
            report["phase"] = "finished"
    except (Exception, KeyboardInterrupt) as error:
        logger.error("%s: %s", type(error).__name__, error)
        report["status"] = ("interrupted" if isinstance(error, KeyboardInterrupt) else
                            "cancelled" if isinstance(error, ExecutionCancelled) else "failed")
        report["error"] = {"type": type(error).__name__, "message": str(error)}
    finally:
        if window is not None:
            try:
                window.shutdown()
            except (Exception, KeyboardInterrupt) as error:
                logger.error("%s: %s", type(error).__name__, error)
                report["window_cleanup_error"] = str(error)
        if devices is not None:
            try:
                report["final_hold"] = devices.hold()
            except (Exception, KeyboardInterrupt) as error:
                logger.error("%s: %s", type(error).__name__, error)
                report["final_hold"] = {"requested": False, "error": str(error)}
            try:
                report["cleanup"] = devices.close()
            except (Exception, KeyboardInterrupt) as error:
                logger.error("%s: %s", type(error).__name__, error)
                report["cleanup"] = [{"error": str(error)}]
            if report["cleanup"] and report["status"] == "completed":
                report["status"] = "cleanup_failed"
        report["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(output / "run_report.json", report)
    return report
