"""Save visual alignment, load at observation and return to saved XY at the configured height."""

from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

from ..calibration.records import file_reference
from ..calibration.transforms import from_pose, pose_distance, transform_points
from ..recording.storage import atomic_json, json_value
from ..transport.service import Transport
from .placement_teaching import XYTeaching
from .slot_approach_common import plan_approach
from .types import finite_vector

from wrist_tube_sorter.terminal_logging import get_logger

logger = get_logger(__name__)


def validate_demo(settings):
    demo = settings.get("placement_demo", {})
    if not demo.get("enabled", False):
        return
    if not settings.get("servo", {}).get("enabled", False):
        raise ValueError("Placement demo requires enabled alignment servo")
    widths = [demo["gripper_width_m"], demo["loading_gripper_width_m"]]
    if (not np.isfinite(widths).all() or not 0 <= widths[0] < widths[1] <= .07
            or not np.isfinite(demo["return_flange_z_m"])
            or not 0 < settings["target_flange_z_m"]
            <= demo["return_flange_z_m"] <= settings["transit_flange_z_m"]):
        raise ValueError("Invalid load-return demonstration settings")


def checked_feedback(devices):
    """Keep cancellation, watchdog and feedback freshness gates active in every phase."""
    devices.guard.raise_if_failed()
    devices.arm.driver._check_cancelled()
    actual = devices.snapshot()
    now = time.time()
    if any(not -.02 <= now - actual.source_stamps.get(key, float("-inf")) <= .25
           for key in ("joint", "tcp", "gripper")):
        raise ValueError("Placement requires fresh joint/TCP/gripper feedback")
    return actual


def verify_pose(config, settings, devices, goal, width, *, joints=None):
    actual = checked_feedback(devices)
    shift, angle = pose_distance(from_pose(actual.tcp_pose), from_pose(goal))
    if (shift > config["arm"]["motion_position_tolerance_m"]
            or angle > config["arm"]["motion_orientation_tolerance_rad"]
            or abs(actual.gripper_m - width) > settings["gripper_tolerance_m"]):
        raise ValueError("Placement pose or gripper feedback mismatch; do not continue")
    if joints is not None and np.max(abs(actual.joint_rad - joints)) > config["arm"]["joint_tolerance_rad"]:
        raise ValueError("Joint angles differ from the expected pose; do not continue")
    return actual


def save_aligned_pose(config, settings, devices, target, servo_result, output):
    """Persist actual flange XYZ/RPY and six joints before any loading or descent."""
    if servo_result.get("status") != "aligned":
        raise ValueError("Cannot save pose without successful visual alignment")
    from .placement_servo import alignment_confirmation
    confirmation = alignment_confirmation(servo_result.get("steps", []), settings["servo"],
                                           servo_result["reference"]["desired_uv"])
    if not confirmation["passed"]:
        raise ValueError("Cannot save placement pose: final precision/stability confirmation failed")
    lock = XYTeaching(config, settings, devices, target, output,
                      max_offset_m=settings["servo"]["maximum_travel_m"])
    actual = lock.checked_snapshot()
    # Bind the saved feedback to the final stationary image that passed alignment.
    steps = servo_result.get("steps", [])
    if steps:
        image_pose = steps[-1]["observation"]["pose"]
        distance, angle = pose_distance(from_pose(actual.tcp_pose), from_pose(image_pose))
        if distance > .0005 or angle > .01:
            raise ValueError("Arm moved after aligned image; do not save or leave alignment")
    record = json_value({
        "kind": "visually_aligned_pose", "schema_version": 1,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "after_visual_alignment_before_loading_and_return",
        "box_id": target.get("box_id", 2), "slot": target.get("slot"),
        "command_reference": "piper_flange", "position_frame": "base",
        "position_unit": "metres", "angle_unit": "radians",
        "nominal_alignment_flange_z_m": settings["target_flange_z_m"],
        "flange_xyz_m": actual.tcp_pose[:3],
        "flange_pose_m_rad": actual.tcp_pose,
        "physical_tcp_xyz_m": transform_points(from_pose(actual.tcp_pose), settings["tcp_offset_flange_m"]),
        "sdk_tcp_offset_m_rad": [0.] * 6,
        "joint_order": [f"joint{i}" for i in range(1, 7)],
        "joint_rad": actual.joint_rad, "joint_deg": np.rad2deg(actual.joint_rad),
        "gripper_width_m": actual.gripper_m, "source_stamps": actual.source_stamps,
        "captured_at_monotonic_s": actual.captured_at,
        "servo_status": servo_result["status"], "aligned_step_index": steps[-1]["index"] if steps else None,
        "alignment_confirmation": confirmation,
        "final_error_uv": servo_result.get("final_error_uv"),
        "config_fingerprint": config.fingerprint, "physical_outcome": "unverified",
    })
    atomic_json(Path(output) / "aligned_pose.json", record)
    logger.debug(f"[aligned pose saved] 法兰XYZ(m)={record['flange_xyz_m']}，"
          f"关节(rad)={record['joint_rad']}；尚未下降")
    return record


def execute_demo(config, settings, devices, target, servo_result, output, *, aligned_pose=None):
    """Wait for Enter at observation, grip, then hold saved XY/RPY at return Z."""
    validate_demo(settings)
    if servo_result.get("status") != "aligned":
        raise ValueError("Cannot load/return without successful visual alignment")
    demo = settings["placement_demo"]
    output = Path(output)
    report = {"kind": "placement_load_return_demo", "status": "running",
              "phase": "save_alignment", "settings": demo, "physical_outcome": "unverified"}
    path = output / "placement_demo.json"
    notify = getattr(devices, "on_status", None) or (lambda **values: None)

    def phase(name, message):
        report["phase"] = name
        atomic_json(path, report)
        notify(phase=message, midpoint_uv=None, endpoints_uv=None, detection="alignment saved")
        logger.debug(f"[placement] {message}")

    def route(name, goal, width, speed, *, check_joints=False):
        current = checked_feedback(devices)
        if abs(current.gripper_m - width) > settings["gripper_tolerance_m"]:
            raise ValueError("Unexpected opening before transfer")
        plan = plan_approach(config, settings, current, {"target_flange_pose_m_rad": goal})
        plan_path = output / f"{name}_plan.json"
        atomic_json(plan_path, plan)
        report[f"{name}_plan"] = file_reference(plan_path)
        atomic_json(path, report)
        notify(speed_percent=speed)
        for segment in plan["segments"]:
            verify_pose(config, settings, devices, segment["start_tcp"], width)
            transport.execute_prepared(segment, speed, timeout_s=config["arm"]["joint_timeout_s"])
            verify_pose(config, settings, devices, segment["tcp_path"][-1], width)
        expected_joints = (np.asarray(plan["segments"][-1]["joint_path"][-1])
                           if check_joints else None)
        if check_joints:
            report["return_expected_joint_rad"] = expected_joints.tolist()
        return verify_pose(config, settings, devices, goal, width, joints=expected_joints)

    try:
        aligned_pose = aligned_pose or save_aligned_pose(config, settings, devices, target, servo_result, output)
        aligned = np.array(aligned_pose["flange_pose_m_rad"], float)
        joints = np.array(aligned_pose["joint_rad"], float)
        width = aligned_pose["gripper_width_m"]
        before = verify_pose(config, settings, devices, aligned, width, joints=joints)
        return_pose = aligned.copy()
        return_pose[2] = demo["return_flange_z_m"]
        transport = Transport(devices.arm, config)
        # Check reachability of the raised target before leaving alignment.
        transport.ik.path(before.tcp_pose, return_pose, before.joint_rad, step_m=.0005)
        report.update(aligned_pose=file_reference(output / "aligned_pose.json"),
                      start_flange_pose_m_rad=aligned.tolist(),
                      return_target_flange_pose_m_rad=return_pose.tolist())
        observation = np.array(config["survey_seed"]["tcp_pose"], float)
        observation_joints = finite_vector(
            config["survey_seed"]["joint_rad"], 6, "observation joints")
        limits = np.asarray(config["arm"]["joint_limits_rad"])
        if np.any(observation_joints < limits[:, 0]) or np.any(observation_joints > limits[:, 1]):
            raise ValueError("Observation joint target exceeds configured limits")
        # Only the first leg is Cartesian: preserve actual XY/RPY while lifting.
        lift = before.tcp_pose.copy()
        lift[2] = settings["transit_flange_z_m"]
        if lift[2] < before.tcp_pose[2]:
            raise ValueError("Observation return requires an upward clearance lift")
        poses, lift_joints = transport.ik.path(
            before.tcp_pose, lift, before.joint_rad, step_m=.0005)
        lift_segment = json_value({"start_tcp": before.tcp_pose,
                                   "tcp_path": poses, "joint_path": lift_joints})
        observation_plan = {
            "kind": "lift_then_joint_observation_return",
            "command_reference": "piper_flange", "collision_certified": False,
            "speed_percent": settings["speed_percent"],
            "steps": [{"motion": "move_j", "segment": lift_segment},
                      {"motion": "move_j", "joint_rad": observation_joints.tolist(),
                       "expected_flange_pose_m_rad": observation.tolist()}],
        }
        observation_plan_path = output / "return_to_observation_plan.json"
        atomic_json(observation_plan_path, observation_plan)
        report["return_to_observation_plan"] = file_reference(observation_plan_path)
        phase("lift_to_clearance", f"lift vertically to flange Z={lift[2] * 1000:g} mm")
        verify_pose(config, settings, devices, before.tcp_pose, width)
        notify(speed_percent=settings["speed_percent"])
        transport.execute_prepared(
            lift_segment, settings["speed_percent"], timeout_s=config["arm"]["joint_timeout_s"])
        actual = verify_pose(config, settings, devices, lift, width)
        report["clearance_flange_pose_m_rad"] = actual.tcp_pose.tolist()
        phase("move_joint_to_observation", "move joints directly to saved observation")
        # Recheck the lift before issuing the direct joint-space move.
        verify_pose(config, settings, devices, lift, width)
        devices.arm.move_joint(observation_joints, settings["speed_percent"])
        actual = verify_pose(config, settings, devices, observation, width,
                             joints=observation_joints)
        report["observation_flange_pose_m_rad"] = actual.tcp_pose.tolist()
        report["observation_joint_rad"] = actual.joint_rad.tolist()
        phase("open_for_loading", f"open to {demo['loading_gripper_width_m'] * 1000:g} mm for manual loading")
        devices.arm.move_gripper(demo["loading_gripper_width_m"], settings["gripper_force_n"],
                                 tolerance_m=settings["gripper_tolerance_m"])
        verify_pose(config, settings, devices, observation, demo["loading_gripper_width_m"])
        phase("wait_for_enter", "manual loading: press Enter when ready")
        devices.wait_for_enter(check=lambda: verify_pose(
            config, settings, devices, observation, demo["loading_gripper_width_m"]))
        report["operator_confirmed_at_utc"] = datetime.now(timezone.utc).isoformat()
        # A key never substitutes for checking actual observation pose/opening.
        verify_pose(config, settings, devices, observation, demo["loading_gripper_width_m"])
        phase("close_gripper", f"close to {demo['gripper_width_m'] * 1000:g} mm")
        devices.arm.move_gripper(demo["gripper_width_m"], settings["gripper_force_n"],
                                 tolerance_m=settings["gripper_tolerance_m"])
        actual = verify_pose(config, settings, devices, observation, demo["gripper_width_m"])
        report["gripper_width_after_closing_m"] = actual.gripper_m
        phase("return_to_alignment", f"return to saved XY/RPY at flange Z={return_pose[2] * 1000:g} mm")
        # The saved 193 mm joints remain archival evidence. At the return height the arm
        # must instead match the continuously planned IK joints for that height.
        actual = route("return_to_alignment", return_pose, demo["gripper_width_m"],
                       settings.get("coarse_speed_percent", settings["speed_percent"]),
                       check_joints=True)
        report["returned_flange_pose_m_rad"] = actual.tcp_pose.tolist()
        report["returned_joint_rad"] = actual.joint_rad.tolist()
        report.update(status="completed", phase="finished",
                      descent_executed=False,
                      final_flange_pose_m_rad=actual.tcp_pose.tolist(),
                      final_joint_rad=actual.joint_rad.tolist(), final_gripper_width_m=actual.gripper_m)
        notify(phase="placement completed", detection="holding final pose; no release",
               flange_xyz_mm=np.round(actual.tcp_pose[:3] * 1000, 2).tolist(),
               gripper_width_mm=actual.gripper_m * 1000)
        return report
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        atomic_json(path, json_value(report))
