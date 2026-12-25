"""Continue a completed two-stage alignment with descent, grip, and lift only."""

import json
from pathlib import Path

import numpy as np

from tube_sorting.common.calibration.camera.records import file_reference
from tube_sorting.common.recording.storage import atomic_json
from tube_sorting.common.kinematics.kinematics import rotation_error_rad
from tube_sorting.common.motion.service import Transport
from tube_sorting.common.workflow.errors import ExecutionCancelled, failure_dict
from .grasp_only import plan_pick
from tube_sorting.common.workflow.types import finite_vector, slot_indices

from tube_sorting.common.terminal_logging import get_logger

logger = get_logger(__name__)


def load_alignment(directory: Path, settings: dict) -> dict:
    """Require completed alignment evidence before allocating any devices."""
    directory = Path(directory).resolve()
    report_path = directory / "run_report.json"
    servo_path = directory / "servo_report.json"
    pose_path = directory / "aligned_grasp_pose.json"
    report = json.loads(report_path.read_text())
    servo = json.loads(servo_path.read_text())
    pose = json.loads(pose_path.read_text())
    if (report.get("kind") != "two_observation_cycle" or report.get("status") != "completed"
            or report.get("phase") != "aligned_only_no_grasp" or not report.get("align_only")
            or report.get("grasp_executed") or report.get("placement_executed")
            or servo.get("status") != "aligned"):
        raise ValueError("Source must be a completed, ungrasped alignment-only run")
    slot_indices(report["slot"])
    fine = [row for row in servo["history"] if row["stage"] == "fine"]
    if (len(fine) < settings["grasp"]["consecutive_aligned"]
            or not fine[-1].get("aligned")
            or any(row["norm_px"] > settings["grasp"]["tolerance_px"]
                   for row in fine[-settings["grasp"]["consecutive_aligned"]:])):
        raise ValueError("Source has no completed second alignment")
    previous = report["settings"]
    for key in ("target_flange_z_m",):
        if abs(previous[key] - settings[key]) > 1e-9:
            raise ValueError("Grasp height changed since alignment; align again")
    if (not np.allclose(servo["options"]["setpoint_px"], settings["grasp"]["setpoint_px"], atol=1e-6)
            or previous["mouth_detector_method"] != settings["mouth_detector_method"]
            or abs(previous["grasp"]["align_width_m"] - settings["grasp"]["align_width_m"]) > 1e-9):
        raise ValueError("Grasp reference/detector/jaw width changed; align again")
    anchor = finite_vector(pose["tcp_pose"], 6, "saved aligned flange")
    if (not np.allclose(anchor, report["aligned_feedback"]["tcp_pose"], atol=1e-9)
            or abs(pose["gripper_m"] - settings["grasp"]["align_width_m"])
            > settings["gripper_tolerance_m"]):
        raise ValueError("Saved aligned pose/jaw feedback does not match the completed run")
    return {"slot": report["slot"], "anchor_pose": anchor,
            "source": {"run_report": file_reference(report_path),
                       "servo_report": file_reference(servo_path),
                       "aligned_pose": file_reference(pose_path)}}


def run(config, settings: dict, alignment: dict, output: Path, *,
        devices_factory=None, transport_factory=None) -> dict:
    """Verify the current pose, then reuse the existing bounded pick plan."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"kind": "grasp_from_alignment", "status": "running", "phase": "preflight",
              "slot": alignment["slot"], "source": alignment["source"],
              "settings": settings, "output": str(output), "cleanup": [],
              "grasp_command_started": False, "grasp_executed": False,
              "placement_executed": False, "physical_outcome": "unverified",
              "return_to_observation": False, "repeat_alignment": False}
    devices = None

    def phase(name: str) -> None:
        report["phase"] = name
        atomic_json(output / "run_report.json", report)
        if devices is not None:
            devices.check()
        logger.debug(f"[grasp-from-alignment] {name}")

    try:
        calibration = json.loads(config.path(settings["handeye_path"]).read_text())
        if calibration.get("accepted") is not True:
            raise ValueError("Accepted hand-eye calibration required")
        report["handeye"] = file_reference(config.path(settings["handeye_path"]))
        phase("connect_and_hold_current_pose")
        if devices_factory is None:
            from tube_sorting.common.hardware.grasp_only import GraspDevices
            devices_factory = GraspDevices
        devices = devices_factory(config, settings)
        devices.open(calibration)
        with devices.monitor():
            phase("verify_current_aligned_pose_and_13mm_jaws")
            devices.arm.driver.wait_for_tcp_still(timeout_s=5., stable_duration_s=.3)
            current = devices.verify_pose(alignment["anchor_pose"], settings["grasp"]["align_width_m"])
            pose = finite_vector(current.tcp_pose, 6, "current flange")
            if (np.linalg.norm(pose[:3] - alignment["anchor_pose"][:3]) > .0005
                    or rotation_error_rad(pose[3:], alignment["anchor_pose"][3:]) > .005):
                raise ValueError("Arm moved away from the saved aligned pose; align again before grasping")
            report["starting_feedback"] = current
            phase("precheck_descent_and_lift")
            transport = (transport_factory or Transport)(devices.arm, config)
            pick = plan_pick(transport, current, settings["grasp"])
            atomic_json(output / "pick_plan.json", pick)
            devices.verify_pose(pose, settings["grasp"]["align_width_m"])
            phase("descend_16mm")
            transport.execute_prepared(pick["descent"], settings["grasp"]["descent_speed_percent"])
            devices.verify_pose(pick["descent_target"], settings["grasp"]["align_width_m"])
            phase("close_gripper_and_grasp")
            report["grasp_command_started"] = True
            atomic_json(output / "run_report.json", report)
            devices.arm.move_gripper(settings["grasp"]["grip_width_m"], settings["gripper_force_n"], grasp=True)
            report["grasp_executed"] = True
            phase(f"lift_{settings['grasp']['lift_m'] * 1000:g}mm")
            transport.execute_prepared(pick["lift"], settings["grasp"]["lift_speed_percent"])
            devices.verify_pose(pick["lift_target"])
            report["final_feedback"] = devices.snapshot()
            report["status"] = "completed"
            phase("grasp_and_lift_complete_hold")
    except (Exception, KeyboardInterrupt) as error:
        logger.error("%s: %s", type(error).__name__, error)
        report["status"] = "interrupted" if isinstance(error, (KeyboardInterrupt, ExecutionCancelled)) else "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        report["failure"] = failure_dict(error, report["phase"])
    finally:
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
        atomic_json(output / "run_report.json", report)
    return report
