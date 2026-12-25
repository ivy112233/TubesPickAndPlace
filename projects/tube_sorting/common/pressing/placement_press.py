"""One closed-jaw press at the recorded placement XY/RPY, without side vision."""

from pathlib import Path
import time

import numpy as np

from ..recording.storage import atomic_json
from ..recording.placement import placement_phase
from tube_sorting.common.motion.service import Transport
from ..workflow.types import finite_vector

from tube_sorting.common.terminal_logging import get_logger, log_phase

logger = get_logger(__name__)


def load_settings(config, settings: dict) -> dict:
    """Read cycle-local settings without changing the legacy pressing workflow."""
    options = {
        "enabled": True,
        "flange_z_m": .190,
        "lift_m": .030,
        "speed_percent": 10,
        "hold_s": .3,
    }
    options.update(settings["cycle"].get("post_place_press", {}))
    if type(options["enabled"]) is not bool:
        raise ValueError("post_place_press.enabled must be boolean")
    if (type(options["speed_percent"]) is not int
            or not 1 <= options["speed_percent"] <= 100):
        raise ValueError("Invalid post-placement press speed")
    for key in ("flange_z_m", "lift_m"):
        if not np.isfinite(options[key]) or options[key] <= 0:
            raise ValueError(f"Invalid post-placement press {key}")
    if not np.isfinite(options["hold_s"]) or options["hold_s"] < 0:
        raise ValueError("Invalid post-placement press hold time")
    return options


def press_plan(placement_pose, current, options: dict) -> list:
    """Keep the released placement XY/RPY; lift before closing the empty jaws."""
    placement = finite_vector(placement_pose, 6, "placement flange pose")
    actual = finite_vector(current, 6, "post-release flange pose")
    high = placement.copy()
    high[2] = max(actual[2], placement[2], options["flange_z_m"]) + options["lift_m"]
    end = placement.copy()
    end[2] = options["flange_z_m"]
    return [("lift_after_release", high), ("press_down", end), ("retreat", high.copy())]


def run_post_place(config, settings: dict, devices, placement_pose, slot: str, output: Path, *,
                   review=None) -> dict:
    """Precheck all three paths, then lift, close, press once and retreat."""
    options = load_settings(config, settings)
    output = Path(output) / "placement_press"
    output.mkdir(parents=True, exist_ok=False)
    result = {"status": "planned", "method": "fixed_placement_pose", "target_slot": slot,
              "settings": options, "press_started": False, "press_executed": False,
              "side_camera_used": False, "physical_outcome": "unverified",
              "correct_cell": "unknown", "press_execution": "skipped",
              "final_seating": "unknown"}
    atomic_json(output / "result.json", result)
    if not options["enabled"]:
        result["status"] = "disabled"
        atomic_json(output / "result.json", result)
        return result
    log_phase(logger, 10)
    recorder = getattr(devices, "placement_recorder", None)
    try:
        current = devices.snapshot()
        poses = press_plan(placement_pose, current.tcp_pose, options)
        transport = Transport(devices.arm, config)
        start, seed = current.tcp_pose, current.joint_rad
        segments = []
        for name, target in poses:
            devices.check()
            path, joints = transport.ik.path(start, target, seed)
            segments.append((name, {"start_tcp": start, "tcp_path": path, "joint_path": joints,
                                    "motion": "movel", "keep_vertical": True}))
            start, seed = target, joints[-1]
        atomic_json(output / "plan.json", {"placement_flange_pose_m_rad": placement_pose,
                                          "poses": poses, "segments": segments})
        result["steps"] = []
        for name, segment in segments:
            devices.check()
            phase = "post_place_press:" + name
            before = devices.snapshot()
            placement_phase(devices, phase, float(before.tcp_pose[2]))
            callback = getattr(devices, "on_status", None)
            if callback:
                callback(phase=phase)
            logger.debug(f"[placement-press] {name}, MoveL={options['speed_percent']}%, "
                         f"flange_z={segment['tcp_path'][-1][2]:.3f}m")
            if name == "press_down":
                placement_phase(devices, "post_place_press:close_jaws")
                if getattr(recorder, "group_metadata", None) is not None:
                    recorder.event("press_gripper_command", {"width_m": 0., "force_n": settings["gripper_force_n"]})
                devices.arm.move_gripper(0., settings["gripper_force_n"], tolerance_m=.001)
                devices.check()
                before = devices.snapshot()
                placement_phase(devices, phase, float(before.tcp_pose[2]))
                result.update(status="press_started", press_started=True, press_execution="aborted")
            step = {"name": name, "start_feedback": before, "commanded_flange_pose_m_rad": segment["tcp_path"][-1],
                    "commanded_z_travel_m": float(segment["tcp_path"][-1][2] - before.tcp_pose[2]),
                    "speed_percent": options["speed_percent"], "command_requested_monotonic_s": time.monotonic()}
            result["steps"].append(step)
            atomic_json(output / "result.json", result)
            step["command_started_monotonic_s"] = time.monotonic()
            transport.execute_prepared(segment, options["speed_percent"])
            step["command_returned_monotonic_s"] = time.monotonic()
            actual = devices.verify_pose(segment["tcp_path"][-1])
            step.update(actual=actual, arrived_monotonic_s=time.monotonic(),
                        measured_z_travel_m=float(actual.tcp_pose[2] - before.tcp_pose[2]))
            if name == "lift_after_release" and review is not None:
                observation = review("pre_press")
                result.update(pre_press_observation=observation, correct_cell=observation["verdict"])
                atomic_json(output / "result.json", result)
                if result["correct_cell"] != "correct":
                    result.update(status="skipped", skip_reason="correct_cell_not_confirmed")
                    atomic_json(output / "result.json", result)
                    result["final_inspection"] = review("final_inspection")
                    result["final_seating"] = result["final_inspection"]["verdict"]
                    atomic_json(output / "result.json", result)
                    return result
            if name == "press_down":
                result["press_executed"] = True
                step["dwell_started_monotonic_s"] = time.monotonic()
                atomic_json(output / "result.json", result)
                placement_phase(devices, "post_place_press:dwell", float(actual.tcp_pose[2]))
                until = step["dwell_started_monotonic_s"] + options["hold_s"]
                while time.monotonic() < until:
                    devices.check()
                    time.sleep(min(.05, max(0., until - time.monotonic())))
                step["dwell_ended_monotonic_s"] = time.monotonic()
            if name == "retreat":
                result["press_execution"] = "completed"
                atomic_json(output / "result.json", result)
                if review is not None:
                    result["final_inspection"] = review("final_inspection")
                    result["final_seating"] = result["final_inspection"]["verdict"]
            atomic_json(output / "result.json", result)
        result["status"] = "completed"
        atomic_json(output / "result.json", result)
        return result
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        if result["press_execution"] == "skipped":
            result["skip_reason"] = "workflow_stopped_before_press"
        atomic_json(output / "result.json", result)
        raise
