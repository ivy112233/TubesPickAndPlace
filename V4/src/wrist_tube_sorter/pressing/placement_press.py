"""One closed-jaw press at the recorded placement XY/RPY, without side vision."""

from pathlib import Path
import time

import numpy as np

from ..recording.storage import atomic_json
from ..recording.placement import placement_phase
from ..transport.service import Transport
from ..workflow.types import finite_vector

from wrist_tube_sorter.terminal_logging import get_logger, log_phase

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


def run_post_place(config, settings: dict, devices, placement_pose, slot: str, output: Path) -> dict:
    """Precheck all three paths, then lift, close, press once and retreat."""
    options = load_settings(config, settings)
    output = Path(output) / "placement_press"
    output.mkdir(parents=True, exist_ok=False)
    result = {"status": "planned", "method": "fixed_placement_pose", "target_slot": slot,
              "settings": options, "press_started": False, "press_executed": False,
              "side_camera_used": False, "physical_outcome": "unverified"}
    atomic_json(output / "result.json", result)
    if not options["enabled"]:
        result["status"] = "disabled"
        atomic_json(output / "result.json", result)
        return result
    log_phase(logger, 10)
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
            placement_phase(devices, "post_place_press:" + name, float(devices.snapshot().tcp_pose[2]))
            callback = getattr(devices, "on_status", None)
            if callback:
                callback(phase="post_place_press:" + name)
            logger.debug(f"[placement-press] {name}; MoveL={options['speed_percent']}%; "
                  f"flange_z={segment['tcp_path'][-1][2]:.3f}m")
            if name == "press_down":
                placement_phase(devices, "post_place_press:close_jaws")
                devices.arm.move_gripper(0., settings["gripper_force_n"], tolerance_m=.001)
                devices.check()
                placement_phase(devices, "post_place_press:press_down", float(devices.snapshot().tcp_pose[2]))
                result.update(status="press_started", press_started=True)
                atomic_json(output / "result.json", result)
                transport.execute_prepared(segment, options["speed_percent"])
                result["press_executed"] = True
                atomic_json(output / "result.json", result)
                placement_phase(devices, "post_place_press:dwell", float(devices.snapshot().tcp_pose[2]))
                until = time.monotonic() + options["hold_s"]
                while time.monotonic() < until:
                    devices.check()
                    time.sleep(min(.05, max(0., until - time.monotonic())))
            else:
                transport.execute_prepared(segment, options["speed_percent"])
            actual = devices.verify_pose(segment["tcp_path"][-1])
            result["steps"].append({"name": name, "actual": actual})
            atomic_json(output / "result.json", result)
        result["status"] = "completed"
        atomic_json(output / "result.json", result)
        return result
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        atomic_json(output / "result.json", result)
        raise
