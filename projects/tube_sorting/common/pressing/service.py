"""One geometric press stroke after release, without a seating classifier."""

import json
from pathlib import Path
import time

import numpy as np

from tube_sorting.common.kinematics.kinematics import _rotation_matrix
from ..workflow.errors import TaskError
from ..workflow.types import finite_vector


def load_profile(config):
    path = config.path(config["pressing"]["tool_profile_path"])
    profile_id = config["pressing"]["tool_profile_id"]
    profiles = json.loads(Path(path).read_text())["profiles"]
    if profile_id not in profiles:
        raise TaskError("placement", "tool_geometry_missing", "Configure the measured tool/tube press geometry before preparing routes")
    profile = profiles[profile_id]
    validate_profile(profile, config)
    return profile


def validate_profile(profile, config):
    finite_vector(profile["contact_offset_tool_m"], 3, "contact offset")
    fields = ["tube_top_z_m", "obstacle_top_z_m", "close_clearance_m", "precontact_gap_m", "end_contact_z_m"]
    for key in fields:
        if not np.isfinite(profile[key]):
            raise ValueError(f"Press geometry {key} must be measured and finite")
    travel = profile["tube_top_z_m"] - profile["end_contact_z_m"]
    if not 0 < travel <= config["pressing"]["max_travel_m"] + 1e-9:
        raise ValueError("Configured press stroke must be positive and within max_travel_m")
    if profile["close_clearance_m"] <= 0 or profile["precontact_gap_m"] < 0:
        raise ValueError("Invalid tool clearance geometry")


def press_poses(record, profile):
    """Map desired contact points to TCP positions with fixed recorded RPY."""
    axis = finite_vector(record["tcp_pose"], 6, "slot TCP")
    offset = _rotation_matrix(axis[3:]) @ np.asarray(profile["contact_offset_tool_m"])
    def pose_at(contact_z):
        pose = axis.copy()
        pose[:2] -= offset[:2]
        pose[2] = contact_z - offset[2]
        return pose
    high_z = max(profile["tube_top_z_m"], profile["obstacle_top_z_m"]) + profile["close_clearance_m"]
    return {
        "clear": pose_at(high_z),
        "precontact": pose_at(profile["tube_top_z_m"] + profile["precontact_gap_m"]),
        "contact": pose_at(profile["tube_top_z_m"]),
        "end": pose_at(profile["end_contact_z_m"]),
    }


class Pressing:
    def __init__(self, config, hardware, transport, context):
        self.config, self.hardware = config, hardware
        self.transport, self.context = transport, context

    def execute(self, record, profile, prepared=None):
        settings = self.config["pressing"]
        poses = press_poses(record, profile)
        self.context.stage("PRESS")
        self.context.set_budget(settings["timeout_s"])
        # Lift before closing or changing XY for an offset contact face.
        current = self.hardware.snapshot().tcp_pose.copy()
        current[2] = max(current[2], poses["clear"][2])
        segments = {} if prepared is None else {s["name"]: s for s in prepared["segments"]}
        def move(name, target, speed):
            if prepared is not None:
                return self.transport.execute_prepared(segments[name], speed)
            return self.transport.move_linear(target, speed)
        move("release_clear", current, self.config["transport"]["approach_speed_percent"])
        high = poses["clear"].copy()
        high[2] = current[2]
        move("press_clear", high, self.config["transport"]["approach_speed_percent"])
        self.context.recorder.event("close_empty_gripper", critical=True)
        self.hardware.move_gripper(settings["closed_width_m"], settings["force_n"], tolerance_m=.001,
                                   timeout_s=self.context.command_timeout(10.))
        move("precontact", poses["precontact"], settings["speed_percent"])
        self.context.recorder.event("press_intent", critical=True, target=poses["end"])
        self.context.press_started = True
        move("contact", poses["contact"], settings["speed_percent"])
        move("press_end", poses["end"], settings["speed_percent"])
        if self.hardware.backend == "physical" and self.context.cancel.wait(settings["hold_s"]):
            self.context.check_cancelled()
        move("retreat", high, settings["speed_percent"])
        self.context.check_cancelled()
        self.context.recorder.event("press_sequence_completed", physical_outcome="unverified")
        self.context.set_budget()
