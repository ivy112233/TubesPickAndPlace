"""Timing for the precomputed base_link placement and pickup paths."""
import math

import numpy as np

from .fixture_kinematics import LINE_SPEED_M_S

PLACEMENT_RATE_HZ = 50.
PLACEMENT_SDK_SPEED_PERCENT = 30
CARRY_CRUISE_M_S = .040
CARRY_BRAKE_DISTANCE_M = .080
CARRY_FINAL_DISTANCE_M = .020
CARRY_RAMP_S = 1.5
APPROACH_SPEED_M_S = .015
TOUCH_DISTANCE_M = .016
BACK_BRAKE_M = .090
BACK_FINAL_M = .030
BACK_FINAL_M_S = .012
BACK_ANGULAR_RAD_S = math.radians(10)
BACK_JOINT_RAD_S = math.radians(14)
STAGE_SPEED_M_S = {"retreat_open": .022, "approach_face": APPROACH_SPEED_M_S, "push": .030,
                   "clear": .028, "home_retreat": .050, "front_above": CARRY_CRUISE_M_S,
                   "pickup_start": CARRY_CRUISE_M_S, "back_above": .024, "back_contact": APPROACH_SPEED_M_S,
                   "grasp_above": CARRY_CRUISE_M_S, "grasp_pre": CARRY_CRUISE_M_S,
                   "grasp": APPROACH_SPEED_M_S, "lift": CARRY_CRUISE_M_S,
                   "handover_approach": CARRY_CRUISE_M_S, "handover": CARRY_CRUISE_M_S}
ANGULAR_SPEED_RAD_S = math.radians(15)
SQUARE_ANGULAR_SPEED_RAD_S = math.radians(32)
POST_RELEASE_RAMPS_S = {"retreat_open": 1.4, "square": 1.25, "push": 1.5, "clear": 1.25}
STAGE_RAMPS_S = {**POST_RELEASE_RAMPS_S, "home_retreat": 1.4,
                 "front_above": CARRY_RAMP_S, "pickup_start": CARRY_RAMP_S, "back_above": 2.,
                 "grasp_above": CARRY_RAMP_S, "lift": CARRY_RAMP_S}
# Match the forward push and withdrawal without changing either path's geometry.
for reverse, forward in (("push_out", "push"), ("push_clear", "clear")):
    STAGE_SPEED_M_S[reverse] = STAGE_SPEED_M_S[forward]
    STAGE_RAMPS_S[reverse] = STAGE_RAMPS_S[forward]
HOME_JOINT_SPEED_RAD_S = .48
HOME_SDK_SPEED_PERCENT = 10


def waypoint_clock(stage, phase, xyz, rotations, *, joints=None):
    """Return waypoint clock readings (seconds) and the start/stop ramp duration."""
    distance = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    angle = (rotations[:-1].inv() * rotations[1:]).magnitude()
    if not distance.any() and not angle.any():
        return phase / PLACEMENT_RATE_HZ, 0.
    if stage == "back_above":
        # Slow the simultaneous wrist turn and crossing without changing the IK path.
        # Use the end of each interval so a step into the final zone is already slow.
        if joints is None or np.shape(joints) != (len(phase), 6):
            raise ValueError("前往推盒高位需要完整的六轴规划角度")
        remaining = np.cumsum(distance[::-1])[::-1] - distance
        blend = np.clip((remaining - BACK_FINAL_M) / (BACK_BRAKE_M - BACK_FINAL_M), 0., 1.)
        blend = blend**3 * (10 - 15 * blend + 6 * blend**2)
        speed = BACK_FINAL_M_S + (STAGE_SPEED_M_S[stage] - BACK_FINAL_M_S) * blend
        joint_step = np.max(np.abs(np.diff(joints, axis=0)), axis=1)
        dt = np.maximum.reduce((distance / speed, angle / BACK_ANGULAR_RAD_S, joint_step / BACK_JOINT_RAD_S))
        clock = np.r_[0., np.cumsum(dt)]
        return clock, min(STAGE_RAMPS_S[stage], clock[-1])
    if stage in STAGE_RAMPS_S:
        # Use actual travel or turn angle as the clock so the middle can cruise.
        angular_limit = SQUARE_ANGULAR_SPEED_RAD_S if stage == "square" else ANGULAR_SPEED_RAD_S
        dt = np.maximum(distance / STAGE_SPEED_M_S.get(stage, LINE_SPEED_M_S), angle / angular_limit)
        clock = np.r_[0., np.cumsum(dt)]
        return clock, min(STAGE_RAMPS_S[stage], clock[-1])
    if stage not in ("carry", "back_contact", "grasp", "grasp_pre", "handover_approach", "handover"):
        # These paths already use a rest-to-rest quintic phase parameter.
        dt = np.maximum(distance / STAGE_SPEED_M_S.get(stage, LINE_SPEED_M_S), angle / ANGULAR_SPEED_RAD_S)
        duration = max(np.max(dt / np.diff(phase)), 1 / PLACEMENT_RATE_HZ)
        return phase * duration, 0.

    remaining = np.cumsum(distance[::-1])[::-1]
    if stage in ("back_contact", "grasp"):
        # Slow down over the preceding 16 mm. Even the interval crossing into
        # the final touch zone must use the same slow speed as the front touch.
        remaining -= distance
        final, brake, cruise = TOUCH_DISTANCE_M, 2 * TOUCH_DISTANCE_M, APPROACH_SPEED_M_S
    else:
        remaining -= distance / 2
        final, brake, cruise = CARRY_FINAL_DISTANCE_M, CARRY_BRAKE_DISTANCE_M, CARRY_CRUISE_M_S
    blend = np.clip((remaining - final) / (brake - final), 0., 1.)
    blend = blend**3 * (10 - 15 * blend + 6 * blend**2)
    speed = LINE_SPEED_M_S + (cruise - LINE_SPEED_M_S) * blend
    dt = np.maximum(distance / speed, angle / ANGULAR_SPEED_RAD_S)
    clock = np.r_[0., np.cumsum(dt)]
    return clock, min(CARRY_RAMP_S, clock[-1])
