"""Model-only reachability diagnostics, with no SDK or command interface."""

import time

import numpy as np

from tube_sorting.common.kinematics.model import PiperModel
from .service import Transport
from tube_sorting.common.kinematics.kinematics import rotation_error_rad
from ..recording.storage import atomic_json, json_value
from ..workflow.errors import failure_dict
from ..workflow.types import RobotSnapshot, slot_indices


def diagnose_source(config, slot, output=None):
    slot_indices(slot)
    slot = slot.upper()
    model = PiperModel(config)
    transport = Transport(model, config)
    seed = config["survey_seed"]["joint_rad"]
    survey = np.asarray(config["survey_seed"]["tcp_pose"], dtype=float)
    seed_pose = model.fk(seed)
    target = transport.slot_pose(1, slot)
    target[2] = config["grasp"]["servo_z_m"]
    report = {"backend": "offline_mdh", "source_slot": slot,
              "config_hash": config.fingerprint, "model_hash": model.model_hash,
              "hardware_operated": False, "collision_certified": False,
              "survey_tcp": survey,
              "survey_seed_fk": seed_pose,
              "survey_seed_position_error_m": float(np.linalg.norm(seed_pose[:3] - survey[:3])),
              "survey_seed_orientation_error_rad": rotation_error_rad(seed_pose[3:], survey[3:]),
              "scope": "nominal source approach, vertical grasp/lift and survey return; no visual XY corrections",
              "segments": [], "result": "solver_failed"}
    phase = "survey_pose"
    try:
        # The monitor rounds joints and TCP independently. Diagnose the actual
        # configured Cartesian observation target, not just FK(rounded joints).
        survey_joints = transport.ik.solve(survey, [seed], continuity_seed=np.asarray(seed))
        start = RobotSnapshot(survey_joints, survey, .03, time.monotonic())
        phase = "approach"
        segments = transport.plan_approach(start, target)
        report["segments"].extend(segments)
        last, q = target, segments[-1]["joint_path"][-1]
        for phase, z in [("grasp_descent", config["grasp"]["servo_z_m"]-config["grasp"]["descent_m"]),
                         ("lift", config["grasp"]["servo_z_m"]-config["grasp"]["descent_m"]+config["grasp"]["lift_m"])]:
            end = last.copy(); end[2] = z
            poses, joints = transport.ik.path(last, end, q)
            report["segments"].append({"name": phase, "start_tcp": last, "tcp_path": poses, "joint_path": joints})
            last, q = end, joints[-1]
        phase = "return"
        current = RobotSnapshot(q, last, .007, time.monotonic())
        report["segments"].extend(transport.plan_approach(current, start.tcp_pose, extra_seeds=[seed]))
        all_q = np.asarray([q for s in report["segments"] for q in s["joint_path"]])
        limits = np.asarray(config["arm"]["joint_limits_rad"])
        report.update(result="model_path_found", samples=len(all_q),
                      minimum_joint_limit_margin_rad=float(np.minimum(all_q-limits[:, 0], limits[:, 1]-all_q).min()))
    except Exception as error:
        report["failure"] = failure_dict(error, phase)
    if output:
        atomic_json(output, report)
    return json_value(report)
