"""Grid02 device ownership and guarded return path."""
from __future__ import annotations
import time

import numpy as np

from . import dry
from . import grid_adapter as ga
from .grid_adapter import require, encode, distance
from .control import LOCAL_SPEED
from tube_sorting.common.hardware.grasp_only import GraspDevices
from tube_sorting.common.hardware.piper_driver import _feedback_stamp, _message_values


class PickDevices(dry.DryDevices, GraspDevices):
    """Keep V4's grasp monitor, force feedback and the passive startup split."""


def return_path(cfg, snap, final):
    """Only accept the measured empty endpoint of a completed high dry run."""
    p, q, width = snap
    ga.guard_pose(p, True)
    d, r = distance(p, np.asarray(final["final_pose"]))
    require(d <= .002 and r <= .012 and -.001 <= width <= .012
            and np.max(np.abs(q - final["final_joint_rad"])) <= cfg["arm"]["joint_tolerance_rad"],
            "不是该空跑记录的 BE4 高位空爪终点，禁止回位")
    model = ga.PiperModel(cfg)
    goal = np.array(cfg["survey_seed"]["joint_rad"])
    ga.verify_start(cfg, model.fk(goal), goal, width)
    delta = goal-q
    travel = np.max(abs(delta))
    require(travel > 0, "No travel")
    s = np.unique(np.r_[np.linspace(0., 1., 1+int(np.ceil(travel/.005))), abs(delta)/travel])[:,None]
    for point in np.vstack([q+s*delta, q+np.sign(delta)*np.minimum(s*travel, abs(delta))]):
        dry.joint_guard(cfg, point)
        pose = model.fk(point)
        ga.guard_pose(pose)
        require(pose[2] >= .285, "Low return path")
    return goal


def return_from_dry(cfg, rig, device, start, final, out):
    current = dry.read_state(rig, device)
    dry.unchanged(start, current)
    goal = return_path(cfg, current, final)
    model = ga.PiperModel(cfg)
    before = current[1]
    with (out / "return.jsonl").open("x", buffering=1) as log:
        def progress():
            rig.check()
            device.guard.raise_if_failed()
            robot = device.arm.driver.robot
            tcp, joints = robot.get_tcp_pose(), robot.get_joint_angles()
            for msg in (tcp, joints):
                stamp = _feedback_stamp(msg)
                require(stamp is not None and -.02 <= time.time()-stamp <= .25, "Stale return feedback")
            p, q = _message_values(tcp, "tcp"), _message_values(joints, "joint")
            dry.joint_guard(cfg, q)
            ga.guard_pose(p, True)
            ga.guard_pose(model.fk(q), True)
            diff = goal - before
            advance = min(max(abs(diff)), max(abs(q-before)))
            require(p[2] >= .285 and np.all(q >= np.minimum(before, goal)-.005)
                    and np.all(q <= np.maximum(before, goal)+.005)
                    and min(max(abs(q-before-diff*advance/max(abs(diff)))),
                            max(abs(q-before-np.sign(diff)*np.minimum(advance,abs(diff))))) < .08,
                    "Return left preflight path")
            log.write(encode(dict(t=time.monotonic(), p=p, q=q))+"\n")
        progress()
        device.moving = True
        device.arm.move_joint(goal, LOCAL_SPEED, progress_callback=progress)
        device.arm.driver.wait_for_joints_still()
        result = dry.start_sample(rig, device, cfg)
        require(abs(result[2]-start[2]) <= .0015, "Jaw changed during empty return")
        device.moving = False
        return result
