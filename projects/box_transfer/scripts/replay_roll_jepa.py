"""Replay recorded feedback through validation IPC, TCP ensemble, IK and guards. No hardware."""
import argparse
from collections import deque
from contextlib import ExitStack
import json
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np

from collect_episode import PROJECT, load_task
from common.diagnostics import configure_logging
from tube_box_transfer.motion.fixture_kinematics import fixture_ik
from tube_box_transfer.policy import live, roll_jepa
from tube_box_transfer.policy.pick import PickGuard
from tube_box_transfer.policy.placement_finish import RollJepaFinish
from tube_box_transfer.skills.fixture_pick import offline_joint_limits, plan_pick

sys.path.insert(0, str(PROJECT / "training"))
from export_placements import JOINTS, at, stream


def observations(folder, count):
    """Reconstruct the same causal 30 Hz timestamps used for the two ACT exports."""
    joints = stream(folder / "joint_angles.csv", JOINTS)
    grip = stream(folder / "gripper_feedback.csv", ("width_m", "force_n"))
    actions = stream(folder / "action.csv", JOINTS)
    sources = [stream(folder / f"{c}.frames.csv", ("video_index",), True) for c in live.CAMERAS]
    start = max(s[0][0] for s in (joints, grip, actions, *sources))
    ticks = start + np.arange(count, dtype=np.int64) * 10**9 // live.FPS
    feedback = at(grip, ticks)
    states = np.column_stack((at(joints, ticks), feedback[:, 0])).astype("f4")
    indices = np.column_stack([at(s, ticks) for s in sources]).astype(int)
    with ExitStack() as stack:
        videos = [cv2.VideoCapture(str(folder / f"{c}.mp4")) for c in live.CAMERAS]
        for v in videos:
            stack.callback(v.release)
        frames, previous = [None, None], [-1, -1]
        for t, targets in enumerate(indices):
            for j, target in enumerate(targets):
                while previous[j] < target:
                    ok, frames[j] = videos[j].read()
                    if not ok:
                        raise ValueError(f"Missing {live.CAMERAS[j]} frame {target}")
                    previous[j] += 1
            yield tuple(frames), states[t], feedback[t, 1]


def replay(task, trial, version="e0"):
    pick = task == "pick"
    source = "pick_policies/20261224_pick50" if pick else "placement_policies/20261211_1412"
    rows = json.loads((PROJECT / "output" / source / "audit.json").read_text())["episodes"]
    row = next(r for r in rows if r["trial"] == trial)
    folder = PROJECT / "datasets" / ("pick_from_table" if pick else "place_on_table") / row["source"]
    box = tuple(row["goal_xyxy"])
    bounds = offline_joint_limits()
    solver = fixture_ik(bounds)
    finish = None if pick else RollJepaFinish()
    guard = PickGuard(plan_pick(PROJECT / load_task("place_on_table")["trajectory"]).handover, bounds) if pick else None
    kind = roll_jepa.worker_kind(task, version)
    checkpoint = roll_jepa.checkpoint(PROJECT, task, version)
    times, plans = [], deque()
    with live.policy_process(PROJECT, kind, checkpoint) as (link, horizon):
        samples = observations(folder, row["marked_training_frames"])
        for tick, (frames, state, force) in enumerate(samples):
            feedback = SimpleNamespace(joint_limits=bounds, joints=SimpleNamespace(msg=state[:6]),
                                       gripper_width_mm=lambda: float(state[6])*1000,
                                       grip=SimpleNamespace(msg=SimpleNamespace(force=force)))
            if tick == 0:
                limits = live.CommandLimits(feedback, 90)
            start = time.monotonic()
            action, _, _ = live._act_step(link, tick, start + 1/live.FPS, frames, state, box,
                                          plans, horizon, solver=solver, finish=finish,
                                          representation="relative_tcp", ensemble_steps=link.pick_ensemble_steps)
            q, width = limits.apply(action, state[:6])
            if guard is not None:
                guard.check(feedback, tick, q, width)
            limits.last = q
            times.append((time.monotonic() - start)*1000)
            if (guard or finish).done:
                break
    detector = guard or finish
    if not detector.done:
        raise ValueError(f"{task} 录像结束前未满足停止条件 {detector.events}")
    return dict(task=task, version=version, trial=trial, ticks=len(times), events=detector.events,
                p95_ms=round(float(np.percentile(times, 95)), 3), max_ms=round(max(times), 3),
                over_period=sum(t >= 1000/live.FPS for t in times))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", choices=("place", "pick", "both"), default="both")
    cli.add_argument("--version", choices=tuple(roll_jepa.RELEASES), default="e0")
    cli.add_argument("--trial", type=int, choices=range(1, 51), default=27)
    args = cli.parse_args()
    logger = configure_logging("tube_box_transfer", color=False)
    cv2.setNumThreads(1)
    for name in (("place", "pick") if args.task == "both" else (args.task,)):
        logger.info("Roll-JEPA 离线回放，反馈来自示范录像与记录，未连接设备 %s",
                    replay(name, args.trial, args.version))
