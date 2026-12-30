"""Isolated bridge to the workstation's existing validate_pick control loop."""
import argparse
import json
import os
import select
import shutil
import signal
import sys
from uuid import UUID

import numpy as np

from . import live, p5, pickup
from .signals import SIDE, SERIALS


def notify(state, **fields):
    print("\n" + pickup.PREFIX + json.dumps(dict(state=state, **fields), ensure_ascii=False), flush=True)


def load_backend():
    project = pickup.PROJECT
    sys.path[:0] = [str(project/"scripts"), str(project/"src"), str(project.parents[1]/"pyAgxArm")]
    import validate_pick as vp
    if vp.PROJECT.resolve() != project:
        raise RuntimeError("自主取盒程序路径不匹配")
    return vp


def check_cancel():
    # After GO the only remaining command is STOP. EOF also cancels on parent loss.
    if select.select([0], [], [], 0)[0]:
        raise RuntimeError("已请求停止或工作台连接中断")


def planned_panel(vp, policy, color):
    class PlanPanel(vp.Panel):
        def eligible(self, target, match):
            if match is not None and match[0] != color:
                self.clear_preview()
                self.status = f"WRONG COLOR | EXPECT {color.upper()} | NOT AUTHORIZED"
                return False
            return super().eligible(target, match)

        def claim(self, match):
            return match is not None and match[0] == color and super().claim(match)

        def show(self, cams, setup):
            check_cancel()
            super().show(cams, setup)

    return PlanPanel(policy, "auto")


def prepare(vp, setup, link, horizon, policy):
    if (horizon != vp.pick_horizon(policy) or not link.requires_goal_uv
            or link.goal_site is not None or link.pick_phase_filter):
        raise ValueError("取盒策略的输入规格不匹配")
    link.action_horizon = horizon
    ref = setup.p5
    if (not np.allclose(np.array(ref.xyz_m)*1000, p5.P5_XYZ_MM, atol=.001, rtol=0)
            or abs(np.dot(ref.quat_xyzw, p5.P5_ROT.as_quat())) < .999999):
        raise ValueError("取盒和回座的标称 P5 不一致")
    vp.preflight(setup, link)


def bind(vp, setup):
    live.resolve()
    verify = vp.box_cycle.bind_box_station(setup.task)
    if setup.task.get("arm") != "B" or setup.task["can_port"] != live.CHANNEL:
        raise ValueError("取盒程序未绑定 B 臂 can1")
    pickup.check_station(setup.task["can_transport"], setup.task["selected_cameras"])
    setup.verify_camera_ids(setup.task["selected_cameras"])
    import record_real as station
    specs = station.camera_specs("B", None)
    if specs[SIDE]["serial"] != SERIALS[SIDE]:
        raise ValueError("D415 的工位配置与采集序列号不匹配")
    station.verify_cameras(specs)
    vp.check_start_feedback(setup)
    verify(setup.task)
    return verify


def run(vp, setup, link, trial, policy, request, color):
    root = pickup.RUNS
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 8 * 1024**3:
        raise OSError("取盒逐拍记录需要至少 8 GiB 可用空间")
    from tube_box_transfer.hardware.piper_can import driver_lease
    with live.lease(external_driver=True):
        with driver_lease():
            verify = bind(vp, setup)
            config = dict(policy=policy, task_config=setup.task, target_selection="auto",
                          capture_trial=trial, capture_request=request, expected_color=color,
                          model=vp.model_info(vp.CHECKPOINTS[policy]), horizon=link.action_horizon,
                          ensemble_steps=link.pick_ensemble_steps, match_phase_and_corrections=False)
            if policy in vp.ROLL_POLICIES:
                config.update(model_version=vp.ROLL_POLICIES[policy].upper(),
                              feedback_history_steps=vp.roll_jepa.HISTORY)
            notify("ready")
            # Never let loading a model, a timer, Enter or a default button initiate motion.
            if os.read(0, 128) != ("GO " + request + "\n").encode():
                raise RuntimeError("已取消，未启动运动")
            vp.check_start_feedback(setup)
            verify(setup.task)
            check_cancel()
        panel = planned_panel(vp, policy, color)
        directory = vp.run_path(root, policy)
        directory.mkdir()
        notify("starting", folder=str(directory))
        with vp.record_run(directory, task="pick_from_table", config=config):
            check_cancel()
            # This is the original camera/Enter/ExpertStop/piper_session/hold/report path.
            vp._execute(setup, link, panel, verify, directory)
    pickup.handover(directory, request, trial, policy)
    return directory


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--trial", type=int, required=True, choices=range(1, 19))
    cli.add_argument("--policy", choices=pickup.POLICIES, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true")
    mode.add_argument("--request", type=lambda value: UUID(value).hex)
    args = cli.parse_args()
    color = pickup.expected(args.trial, args.policy)
    vp = load_backend()
    vp.configure_logging("tube_box_transfer", color=False)
    vp.cv2.setNumThreads(1)
    setup = vp.Setup(vp.verify_files(args.policy))
    checkpoint = vp.CHECKPOINTS[args.policy]
    with vp.policy_process(vp.PROJECT, "pick-"+args.policy, checkpoint) as (link, horizon):
        prepare(vp, setup, link, horizon, args.policy)
        if args.offline:
            notify("offline_ok")
            return
        check_cancel()
        folder = run(vp, setup, link, args.trial, args.policy, args.request, color)
    notify("released", folder=str(folder))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        notify("error", reason=str(exc) or type(exc).__name__)
        raise SystemExit(1)
