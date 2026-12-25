"""V4 wall-clock benchmark against recorded frames and a virtual arm only."""
from __future__ import annotations

from datetime import datetime, timezone
import time

import numpy as np

from ppo import deploy, review, test_live
from ppo.policy_io import Reading, ga, require


def main():
    print("模拟设备计时。所有运动和夹爪消息均发送给测试对象，不打开硬件。", flush=True)
    base = deploy.RUNS / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_bench")
    base.mkdir(parents=True)
    print(base, flush=True)
    marker = dict(hardware_opened=False, virtual_plant=True, actor=deploy.versions()["actor"], pair=ga.PAIR)
    ga.save(base / "mock.json", marker)
    setup = deploy.offline(base)
    survey, ref = ga.recorded(base)
    obs = ref["observation"]
    start = Reading(np.array(obs["flange_pose_m_rad"]), np.array(obs["joint_rad"]), ref["width"], 0.)
    bench = setup, survey, start, test_live.load_images()
    for mode in ("empty", "contact", "press"):
        out = base / mode
        out.mkdir()
        ga.save(out / "mock.json", marker)
        dry, press = mode == "empty", mode == "press"
        then = time.monotonic()
        # test_live.run constructs Plant in place of both the rig and device.
        # This does not call manual(), open a driver or request authorization.
        result, plant = test_live.run(bench, out, dry, press=press)
        duration = time.monotonic() - then
        require(plant.backend == "test_double" and result["steps"] == (ga.H if dry else result["events"]["dest_verified"]+1) and
                len(plant.poses) == result["motion"]["ticks"] and
                result["press_executed"] == press and plant.released == (not dry)
                and result["hold"]["requested"], "Virtual cycle failed")
        require(len(plant.jaws) == (0 if dry else 5 if press else 3), "Virtual gripper sequence")
        if dry:
            ga.verify_start(setup.cfg, plant.p, plant.q, plant.w)
        ga.save(out / "complete.json", dict(**marker, status="virtual_plant_only", duration_s=duration,
                                            versions=setup.code, press=press, hold=result["hold"]))
        trace = review.read(out)
        require(trace["commands"] == len(plant.poses) and trace["decisions"] == result["steps"],
                "Incomplete virtual log")
        ga.save(out / "review.json", trace)
        print(mode, "模拟指令间隔 ms", trace["active_interval_ms"], "日志写入", result["logging"], flush=True)
    ga.save(base / "complete.json", dict(**marker, status="virtual_plant_only", versions=setup.code))
    print("三种模拟流程完成。此记录不可用于真机授权。")


if __name__ == "__main__":
    main()
