"""Operator-started real cycle. Imported only for the explicit run command."""
from __future__ import annotations

import select
import signal
import sys
import termios
import time
from pathlib import Path

from ppo import deploy, dry
from ppo.grid_station import REVIEW_S as LIFT_REVIEW_S
from ppo.policy_io import Reading, ga, require
from ppo.telemetry import StreamLog
from .cycle import Cycle
from .policy import Pair, YAW
from .preview import locate, nominal_path
from .station import Station
from .workflow import run_cycle


def review_lift(source: str, check) -> bool:
    """Terminal equivalent of grid_station._review_lift, only on D415 uncertainty."""
    check()
    phrase = f"HELD {source}"
    termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    print(f"D415 未确认提离。请现场查看，确实持管才在 {LIFT_REVIEW_S} 秒内输入 {phrase} 继续。"
          "其他输入取消。", flush=True)
    deadline = time.monotonic() + LIFT_REVIEW_S
    while time.monotonic() < deadline:
        if select.select([sys.stdin], [], [], .05)[0]:
            return sys.stdin.readline().strip() == phrase and time.monotonic() < deadline
        check()
    raise TimeoutError("抬升人工复核超时，停止本次任务")


def perform(setup, rig, device, link: dict, actor: Pair) -> dict:
    out = rig.out
    cfg = setup.cfg
    # Same inventory/startup routine as the operator station, using this
    # session's two cameras. It opens the empty jaw and reaches OBS3.
    rig.survey.station = True
    deploy.on_device("inventory", out, setup, rig, device, link, False)
    initial = dry.start_sample(rig, device, cfg)
    start = Reading(*initial, 0.)
    reg, profile = locate(rig.survey, setup.pair, setup.profile, start)
    ga.save(out / "geometry.json", dict(pair=setup.pair, centres_m=reg.centres, profile=profile))
    ga.save(out / "nominal.json", nominal_path(cfg, reg, profile, start))
    dry.unchanged(initial, dry.start_sample(rig, device, cfg))
    require(deploy.binding() == link and deploy.versions() == setup.code, "工位代码或 CAN 已改变")
    rig.check()
    with device.monitor(), StreamLog(out / "live.jsonl") as log:
        io = Station(rig, device, setup.opts, profile, reg, None, start, False, log, press=True)
        try:
            cycle = Cycle(cfg, reg, io.read(), io, actor)
            result = run_cycle(cycle)
            io.check()
            result["hold"] = device.hold()
            require(result["hold"].get("requested"), "结束保持请求未确认")
        except BaseException:
            deploy.fault_hold(device, out)
            raise
        finally:
            io.close()
    result.update(logging=log.summary(), pair=setup.pair, seed=actor.seed)
    matched = result["result"]["pair_matches"]
    result["status"] = "inventory_match" if matched else "inventory_unconfirmed"
    summary = result["result"]
    print(f"抓取决策 {result['decisions'][0]} 次，放置决策 {result['decisions'][1]} 次。"
          f"源孔已空 {summary['source_empty']}，目标孔有管 {summary['destination_occupied']}，"
          f"其余孔位变化 {summary['other_changes']}。请现场核实最终落座。", flush=True)
    return result


def run(out: Path, pair: tuple[str, str], seed: int) -> dict:
    require(sys.stdin.isatty() and sys.stdout.isatty(), "请在现场交互终端启动")
    actor = Pair(seed)
    setup = deploy.live_setup(pair, defer_actor=True)
    rig = deploy.Rig(setup.cfg, out)
    rig.pair = pair
    rig.obs3_first = True
    rig.review_lift = lambda check: review_lift(pair[0], check)
    require(not rig.is_set(), "STOP latched")
    link = deploy.binding()
    src, dst = pair
    print(f"实机 V5 双策略 {seed}，{src} ({YAW[src]}°) → {dst} ({YAW[dst]}°)，"
          f"试管臂 {link['channel']} / {link['serial']}")
    print("确认直指工位、空爪、源孔有管、目标孔为空、两架已开盖、路径与线缆净空、人员隔离并可现场接管。")
    print("确认后调空爪，回观察位 3 并取景。抓取提离、带管回观察位，浅插、松爪、上撤、闭爪按压，空爪回观察位复查库存。")
    dry.prompt(f"RUN V5 {src} {dst}")
    require(not rig.is_set() and deploy.versions() == setup.code, "已停止或工位版本变化")
    ga.save(out / "operator.json", dict(pair=pair, seed=seed, can=link, confirmation="tty",
                                      yaw_deg=[YAW[src], YAW[dst]], station=setup.code["source"]))

    def cancel(*_):
        rig.set()
        raise KeyboardInterrupt("操作员中止")

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, cancel)
    with rig.session():
        require(deploy.binding() == link, "CAN 绑定改变")
        device = deploy.PickDevices(setup.cfg, setup.opts, cancel_event=rig)
        try:
            return perform(setup, rig, device, link, actor)
        finally:
            errors = device.close()
            require(not errors, f"设备释放失败 {errors}")
