"""Grid02 physical GUI worker. Keep one lease from OBS3 survey to one explicit command."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import secrets
import select
from shutil import copy2
import signal
import sys
import time
import traceback

import cv2

from . import deploy, slots
from .calibration import shaft
from .policy_io import ga, require
from . import vision
from tube_sorting.common.recording.storage import atomic_json

REVIEW_S = 30


def _output(records, mode: str, pair=()) -> Path:
    records.close()
    out = deploy.new_run(mode, pair)
    records.enter_context(deploy.journal(out, mode, pair, station=True, press=mode == "single"))
    print(out, flush=True)
    return out


def _wait(rig, out: Path) -> tuple[str, tuple[str, ...]]:
    # Use the current observation ID so an earlier click cannot start a new task.
    print(f"GRID02_READY {out.name}", flush=True)
    while True:
        rig.check()
        if select.select([sys.stdin], [], [], .2)[0]:
            request = sys.stdin.readline().split()
            require(len(request) >= 2 and request[0] == out.name, "工作站已关闭或观测编号不符")
            if request[1:] == ["inventory"]:
                return "inventory", ()
            require(len(request) == 4 and request[1] in ("single", "pick"), "无效的抓放请求")
            pair = slots.select(*request[2:])
            source, dest = pair
            inventory = rig.survey.inventory
            require(inventory["A"][source[1:]] is True and inventory["B"][dest[1:]] is False,
                    "须选择已确认有管的源孔和空的目标孔")
            return request[1], pair


def _review_lift(rig, check) -> bool:
    points, _ = shaft.sampling_points(rig.survey.marks)
    x, y = points.mean(axis=(0, 1)).round().astype(int)
    return _review(rig, check, "lift", x, y)


def _review(rig, check, phase, first, second) -> bool:
    """Bind each response to one stationary checkpoint and one GUI run."""
    label = {"lift": "抬升", "press": "按压", "reset": "空爪复位", "result": "抓放结果"}[phase]
    check()
    token = secrets.token_hex(8)
    run = rig.out.name
    deadline = time.monotonic() + REVIEW_S
    print(f"GRID02_{phase.upper()}_REVIEW {run} {token} {first} {second} {REVIEW_S}", flush=True)
    while time.monotonic() < deadline:
        if select.select([sys.stdin], [], [], .05)[0]:
            reply = sys.stdin.readline().split()
            require(reply == [run, "confirm_" + phase, token], f"{label}复核已取消或回复无效")
            if time.monotonic() < deadline:
                return True
            break
        check()
    raise TimeoutError(f"{label}人工复核超时，停止本次任务")


def _verify_transfer(rig, pair: tuple[str, str]) -> dict:
    """Use only the new OBS3 survey. Preserve the camera's unedited inventory."""
    survey = rig.survey
    source, dest = pair
    observed = [survey.inventory[name[0]][name[1:]] for name in pair]
    result = dict(pair=pair, observed=observed, confirmed_by="inventory")
    if observed == [False, True]:
        print(f"[准备] 已确认 {source} 空槽、{dest} 有管", flush=True)
        return result

    labels = {True: "有管", False: "空槽", None: "待确认"}
    readings = [f"{name}（{labels[value]}）" for name, value in zip(pair, observed)]
    require(_review(rig, rig.check, "result", *readings), "未确认抓放完成")
    rig.check()
    for name, occupied in zip(pair, (False, True)):
        rack, slot = name[0], name[1:]
        survey.inventory[rack][slot] = occupied
        survey.present[rack][vision.wrist.NAMES.index(slot)] = occupied
    atomic_json(rig.out / "confirmed_inventory.json", survey.inventory)
    result["confirmed_by"] = "operator"
    print(f"[准备] 已人工确认 {source} 空槽、{dest} 有管", flush=True)
    return result


def run(parent: int, *, after_press: tuple[str, str] | None = None) -> None:
    require(parent == os.getppid() and parent > 1, "Grid02 需要当前 GUI 父进程")
    with ExitStack() as records:
        _run_station(parent, records, after_press)


def _run_station(parent, records, after_press):
    out = _output(records, "inventory")
    try:
        print("[准备] 检查 Grid02 配置和 PPO 权重", flush=True)
        setup = deploy.live_setup(defer_actor=True)
        cfg, opts, code = setup.cfg, setup.opts, setup.code
        rig = deploy.Rig(cfg, out)
        rig.gui_parent = parent
        rig.obs3_first = True

        def cancel(*_):
            rig.set()
            raise KeyboardInterrupt("Operator stop")

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, cancel)
        require(not rig.is_set(), "STOP latched")
        link = deploy.binding()
        print("[准备] 启动双相机，连接试管臂并检查回位路径", flush=True)
        with rig.session():
            rig.survey.station = True
            device = deploy.PickDevices(cfg, opts, cancel_event=rig)
            try:
                state = None
                while True:
                    require(deploy.binding() == link and deploy.versions() == code, "CAN 或代码已改变")
                    ga.save(out / "operator.json", dict(mode="inventory", can=link,
                            confirmation="gui_startup" if state is None else "gui_refresh"))
                    result = deploy.on_device("inventory", out, setup, rig, device, link,
                                              False, ready_state=state, after_press=after_press is not None)
                    if state is None and after_press is not None:
                        result["previous_transfer"] = _verify_transfer(rig, after_press)
                    state = deploy.legacy.start_sample(rig, device, cfg)
                    ga.save(out / "complete.json", dict(status="inventory_completed", versions=code, **result))
                    rig.check()
                    require(deploy.binding() == link and deploy.versions() == code, "CAN 或代码已改变")
                    if setup.actor is None:
                        print("[准备] 加载 PPO 权重", flush=True)
                        setup.actor = ga.load()
                    mode, pair = _wait(rig, out)
                    inventory = out
                    out = _output(records, mode, pair)
                    rig.out = out
                    if mode != "inventory":
                        break

                press = mode == "single"
                rig.review_lift = lambda check: _review_lift(rig, check)
                if press:
                    rig.review_press = lambda check, target, actual: _review(
                        rig, check, "press", target, actual)
                    rig.review_reset = lambda check, width, force: _review(
                        rig, check, "reset", width, force)
                rig.pair = rig.survey.pair = pair
                rig.survey.marks = vision.select_side(rig.survey.side_fields, pair)
                setup.pair = pair
                confirmation = deploy.approve(mode, link, press=press, pair=pair,
                                              gui=True, station=True)
                require(deploy.binding() == link and deploy.versions() == code, "CAN 或代码已改变")
                rig.check()
                ga.save(out / "operator.json", dict(mode=mode, confirmed=True, can=link, pair=pair,
                        press=press, actor=setup.sha, confirmation=confirmation,
                        inventory_run=inventory.name))
                # The GUI marks manipulated cells unknown in this run's inventory.
                confirmed = inventory / "confirmed_inventory.json"
                copy2(confirmed if confirmed.exists() else inventory / "inventory.json", out / "inventory.json")
                path = deploy.prepare_path(setup, rig, state, out, False, press=press, pick_only=not press)
                require(deploy.binding() == link and deploy.versions() == code, "CAN 或代码已改变")
                with device.monitor():
                    result = deploy.stream_cycle(setup, rig, device, out, False, *path, state,
                                                 press=press, pick_only=not press)
            finally:
                errors = device.close()
                require(not errors, f"Device release errors {errors}")
        deploy.complete_run(mode, out, setup, result, press=press, station=True)
    except BaseException as exc:
        # A completed inventory remains valid if the operator stops while choosing.
        name = "station_exit.txt" if (out / "complete.json").exists() else "failure.txt"
        (out / name).write_text(traceback.format_exc())
        print(f"[工作站停止] {exc}", flush=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--gui-parent", required=True, type=int)
    parser.add_argument("--after-press", nargs=2, metavar=("SOURCE", "DEST"))
    args = parser.parse_args()
    require(not sys.stdin.isatty() and os.environ.pop("PPO_GRID02_START", "") == str(args.gui_parent),
            "请从 Grid02 实机 GUI 启动工作站")
    run(args.gui_parent, after_press=slots.select(*args.after_press) if args.after_press else None)


if __name__ == "__main__":
    main()
