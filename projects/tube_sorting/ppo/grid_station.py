"""Grid02 physical GUI worker. Keep one lease from OBS3 survey to one explicit command."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import os
from pathlib import Path
import select
from shutil import copy2
import signal
import sys
import traceback

import cv2

from . import deploy, rack_motion, slots
from .policy_io import ga, require
from . import vision


def _output(mode: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = deploy.RUNS / f"{stamp}_{mode}"
    out.mkdir(parents=True)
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


def _prepare_racks(survey, reference, out: Path) -> None:
    """Finish the OBS3 measurement while the inventory still owns its original frames."""
    raw = ga.centers(survey) - ga.centers(reference)
    report = ga.check_rack_drift(raw, ga.RACK_DRIFT_LIMIT_M, report_only=True)
    ga.save(out / "rack_drift.json", report)
    if survey.fixed_marker_center:
        try:
            rack_motion.measure_motion(reference, survey, out, survey.max_reprojection_px,
                                       report_only=True)
        except ValueError as exc:
            # The original two-rack fit is already validated. Never use an
            # unsuccessful common-rim correction in the control transform.
            ga.save(out / "common_rims_unavailable.json", dict(reason=str(exc)))


def _selected_setup(prepared: deploy.GridStartup, reference, ref: dict, references: tuple,
                    pair: tuple[str, str], pick_only: bool) -> deploy.Setup:
    """Build the selected geometry without a recorded-scene policy rollout."""
    profile = prepared.profile
    pitch = deploy.validate_references(prepared.opts, pick_only=pick_only)
    if pair != ga.PAIR:
        profile = slots.slot_profile(prepared.cfg, profile, reference, pair, live=True)
        _, ref = slots.nominal(reference, ref, pair)
        ref["clearance_lift_m"] = profile["clearance_lift_m"]
    return deploy.Setup(prepared.cfg, prepared.opts, prepared.actor, profile, ref, pitch,
                        prepared.code, dry_path=None, single_path=None, references=references,
                        pair=pair, reference_survey=reference)


def run(parent: int) -> None:
    require(parent == os.getppid() and parent > 1, "Grid02 需要当前 GUI 父进程")
    out = _output("inventory")
    try:
        print("[准备] 离线核验工位参考和 Grid02 权重", flush=True)
        ga.require_reference()
        code = deploy.versions()
        cv2.setNumThreads(1)
        with (out / "settings.log").open("x") as log, redirect_stdout(log):
            _, opts, profile, cfg, _ = ga.settings()
        deploy.validate_references(opts)
        prepared = deploy.GridStartup(cfg, opts, profile, code, actor=ga.load())
        folder = out / "reference"
        folder.mkdir()
        reference, ref = ga.recorded(folder)
        references = deploy.reference_views(reference)
        require(deploy.versions() == code, "权重或代码已改变")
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
                    result = deploy.on_device("inventory", out, prepared, rig, device, link,
                                              None, None, False, ready_state=state)
                    state = deploy.legacy.start_sample(rig, device, cfg)
                    _prepare_racks(rig.survey, reference, out)
                    ga.save(out / "complete.json", dict(status="inventory_completed", versions=code, **result))
                    rig.check()
                    require(deploy.binding() == link and deploy.versions() == code, "CAN 或代码已改变")
                    mode, pair = _wait(rig, out)
                    inventory = out
                    out = _output(mode)
                    rig.out = out
                    if mode != "inventory":
                        break

                press = mode == "single"
                rig.pair = rig.survey.pair = pair
                rig.survey.marks = vision.select_side(rig.survey.side_fields, pair)
                setup = _selected_setup(prepared, reference, ref, references, pair, not press)
                confirmation = deploy.approve(mode, link, press=press, with_prior=False, pair=pair,
                                              gui=True, station=True)
                require(deploy.binding() == link and deploy.versions() == code, "CAN 或代码已改变")
                rig.check()
                ga.save(out / "operator.json", dict(mode=mode, confirmed=True, can=link, pair=pair,
                        press=press, prior=None, actor=setup.sha, confirmation=confirmation,
                        inventory_run=inventory.name))
                # The GUI marks manipulated cells unknown in this run's inventory.
                copy2(inventory / "inventory.json", out / "inventory.json")
                path = deploy.prepare_path(setup, rig, state, out, False, None, press=press, pick_only=not press)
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
    args = parser.parse_args()
    require(not sys.stdin.isatty() and os.environ.pop("PPO_GRID02_START", "") == str(args.gui_parent),
            "请从 Grid02 实机 GUI 启动工作站")
    run(args.gui_parent)


if __name__ == "__main__":
    main()
