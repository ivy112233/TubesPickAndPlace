"""Grid02 单管抓放。默认只做离线检查。"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, redirect_stdout
from dataclasses import dataclass
import os
from pathlib import Path
import signal
import sys
import traceback

import cv2
import numpy as np

from common.diagnostics.run_record import model_info, record_run, run_path
from .policy_io import PAIR, ROOT, Reading, Registration, ga, require
from .cycle import MAX_FINE, Cycle
from .pick_survey import PickSurvey
from .approach import reference_views
from .hardware import Live
from . import live, slots, startup
from .calibration.tool_pose import yaw_for
from .telemetry import StreamLog
from .replay_io import plan
from .sensing import check_recording, clearance, loaded_reference, validate_references
from . import dry as legacy
from .pick import PickDevices, return_path, return_from_dry
from . import station
from .station import binding, TUBE_CAN

RUNS = ROOT.parent / "output/ppo"
EXPERIMENTS = ROOT.parent / "experiments/ppo"


def new_run(mode, pair=()):
    root = EXPERIMENTS if mode in ("model", "check", "bench") else RUNS
    label = "_".join((*pair, mode)) if mode in ("single", "pick", "dry") else mode
    out = run_path(root, label)
    out.mkdir(parents=True)
    return out


def journal(out, mode, pair=(), **options):
    config = dict(mode=mode, pair=pair, model=model_info(ROOT / "weights/actor.pt"), **options)
    return record_run(out, task="ppo", config=config)


class Rig(legacy.DryRig):
    gui_parent: int | None = None
    obs3_first = False
    pair = PAIR

    @contextmanager
    def session(self):
        if not self.obs3_first:
            with super().session() as rig:
                yield rig
            return
        # The parked wrist cable can cover the D415 tag. Keep the original
        # station lease and calibration checks. Only register racks at OBS3.
        with ExitStack() as stack:
            lease = station.DeviceLease(self.config)
            stack.callback(lease.close)
            cameras = []
            for side in (False, True):
                raw = station.camera(self.config, side)
                raw.start()
                stream = station.LiveCamera(raw, self.side_buffer.append if side else lambda _: None)
                stack.callback(stream.stop)
                cameras.append(stream)
            self.wrist, self.side = cameras
            self.side.capture()
            w, s = self.next_pair()
            self.survey = PickSurvey(self.pair, station.intrinsics(self.config, self.wrist, w, False),
                                     station.intrinsics(self.config, self.side, s, True))
            station.save_rgb(self.out / "before_motion.png", cv2.cvtColor(s.color, cv2.COLOR_BGR2RGB))
            ga.save(self.out / "preview.json", dict(registration="deferred_to_obs3"))
            try:
                with station.shared_wrist(self.config, self.wrist, lease, self.check):
                    yield self
            finally:
                ga.save(self.out / "unpaired.json", dict(skipped_wrist=self.skipped_wrist))

    def is_set(self) -> bool:
        if self.gui_parent is not None and os.getppid() != self.gui_parent:
            self.set()
        if (ROOT / "STOP").exists():
            self.set()
        return super().is_set()


def versions() -> dict:
    return legacy.versions()


@dataclass
class LiveSetup:
    """Runtime inputs. The GUI loads the actor once after the first survey."""
    cfg: object
    opts: dict
    profile: dict
    code: dict
    actor: object | None = None
    pair: tuple[str, str] = PAIR

    @property
    def sha(self) -> str:
        return self.code["actor"]


@dataclass
class ArchiveSetup:
    cfg: object
    opts: dict
    actor: object
    profile: dict
    ref: dict
    pitch: float
    code: dict
    dry_path: np.ndarray | None
    single_path: np.ndarray
    references: tuple
    pair: tuple[str, str] = PAIR
    reference_survey: ga.Survey | None = None

    @property
    def sha(self) -> str:
        return self.code["actor"]


def endpoint(plan_result: dict) -> dict:
    return dict(final_pose=plan_result["last_target"],
                final_joint_rad=plan_result["last_joint"])


def check_return(cfg, result: dict, width: float) -> None:
    return_path(cfg, (result["last_target"], result["last_joint"], width), endpoint(result))


def summary(result: dict) -> str:
    info = result["motion"]
    return (f"{result['steps']} 步，{info['ticks']} 个关节目标，"
            f"参考时长 {info['nominal_motion_s']:.2f} s，"
            f"最小关节余量 {np.degrees(info['min_joint_margin_rad']):.2f}°")


def live_setup(pair: tuple[str, str] = PAIR, *, defer_actor: bool = False) -> LiveSetup:
    """Prepare hardware-independent inputs. Geometry is unknown until OBS3."""
    cv2.setNumThreads(1)
    code = versions()
    cfg, opts, profile = live.settings()
    return LiveSetup(cfg, opts, profile, code, None if defer_actor else ga.load(), pair)


def offline(out: Path, *, check_press=True, pick_only=False, include_high=True,
            pair=PAIR, replay_history=False) -> ArchiveSetup:
    require(slots.select(*pair) == pair, "Invalid pair")
    require(pair == PAIR or not include_high, "Custom slots require direct mode")
    require(not (check_press and pick_only), "Press is not part of pick")
    ga.require_reference()
    code = versions()
    root = out / "offline"
    root.mkdir()
    with (root / "settings.log").open("x") as log, redirect_stdout(log):
        _, opts, profile, cfg, _ = ga.settings()
    pitch = validate_references(opts, pick_only=pick_only)
    actor = ga.load()
    survey, ref = ga.recorded(root)
    reference_survey = survey
    references = reference_views(survey, pick_only=pick_only)
    ga.save(root / "wrist_references.json", {
        key: [r.index for r in group] for key, group in zip(PAIR, references[1])})
    obs = ref["observation"]
    state = Reading(np.array(obs["flange_pose_m_rad"]), np.array(obs["joint_rad"]),
                    ref["width"], 0.)
    # Only the explicit offline diagnostic replays a prior grasp and release.
    if replay_history or pair == PAIR:
        reg = Registration(survey, ref, state.pose)
        checked = clearance(profile, reg, survey)
        if replay_history:
            check_recording(root / "recording", opts, checked, reg)
    if pair != PAIR:
        if not pick_only:
            loaded_reference(survey, pair[1][1:])
        profile = slots.slot_profile(cfg, profile, survey, pair)
        survey, ref = slots.nominal(survey, ref, pair)
        ref["clearance_lift_m"] = profile["clearance_lift_m"]
        reg = Registration(survey, ref, state.pose)
        checked = clearance(profile, reg, survey)
        ga.save(root / "selected.json", dict(pair=pair, nominal=True, reference=PAIR,
                centres_m=reg.centres, sim_xy_mm=reg.xy, yaw_deg=yaw_for(pair),
                carry_m=reg.carry_m, align_m=reg.align_m, offset_m=reg.offset_m, profile=checked))
    paths = {}
    modes = ("dry", "single") if include_high else ("single",)
    for name in (("pick",) if pick_only else modes):
        result, paths[name] = plan(cfg, checked, actor, survey, ref, state, root / name, name == "dry",
                                   check_press=check_press and name == "single", pick_only=pick_only)
        if name == "dry":
            check_return(cfg, result, ref["width"])
        label = {"dry": "高位空跑", "pick": "抓取抬升预演",
                 "single": "抓放及按压预演" if check_press else "抓放预演"}[name]
        print("离线" + label + "通过，" + summary(result), flush=True)
    ga.save(root / "result.json", dict(status="offline_passed", versions=code,
            hardware_opened=False, actor=code["actor"], pair=pair, pitch_px=pitch,
            replayed_history=replay_history))
    return ArchiveSetup(cfg, opts, actor, profile, ref, pitch, code, paths.get("dry"),
                 paths["pick" if pick_only else "single"], references, pair, reference_survey)


def gui_confirm(messages: list[str], phrase: str) -> None:
    """Collect a fresh operator response locally. Never read a pipe or a CLI answer."""
    import tkinter as tk
    from tkinter import simpledialog

    root = tk.Tk()
    root.withdraw()
    try:
        prompt = "\n".join(messages) + f"\n\n现场核实后输入 {phrase} 继续，其他输入取消。"
        answer = simpledialog.askstring("PPO 实机操作确认", prompt, parent=root)
        require(answer == phrase, "未确认实机操作，已取消")
    finally:
        root.destroy()


def approve(mode: str, link: dict, *, press: bool, pair=PAIR,
            gui=False, station=False) -> str:
    messages = []

    def notice(message: str) -> None:
        print(message, flush=True)
        messages.append(message)

    def confirm(phrase: str) -> str:
        if gui:
            gui_confirm(messages, phrase)
            return "gui"
        legacy.prompt(phrase)
        return "tty"

    source, dest = pair
    direct = gui and mode == "single"
    action = "已点击开始实机抓放，检查通过后自动执行。" if direct else "确认后将使能并移动机械臂。"
    notice(f"试管臂 {link['channel']}，序列号 {link['serial']}。{action}")
    if not station:
        notice("仅限 V4 前移 75 mm、抬高 13 mm 工位。确认空爪，开度 ≤12 mm。")
    notice("确认双架开盖、从底座至两架全程净空、线缆有余量、人员隔离且现场急停可用。")
    if pair != PAIR:
        notice("自选孔位使用本轮观测与架体几何推算。请核实所选孔位、腕部姿态及相邻管净空。")
    if mode == "pick":
        notice(f"确认 {source} 有管、{dest} 为空。以 10% 真实抓取 {source}。")
        notice(f"接近时融合腕部画面，夹取前最多 {MAX_FINE} 轮有效水平精调，响应不足不计轮次。")
        notice(f"抬升并在 {source} 上方保持夹持。不转运、不松爪、不回位。操作人须在场接管。")
        return confirm(f"RUN STREAM PICK {source}" if pair == PAIR else f"RUN STREAM PICK {source} {dest}")
    if mode in ("dry", "observe", "inventory"):
        notice("先按实测起点以 10% 回观察位 3。从当前空爪姿态直接 MoveJ，已到位则跳过，全程不动夹爪。")
        if mode == "inventory":
            notice("到观察位 3 后拍摄双架并更新库存，不抓放。")
            return confirm("RUN INVENTORY")
        if mode == "observe":
            notice("到观察位 3 后保持，不执行 PPO 空跑或抓放。")
            return confirm("RUN OBS3")
    elif station:
        notice("从观察位 3 开始单次 PPO 抓放。")
    else:
        notice("直接执行单次 PPO 抓放。必要时先以 10% 回观察位 3，本轮路径检查通过后实抓，不执行真机空跑。")
    notice(f"确认 {source} 有管、{dest} 为空。")
    if mode == "single":
        notice("PPO 视觉对孔后原位开爪自由落管，不持管下插。无法自动确认是否入孔。")
    notice("局部 10%，高位转运 20%。异常尝试保持，不自动松爪、重试或回位。")
    if mode == "dry":
        notice("连续高位空跑，不操作夹爪。正常结束后会以 10% 空爪回观察位 3。")
        return confirm("RUN STREAM DRY AG4 BE4 RETURN OBS3")
    elif press:
        notice("对孔高度松爪后张爪抬升 17 mm，随后合空爪按至 236 mm，再抬起张爪。")
        notice("固定高度按压，无法检测是否触底。现场核对试管、夹指和架体规格。")
        if not direct:
            return confirm(f"RUN STREAM SINGLE {source} {dest} PRESS")
    else:
        notice("一次真实抓取、转运、对孔高度松爪及撤离。无按压，须人工核对落座。")
        if not direct:
            return confirm(f"RUN STREAM SINGLE {source} {dest}")
    return "gui_click"


def preflight(setup: LiveSetup, rig, device, start, out: Path, dry: bool, *,
              press=False, pick_only=False) -> tuple:
    try:
        legacy.register(rig, device, out)
    except ValueError as exc:
        if str(exc) == "D415 central tag missing":
            raise ValueError("观察位 3 的 D415 未识别到中央标记，请检查线缆遮挡和标记可见性。未开始抓取。") from exc
        raise
    current = legacy.start_sample(rig, device, setup.cfg)
    legacy.unchanged(start, current)
    return prepare_path(setup, rig, current, out, dry, press=press, pick_only=pick_only)


def prepare_path(setup: LiveSetup, rig, start, out: Path, dry: bool, *,
                 press=False, pick_only=False) -> tuple:
    p, q, width = start
    state = Reading(p, q, width, 0.)
    require(rig.survey.pair == setup.pair, "本次观测与选孔不一致")
    ref, profile = live.geometry(rig.survey, setup.profile)
    reg = Registration(rig.survey, ref, p)
    ga.save(out / "clearance.json", dict(pair=setup.pair, centres_m=reg.centres,
                                         cells_m=ref["live_cells_m"], alignment_z_m=reg.align_m,
                                         profile=profile))
    if dry:
        result, raised = plan(setup.cfg, profile, setup.actor, rig.survey, ref, state,
                              out / "high", True)
        check_return(setup.cfg, result, width)
    _, full = plan(setup.cfg, profile, setup.actor, rig.survey, ref, state,
                   out / "contact", False,
                   check_press=press, pick_only=pick_only)
    rig.check()
    return reg, profile, (raised if dry else full)


def fault_hold(device, out: Path) -> None:
    if getattr(device, "stream_hold_attempted", False):
        return
    device.stream_hold_attempted = True
    try:
        hold = device.hold()
    except Exception as exc:
        hold = dict(requested=False, reason=str(exc))
    print("已中止，不会自动回位或松爪。请核实试管与机械臂状态。保持请求", hold, flush=True)
    ga.save(out / "failure_hold.json", hold)


def stream_cycle(setup: LiveSetup, rig, device, out: Path, dry: bool, reg, profile, preview,
                 initial, *, press=False, pick_only=False) -> dict:
    p, q, width = initial
    if not reg.station:
        p, q, width = legacy.start_sample(rig, device, setup.cfg)
        legacy.unchanged(initial, (p, q, width))
    with StreamLog(out / "live.jsonl") as stream:
        io = Live(rig, device, setup.opts, profile, reg, None,
                  Reading(p, q, width, 0.), dry, stream, press=press, pick_only=pick_only)
        try:
            state = io.read()
            episode = Cycle(setup.cfg, setup.actor, reg, io, state, dry=dry, preview=preview,
                            pick_only=pick_only)
            result = episode.run()
            io.check()
            if dry:
                require(not io.report["jaw_requests"], "Unexpected dry jaw command")
                print("高位空跑结束，正在核验空爪回观察位 3 的路径。", flush=True)
                current = legacy.read_state(rig, device)
                require(abs(current[2]-width) <= .001, "Width changed during dry run")
                end = return_from_dry(setup.cfg, rig, device, current, endpoint(result), out)
                ga.verify_start(setup.cfg, *end)
                ga.save(out / "returned_obs3.json", dict(pose=end[0], q=end[1], width_m=end[2]))
            elif pick_only:
                require(io.report["grip_attempted"] and not io.report["release_attempted"]
                        and io.report["lift_confirmed"] and io.report["contact"]["outcome"] == "likely_held"
                        and io.grip is not None and not io.opened and not io.transferring,
                        "Missing source lift or grip evidence")
            else:
                require(io.report["release_verified"],
                        "Single cycle release not verified")
                if press:
                    from .post_press import execute
                    print("原位松爪及撤离完成，进入 V4 单次按压。", flush=True)
                    result.update(execute(io))
            io.check()
            result["hold"] = device.hold()
            require(result["hold"].get("requested"), "End hold not requested")
            if pick_only:
                # Verify grip feedback under hold without issuing another jaw request.
                held = io.stationary(io.read())
                episode.motion.feedback(held)
                result.update(source=setup.pair[0], lift_confirmed=True, held_pose=held.pose,
                              held_joint_rad=held.q, held_width_m=held.width, held_force_n=held.force)
            io.check()
        except BaseException:
            # Request a hold before writing reports or tearing down the watchdog.
            fault_hold(device, out)
            raise
        finally:
            io.close()
    result["logging"] = stream.summary()
    ga.save(out / "log_timing.json", result["logging"])
    return result


def on_device(mode: str, out: Path, setup: LiveSetup, rig, device, link: dict,
              press: bool, *, ready_state: tuple | None = None, after_press: bool = False) -> dict:
    dry, only = mode == "dry", mode in ("observe", "inventory")
    cfg = setup.cfg
    # Read and log raw feedback before applying the stricter OBS3 policy gate.
    if ready_state is None:
        initial = device.connect_at_rest(rig, link, parked=True)
    else:
        # The GUI kept the same device lease. Never move back silently after selection.
        initial = legacy.start_sample(rig, device, cfg)
        legacy.unchanged(ready_state, initial)
    entry_profile = setup.profile
    if mode == "inventory" and ready_state is None and rig.survey.station:
        entry_profile = dict(entry_profile, grid_startup=True, after_press=after_press)
    measured = startup.describe(cfg, initial, entry_profile)
    ga.save(out / "initial.json", measured)
    print(f"当前法兰 XYZ (mm) {np.round(1000*initial[0][:3], 2)}，"
          f"距观察位 3 {1000*measured['obs3_distance_m']:.1f} mm，"
          f"夹爪 {1000*initial[2]:.2f} mm。", flush=True)
    entry = startup.plan(cfg, initial, entry_profile)
    ga.save(out / "entry.json", entry)
    moving = bool(entry["targets"]) or "jaw_target_m" in entry
    require(not moving or ready_state is None, "等待期间已离开观察位 3，请重新准备")

    def at_observation(state):
        ga.verify_start(cfg, *state)
        ga.save(out / "start.json", dict(tcp=state[0], q=state[1], width_m=state[2]))
        if mode in ("single", "pick", "inventory"):
            # Only direct Grid02 surveys retry a two-rack marker conflict.
            rig.survey.allow_center_refit = True
        if only:
            if mode == "inventory":
                rig.survey.inventory_only = True
                legacy.register(rig, device, out)
            return None
        # Capture both cameras here, never reuse a parked wrist frame.
        return preflight(setup, rig, device, state, out, dry, press=press,
                         pick_only=mode == "pick")

    def guard():
        require(versions() == setup.code and binding() == link, "Configuration or CAN changed")
        rig.check()

    start = initial
    if moving:
        (out / "entry").mkdir()
        if "jaw_target_m" in entry:
            print("回位路径检查通过，将先在静止状态把空爪调至 10 mm。", flush=True)
        if entry["targets"]:
            path = "分两段" if len(entry["targets"]) == 2 else "直接"
            print(f"回位路径检查通过，以 10% 速度{path} MoveJ 到观察位 3。", flush=True)
        else:
            print("已经在观察位 3，只调整空爪开度。", flush=True)
    else:
        print("已经在观察位 3，跳过回位。", flush=True)
        prepared = at_observation(start)
        if only:
            legacy.unchanged(initial, legacy.start_sample(rig, device, cfg))
            return dict(entry=entry["kind"], motion_requested=False)
    guard()
    if moving:
        startup.recheck(cfg, rig, device, link, initial, entry_profile, entry)
    try:
        if moving:
            startup.enable(cfg, rig, device)
        else:
            device.enable_at_rest(rig, link, initial)
        with device.monitor():
            require(binding() == link, "Tube arm binding changed")
            if moving:
                start = startup.execute(cfg, rig, device, link, initial, entry_profile, out / "entry", entry)
                prepared = at_observation(start)
                guard()
            if only:
                hold = device.hold()
                require(hold.get("requested"), "OBS3 hold not requested")
                return dict(entry=entry["kind"], motion_requested=True, hold=hold)
            result = stream_cycle(setup, rig, device, out, dry, *prepared, start, press=press,
                                  pick_only=mode == "pick")
            result["entry"] = entry["kind"]
            return result
    except BaseException:
        fault_hold(device, out)
        raise


def manual(mode: str, out: Path, setup: LiveSetup, *, press=False,
           gui_parent: int | None = None) -> None:
    gui = gui_parent is not None
    if gui:
        require(mode in ("single", "pick", "inventory")
                and gui_parent == os.getppid(), "GUI 只允许从当前工作站更新库存、直接抓取或抓放")
        if mode == "single":
            request = " ".join(setup.pair) + (" PRESS" if press else "")
            require(os.environ.pop("PPO_GUI_SINGLE", None) == request,
                    "未收到本次所选孔位的 GUI 抓放请求")
    else:
        require(mode in ("dry", "observe", "inventory", "pick", "single") and sys.stdin.isatty() and sys.stdout.isatty(),
                "仅限现场交互终端，禁止管道确认")
    require(not press or mode == "single", "按压仅支持单次抓放")
    require(setup.pair == PAIR or mode in ("pick", "single"), "Custom slot pair requires direct operation")
    rig = Rig(setup.cfg, out)
    rig.pair = setup.pair
    rig.gui_parent = gui_parent
    require(not rig.is_set(), "STOP latched")
    link = binding()
    confirmation = approve(
        mode, link, press=press, pair=setup.pair, gui=gui)
    require(not rig.is_set() and versions() == setup.code, "STOP or code changed")
    ga.save(out / "operator.json", dict(mode=mode, confirmed=True, can=link, pair=setup.pair, press=press,
                                       actor=setup.sha, confirmation=confirmation))

    def cancel(*_):
        rig.set()
        raise KeyboardInterrupt("Operator stop")

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, cancel)
    rig.obs3_first = True
    with rig.session():
        require(binding() == link, "CAN 绑定改变")
        device = PickDevices(setup.cfg, setup.opts, cancel_event=rig)
        try:
            result = on_device(mode, out, setup, rig, device, link, press)
        finally:
            errors = device.close()
            require(not errors, f"Device release errors {errors}")
    complete_run(mode, out, setup, result, press=press)


def complete_run(mode: str, out: Path, setup: LiveSetup, result: dict, *, press: bool, station: bool = False) -> None:
    dry = mode == "dry"
    if mode in ("observe", "inventory"):
        status = "inventory_completed" if mode == "inventory" else "observation_completed"
        ga.save(out / "complete.json", dict(status=status, actor=setup.sha, versions=setup.code, **result))
        print("观察位 3 已核验，未空跑、未操作夹爪。")
        return
    files = ["live.jsonl", "io.json", "operator.json", "clearance.json"]
    if station:
        files.append("inventory.json")
    else:
        files.extend(["survey.json", "initial.json", "entry.json", "start.json"])
    if dry:
        files.extend(["return.jsonl", "returned_obs3.json"])
    if not dry:
        files.append("shaft.json")
    result.update(status=mode+"_completed", actor=setup.sha, pair=setup.pair, versions=setup.code,
                  returned_obs3=dry, evidence={k: ga.digest(out / k) for k in files})
    ga.save(out / "complete.json", result)
    if mode == "pick":
        print(f"{setup.pair[0]} 抓取与抬升证据通过，已请求保持夹持。未转运或松爪，请现场接管。")
    elif dry:
        print("空跑完成，已回观察位 3。")
    elif press and result.get("operator_confirmed_seated"):
        print("按压超时后由操作员确认落座，已撤离并张开空爪。")
    elif press:
        print("已完成原位松爪、撤离和 V4 单次按压，未验证入孔及落座，请现场检查。")
    else:
        print("已确认对孔高度开爪和撤离。没有按压，未验证入孔及落座，请现场检查。")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        epilog="自选孔位支持 check、pick、single。仅限 A 架到 B 架的内圈可达孔位。")
    parser.add_argument("mode", nargs="?", choices=("model", "check", "observe", "inventory", "dry", "pick", "single"),
                        default="check", help="model 仅检查固定样例的模型输出，check 检查完整轨迹。pick 抓取并保持，single 直接执行单次抓放，无需真机空跑")
    parser.add_argument("--source", type=str.upper, default=PAIR[0], help="A 架源孔，如 AF5，默认 AG4")
    parser.add_argument("--dest", type=str.upper, default=PAIR[1], help="B 架空孔，如 BF3，默认 BE4")
    parser.add_argument("--press", action="store_true", help="对孔高度松爪并撤离后追加 V4 单次按压")
    parser.add_argument("--gui-parent", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.press and args.mode != "single":
        parser.error("附加 V4 按压仅允许 single --press")
    try:
        pair = slots.select(args.source, args.dest)
    except ValueError as exc:
        parser.error(str(exc))
    custom = pair != PAIR
    if custom and args.mode not in ("check", "pick", "single"):
        parser.error("自选孔位支持 check、pick、single")
    out = new_run(args.mode, pair)
    with journal(out, args.mode, pair, press=args.press):
        _run(args, out, pair, custom)


def _run(args, out, pair, custom):
    print(out, flush=True)
    try:
        if args.mode == "model":
            from .weights import preview
            report = preview()
            ga.save(out / "complete.json", dict(status="model_checked", hardware_opened=False,
                                               pair=PAIR, **report))
            print(f"AG4 → BE4 · {report['steps']} 组样例推理通过，最大输出差 {report['max_error']:.6g}。"
                  "未验证轨迹，未连接硬件。")
            return
        if args.mode == "pick":
            print(f"PPO 抓取 {pair[0]} 并保持，{pair[1]} 只作目标孔输入", flush=True)
        elif args.mode == "inventory":
            print("观察位 3 · 更新双架库存", flush=True)
        elif args.mode != "observe":
            print(f"PPO 孔位 {pair[0]} → {pair[1]} · 相对转腕 {yaw_for(pair)}°", flush=True)
        if args.mode == "check":
            setup = offline(out, pair=pair, check_press=True, replay_history=True, include_high=not custom)
            ga.save(out / "complete.json", dict(status="offline_passed", hardware_opened=False,
                                               pair=setup.pair, actor=setup.sha, versions=setup.code))
            print("基准记录与所选孔位离线轨迹检查通过，未连接硬件，现场占用和对孔待核验。")
        else:
            manual(args.mode, out, live_setup(pair), press=args.press, gui_parent=args.gui_parent)
    except BaseException:
        (out / "failure.txt").write_text(traceback.format_exc())
        raise
