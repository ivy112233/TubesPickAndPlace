"""Operator-authorized, single-order station owner. Never imported for archive playback."""

from __future__ import annotations

import hashlib
import os
import signal
import traceback
from dataclasses import replace
from datetime import datetime
from math import hypot
from pathlib import Path
from shutil import copy2

from common.diagnostics.run_record import event, record_run, run_path
from ppo import deploy, dry
from ppo.grid_station import REVIEW_S
from ppo.motion import StationaryMotion
from ppo.policy_io import Reading, ga, require
from ppo.telemetry import StreamLog
from v5_dual.route import Route
from v5_dual.station import Station

from .. import placement
from ..fingerprint import identity
from ..policy import Policy
from ..survey import Survey
from .planning import high_pass, high_preview, overview, prepare_order
from .protocol import ask, emit
from .sequence import staged_cycle

LOCATION = Path("output/ppo/v10_dual_p17")


def progress(stage: str, message: str) -> None:
    print(f"[V10.2 P17] {message}", flush=True)
    emit("progress", stage=stage, message=message)


def signature() -> dict:
    code = identity()
    code["gui"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(__file__).parent.glob("*.py"))
    }
    return code


def snapshots(out: Path, name: str) -> dict:
    return {side: str((out / f"{name}_{side}.png").resolve()) for side in ("wrist", "side")}


class Inventory(Survey):
    """The station opens cameras before there is an order. Never submit its default pair."""

    ordered = False

    def register(self, image, side, flange, out):
        values = super().register(image, side, flange, out)
        if self.ordered:
            return values
        return {
            "method": values["method"],
            "reference": values["reference"],
            "poses": self.poses,
            "selected_pair": None,
        }


class PanelIO(Station):
    """Forward only sparse events at barriers. No GUI round-trips during a joint stream."""

    def photo(self, label: str, current: Reading):
        if label == "aligned_view":
            # Reading.stamp is the joint timestamp. For this photo both camera
            # exposures must also follow the TCP, grip and status observations.
            current = replace(current, stamp=max(self.old_stamps.values()))
        return super().photo(label, current)

    def place(self, state: Reading, xy_m) -> Reading:
        self.stationary(state)
        self.report["destination_verified"] = True
        progress("insert", "自动浅插。到位后松爪、上撤、闭爪、原位按压。")
        placement.execute(self, xy_m)
        return self.read()

    def stationary(self, state: Reading) -> Reading:
        try:
            return super().stationary(state)
        except StationaryMotion as exc:
            # Live.read has already captured the feedback that failed this exact check.
            self.record(
                "stationary_stop", before_pose=state.pose, before_q=state.q,
                before_stamp=state.stamp, after_pose=self.previous.pose,
                after_q=self.previous.q, after_stamp=self.previous.stamp, reason=str(exc),
            )
            raise

    def record(self, kind: str, **fields) -> None:
        if kind == "place_axis_stop":
            # Keep the critical path in memory. The existing close() saves io.json after hold.
            self.report[kind] = dict(can_stamps=self.old_stamps.copy(), **fields)
            return
        super().record(kind, **fields)
        if kind == "place_trim_arrival":
            progress("align", "末段视觉已通过，等待持管微调停稳。尚未浅插。")
        elif kind == "place_trim_ready":
            progress("align", f"放置微调已停稳 · {fields['elapsed_s']:.2f} s，正在拍摄确认图")
        elif kind == "place_recheck":
            emit(kind, slot=fields["slot"], xy=fields["xy_mm"], axis=fields["axis_error_mm"],
                 z=fields["model_z_mm"], height=fields["height_mm"], accepted=fields["accepted"],
                 **snapshots(self.rig.out, "aligned_view"))
        elif kind == "insert_hold":
            force = -fields["trigger"]["force_n"]
            progress("insert", f"夹持反馈 {force:.3f} N，已请求保持，等待停稳复核。未松爪。")
        elif kind == "insert_still":
            emit(kind, z=1000 * fields["flange_z_m"], width=1000 * fields["width_m"],
                 **snapshots(self.rig.out, "insert_hold"))
        elif kind == "insert_feedback":
            emit(kind, **fields)
        elif kind == "insert_continue":
            progress("insert", "停稳后 5 条新反馈合格，自动竖直续插。再次异常即停。")
        elif kind == "v10_rgb":
            corrected = fields.get("correction_review")
            if corrected:
                progress(
                    "pick",
                    f"P17 末段微调复检 · 固定参考 {corrected['fixed_mm']:.6f} mm，"
                    f"高度校正 {corrected['calibrated_mm']:.6f} mm，待原位复拍两组",
                )
            first = fields.get("first_review")
            if first:
                progress(
                    "pick",
                    f"P17 首次停稳 · 固定像素 {first['fixed_mm']:.3f} mm，"
                    f"高度校正 {first['calibrated_mm']:.3f} mm，待原位复拍",
                )
            aim = None
            if fields["part"] == 0 and fields["k"] in (1, 2) and fields["pick_rim"] is not None:
                rim = fields["pick_rim"]
                aim = {
                    "reference": rim["reference"],
                    "observed": list(map(float, rim["rim_uv"])),
                    "target": list(map(float, rim["axis_uv"])),
                }
            emit(
                "decision",
                aim=aim,
                paired_capture=fields.get("paired_capture"),
                placement=(
                    dict(slot=fields["place_rim"]["slot"], inliers=int(fields["place_rim"]["inliers"]),
                         base_mm=(1000 * fields["place_rim"]["delta_m"]).tolist())
                    if fields.get("place_rim") is not None else None
                ),
                label=fields["label"],
                part=fields["part"],
                k=fields["k"],
                raw=fields["control_mm"].tolist(),
                network_norm=hypot(*fields["raw_mm"][:2]),
                control_norm=hypot(*fields["control_mm"][:2]),
                z=1000 * float(fields["pose"][2]),
                checked_z=1000 * float(fields["after_inference_pose"][2]),
                checked_height=fields.get("confirmation_height_mm"),
                **snapshots(self.rig.out, fields["label"]),
            )
        elif kind == "correction" and fields["stage"] == 0 and fields["k"] == 2:
            progress("pick", "本帧确认通过，按原流程再微调一次并复检，尚未闭爪")
        elif kind == "pick_trim_arrival":
            progress("pick", "空爪微调已到位，等待连续静止反馈后再取景")
        elif kind == "pick_trim_ready":
            shift = fields["shift_mrad"]
            progress(
                "pick",
                f"微调停稳复核通过  ·  {fields['elapsed_s']:.2f} s  ·  "
                f"等待期间 J1 / J6 变化 {shift[0]:+.3f} / {shift[5]:+.3f} mrad",
            )
        elif kind == "pick_still_start":
            progress("pick", "末段保持原位，重新拍摄两组双相机图，复核期间不移动")
        elif kind == "pick_still_frame":
            cap = fields["pick_capture"]

            def best(field):
                if cap is None:
                    return None
                return min(max(hypot(*side) for side in values) for values in cap[field].values())

            emit("still_frame", label=fields["label"], height=fields["confirmation_height_mm"],
                 model_z=float(fields["raw_mm"][2]), best=best("registered_mm"),
                 same_plane=best("same_plane_mm"), **snapshots(self.rig.out, fields["label"]))
        elif kind == "pick_still_result":
            emit("still_review", result=fields)
        elif kind == "place_descent":
            emit("place_down", goal=fields["goal_mm"], stopped=fields["stopped_mm"])
            if fields.get("high_aim_m") is not None:
                x, y = 1000 * fields["high_aim_m"]
                progress("align", f"P17 沿用高位指令 XY ({x:.3f}, {y:.3f}) mm，等待末段新图复核")
        elif kind == "place_axis":
            row = fields["place_rim"]
            emit("place_axis", slot=row["slot"], matches=int(row["inliers"]),
                 attempt=fields["attempt"], remaining=fields["extra_views_left"],
                 error=fields["stopped_error_mm"], **snapshots(self.rig.out, fields["label"]))
        elif kind == "place_verified":
            emit("place_ok", **fields)
        elif kind == "correction" and fields["stage"] == 0 and fields["k"] == 1:
            emit("approach", base_xy_mm=fields["base_xy_mm"].tolist())
        elif kind in ("p0_response", "place_response"):
            emit(
                "pair_response",
                k=fields["k"],
                target=fields["requested_mrad"].tolist(),
                feedback=fields["observed_mrad"].tolist(),
            )
            if fields["segment_name"] == "correct_0_1":
                emit("descent", target=fields["target_z_mm"], stopped=fields["stopped_z_mm"])
        elif kind == "jaw_request":
            emit("jaw", phase=fields["phase"], width=round(fields["width_m"] * 1000, 3))


class Session:
    def __init__(self, root: Path, parent: int, policy: Policy, fingerprint: dict):
        self.root = root
        self.policy = policy
        self.setup = deploy.live_setup(defer_actor=True)
        self.rig = deploy.Rig(self.setup.cfg, root)
        self.rig.obs3_first = True
        self.rig.gui_parent = parent
        self.fingerprint = fingerprint
        self.obs_number = 0
        self.link = None
        self.device = None

    def cancel(self, *_) -> None:
        self.rig.set()
        raise KeyboardInterrupt("现场停止请求")

    def guard(self) -> None:
        self.rig.check()
        require(deploy.binding() == self.link, "试管臂 CAN 绑定已改变")
        require(
            deploy.versions() == self.setup.code and signature() == self.fingerprint,
            "工位代码、配置或 V10 模型已改变",
        )
        self.rig.check()

    def start_state(self) -> tuple:
        return dry.start_sample(self.rig, self.device, self.setup.cfg)

    def observe(self, previous: tuple | None) -> tuple:
        self.obs_number += 1
        out = self.root / f"obs_{self.obs_number:03d}"
        out.mkdir()
        self.rig.out = out
        self.guard()
        ga.save(
            out / "operator.json",
            {
                "mode": "inventory",
                "can": self.link,
                "confirmation": "gui_obs3" if previous is None else "stationary_refresh",
            },
        )
        progress(
            "observe",
            "正在检查起点、调整空爪并前往观察位 3" if previous is None else "在观察位 3 重新取景",
        )
        entry = deploy.on_device(
            "inventory",
            out,
            self.setup,
            self.rig,
            self.device,
            self.link,
            False,
            ready_state=previous,
        )
        now = self.start_state()
        ga.save(out / "complete.json", {"status": "inventory_completed", **entry})
        self.guard()
        emit(
            "observation",
            **overview(self.rig.survey, out),
            source="station",
            when=datetime.now().strftime("%H:%M:%S"),
            motion=entry["motion_requested"],
        )
        return now

    def review_lift(self, check) -> bool:
        pair = self.rig.pair
        latest = "lift_confirm" if (self.rig.out / "lift_confirm_side.png").exists() else "lift"
        action, _ = ask(
            "review",
            ("held",),
            check,
            pair=pair,
            timeout=REVIEW_S,
            before=snapshots(self.rig.out, "before_lift"),
            **snapshots(self.rig.out, latest),
        )
        return action == "held"

    def authorize_place(self, arm) -> tuple[str, str]:
        """One operator request bound to this pair, before leaving loaded OBS3."""
        at_rest = arm.io.stationary(arm.current)
        arm.io.photo("loaded_obs3", at_rest)

        def check():
            arm.io.stationary(at_rest)

        def sent():
            arm.io.record("operator_wait", stage="loaded", pose=at_rest.pose, stamp=at_rest.stamp)

        action, pair = ask(
            "loaded", ("place_auto",), check, pair=self.rig.pair, on_prompt=sent,
            z=1000 * float(at_rest.pose[2]), **snapshots(self.rig.out, "loaded_obs3"),
        )
        self.guard()
        arm.current = arm.io.stationary(at_rest)
        arm.io.record("operator_continue", stage="loaded", action=action, pair=pair, pose=arm.current.pose)
        return pair

    def empty(self, io: PanelIO, handoff) -> dict:
        progress("empty", "空爪高位核对，依次经过源孔、观察位、目标孔和观察位")
        start = io.read()
        dry.unchanged(
            (handoff.start.pose, handoff.start.q, handoff.start.width),
            (start.pose, start.q, start.width),
        )
        route = Route(self.setup.cfg, handoff.plan.reg, start, io)

        def capture(label, reading):
            measured = io.stationary(reading)
            io.photo(label, measured)
            io.stationary(measured)
            emit(
                "high",
                label=label,
                z=1000 * float(measured.pose[2]),
                **snapshots(self.rig.out, label),
            )

        high_pass(self.setup.cfg, route, capture)
        return {"status": "empty_returned", "motion": route.report(), "seating_verified": False}

    def monitored(self, handoff, action: str) -> dict:
        out = self.rig.out
        plan = handoff.plan
        with self.device.monitor(), StreamLog(out / "live.jsonl") as log:
            io = PanelIO(
                self.rig,
                self.device,
                self.setup.opts,
                plan.profile,
                plan.reg,
                None,
                handoff.start,
                False,
                log,
                press=action == "pick",
            )
            try:
                if action == "empty":
                    result = self.empty(io, handoff)
                else:
                    io.verify_binding = self.guard
                    arm = handoff.controller(io, io.read())
                    result = staged_cycle(arm, self.authorize_place, progress)
                    inv = result["result"]
                    result["status"] = (
                        "inventory_match" if inv["pair_matches"] else "inventory_unconfirmed"
                    )
                io.check()
                result["hold"] = self.device.hold()
                require(result["hold"].get("requested"), "结束保持请求未确认")
            except BaseException:
                deploy.fault_hold(self.device, out)
                raise
            finally:
                io.close()
        result["logging"] = log.summary()
        return result

    def execute(self, active, action: str, handoff, observation: Path, previous: tuple) -> dict:
        pair = handoff.plan.order.pair
        self.guard()
        dry.unchanged(previous, self.start_state())
        config = {
            "mode": action,
            "pair": pair,
            "source": pair[0],
            "destination": pair[1],
            "observation": observation.name,
            "station": self.fingerprint,
        }
        self.rig.out = active
        self.rig.pair = self.setup.pair = pair
        self.rig.survey = handoff.survey
        self.rig.survey.ordered = True
        self.rig.review_lift = self.review_lift
        with record_run(active, task="v10_dual_p17", config=config):
            ga.save(
                active / "operator.json",
                {
                    "pair": pair,
                    "confirmed": True,
                    "mode": action,
                    "confirmation": "gui_staged",
                    "can": self.link,
                    "inventory_run": observation.name,
                    "calibration": handoff.survey.calibration,
                    "physical_calibration_verified": False,
                },
            )
            ga.save(
                active / "geometry.json",
                {
                    "centres_m": handoff.plan.reg.centres,
                    "profile": handoff.plan.profile,
                    "order_logits": handoff.plan.order.logits,
                    "side_uv": handoff.survey.marks.uv,
                },
            )
            (active / "observation").mkdir()
            for name in (
                "inventory.json",
                "survey_side_original.png",
                "survey_wrist.png",
                "start.json",
                "observation/camera_intrinsics.json",
                "observation/frame.json",
                "observation/wrist_original.png",
            ):
                copy2(observation / name, active / name)
            self.guard()
            dry.unchanged(previous, self.start_state())
            result = self.monitored(handoff, action)
            ga.save(active / "complete.json", result)
        return result

    def orders(self) -> dict:
        initial = self.rig.survey
        self.rig.survey = Inventory(initial, self.policy)
        state = self.observe(None)
        while True:
            observation = self.rig.out
            action, pair = ask("select", ("plan", "refresh", "finish"), self.rig.check)
            if action == "finish":
                return {"status": "observation_ended"}
            if action == "refresh":
                state = self.observe(state)
                continue
            self.guard()
            dry.unchanged(state, self.start_state())
            progress("plan", "正在核对所选试管、目标孔和两条静态路径")
            try:
                handoff, plan = prepare_order(
                    self.rig.survey, pair, Reading(*state, 0.0), self.setup.cfg, self.setup.profile
                )
                empty = high_preview(handoff)
            except (ValueError, RuntimeError) as exc:
                # Only a planning failure with no dispatch is editable.
                self.guard()
                dry.unchanged(state, self.start_state())
                event(observation, "preflight_rejected", pair=pair, reason=str(exc))
                emit("rejected", message=str(exc))
                continue
            plan["empty_ticks"] = empty["motion"]["ticks"]
            self.guard()
            dry.unchanged(state, self.start_state())
            event(observation, "preflight_ready", plan=plan)
            action, _ = ask(
                "planned", ("edit", "finish", "empty", "pick"), self.rig.check, pair=pair, plan=plan
            )
            event(observation, "operator_choice", pair=pair, action=action)
            if action == "finish":
                return {"status": "observation_ended"}
            if action == "edit":
                continue
            active = run_path(self.root, "_".join((*pair, action)))
            active.mkdir()
            ga.save(active / "nominal.json", handoff.preview)
            ga.save(active / "empty_plan.json", empty)
            emit("order", path=str(active.resolve()), mode=action)
            original = self.rig.survey
            result = self.execute(active, action, handoff, observation, state)
            if action == "pick":
                emit(
                    "result",
                    **overview(self.rig.survey, active / "after"),
                    when=datetime.now().strftime("%H:%M:%S"),
                    result=result["result"],
                    pair=pair,
                )
                return {
                    "status": result["status"],
                    "order": active.name,
                    "seating_verified": False,
                    "inventory": result["result"],
                }
            self.rig.survey = original
            state = self.observe(self.start_state())
            emit("empty_done", pair=pair)

    def own(self) -> dict:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, self.cancel)
        require(not self.rig.is_set(), "STOP 已锁存")
        self.link = deploy.binding()
        print(f"试管臂 {self.link['channel']} / {self.link['serial']}", flush=True)
        progress("observe", "检查工位配置、设备独占和双相机")
        with self.rig.session():
            self.device = deploy.PickDevices(self.setup.cfg, self.setup.opts, cancel_event=self.rig)
            try:
                result = self.orders()
            finally:
                errors = self.device.close()
                require(not errors, f"设备释放失败 {errors}")
        return result


def run(parent: int) -> None:
    require(os.getppid() == parent and parent > 1, "工作站窗口已关闭")
    out = run_path(LOCATION, "v10_gui")
    out.mkdir(parents=True)
    emit("session", path=str(out.resolve()))
    with record_run(out, task="v10_gui", config={"confirmation": "gui_obs3", "mode": "staged"}):
        try:
            progress("observe", "载入六份权重并核对工位版本")
            fingerprint = signature()
            ga.save(out / "versions.json", fingerprint)
            policy = Policy()
            session = Session(out, parent, policy, fingerprint)
            result = session.own()
            ga.save(out / "complete.json", result)
        except BaseException:
            (out / "failure.txt").write_text(traceback.format_exc())
            raise
