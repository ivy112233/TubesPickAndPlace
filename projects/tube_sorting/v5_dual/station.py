"""V5 input/output on the shared station lease. No Grid02 policy inference."""
from __future__ import annotations

import numpy as np

from ppo import dry
from ppo.hardware import Live
from ppo.policy_io import Reading, require
from tube_sorting.common.workflow import central_auto

from . import placement
from .policy import station_rgb


SEGMENTS = {
    "approach": "前往源孔上方",
    "source_view": "到达抓取取景高度",
    "micro": "微调后重新取景",
    "retry": "上撤并重新对准",
    "lift": "提离 36.6 mm 并确认持管",
    "rise": "升至转运高度",
    "back": "持管回观察位 3",
    "leave": "持管前往目标孔上方",
    "rise_empty": "按压后空爪上撤",
    "return_empty": "回观察位 3 复查库存",
}


def inventory_result(pair: tuple[str, str], before: dict, after: dict) -> dict:
    src, dst = pair
    a = after["A"][src[1:]]
    b = after["B"][dst[1:]]
    changes = []
    for rack, cells in before.items():
        for key, old in cells.items():
            new = after[rack][key]
            if rack + key not in pair and old is not None and new is not None and old != new:
                changes.append(rack + key)
    return dict(source_empty=None if a is None else not a, destination_occupied=b,
                pair_matches=a is False and b is True, other_changes=changes,
                seating_verified=False)


class Station(Live):
    def photo(self, label: str, current: Reading) -> tuple[np.ndarray, np.ndarray]:
        frame, side = self.pair(label, after_s=current.stamp, side_after_s=current.stamp)
        return station_rgb(frame.color, side)

    def record(self, kind: str, **fields) -> None:
        if kind == "v5_rgb":
            raw = np.round(fields["raw_mm"], 4)
            stage = "放置" if fields["part"] else "抓取"
            print(f"[V5] {stage} K{fields['k']} 模型输出 XYZ (mm) {raw}", flush=True)
        elif kind == "segment" and fields["name"] in SEGMENTS:
            print(f"[V5] {SEGMENTS[fields['name']]}", flush=True)
        super().record(kind, **fields)

    def jaw(self, action, width: float, *, close=False) -> None:
        # The two V5 policies have no seventh component. Only the close event
        # from the confirmed pickup state issues a grasp through this interface.
        self.check()
        force = self.opts["grip_force_n"]
        require(close and action == "clamp" and width == self.profile["grip_width_m"]
                and force == .3 and self.report["grip_attempted"], "无效的闭爪请求")
        request = dict(phase=action, width_m=width, force_n=force)
        self.report["jaw_requests"].append(request)
        self.record("jaw_request", **request)
        self.dev.arm.move_gripper(width, force, grasp=True, tolerance_m=self.opts["gripper_tolerance_m"])
        self.width = width

    def pick(self, state: Reading) -> None:
        print("[V5] 抓取对准，闭爪", flush=True)
        self.close_grip("clamp", state)
        self.stationary(state)

    def clearance(self, state: Reading) -> None:
        self.grip.settle("force_lift")
        for key in ("after_lift", "before_transfer"):
            self.evidence.checkpoint(key, state.pose, self.profile["held_width_m"])
            self.grip.record_hold(key)
        require(self.report["lift_confirmed"], "未确认提离")
        self.report["contact"] = central_auto.confirm_pick(self.evidence, self.profile, visual_lift=True)
        self.transferring = True
        self.stationary(state)

    def held_at_observation(self, state: Reading) -> None:
        self.evidence.checkpoint("loaded_obs3", state.pose, self.profile["held_width_m"])
        central_auto.check_station(self.evidence.samples, "loaded_obs3", self.profile)
        self.stationary(state)
        self.report["loaded_obs3"] = True
        self.record("handoff", pose=state.pose, width_m=state.width, force_n=state.force)
        print("[V5] 带管返回观察位 3，切换到放置策略", flush=True)

    def over_destination(self, state: Reading) -> None:
        self.evidence.checkpoint("at_hover", state.pose, self.profile["held_width_m"])
        central_auto.check_station(self.evidence.samples, "at_hover", self.profile)
        self.stationary(state)

    def place(self, state: Reading, xy_m: np.ndarray) -> Reading:
        self.stationary(state)
        self.report["destination_verified"] = True
        placement.execute(self, xy_m)
        return self.read()

    def result(self) -> dict:
        out = self.rig.out / "after"
        out.mkdir()
        before = self.rig.survey.inventory
        dry.register(self.rig, self.dev, out)
        result = inventory_result(self.reg.pair, before, self.rig.survey.inventory)
        self.report["inventory"] = result
        return result
