"""One pick request belongs to exactly one natural-grasp P5 trial."""
import json
import math
from pathlib import Path

from . import p5
from .signals import ADAPTER, TOP, WRIST, SERIALS

PROJECT = (Path(__file__).resolve().parents[1]/"box_transfer").resolve()
RUNS = PROJECT/"output/pick_from_table"
POLICIES = {"v8c": "V8-C（默认）", "roll-jepa-e3-c": "Roll-JEPA E3-C"}
COLORS = {"红": "red", "黄": "yellow", "绿": "green"}
PREFIX = "@@P5_PICK@@"


def automatic(trial):
    return p5.TRIALS[trial]["pickup"] == "是"


def expected(trial, policy):
    if policy not in POLICIES or not automatic(trial):
        raise ValueError("仅清单 01–18 可使用指定的自主取盒策略")
    return COLORS[p5.TRIALS[trial]["color"]]


def check_station(link, cameras):
    if (link.get("channel") != "can1" or link.get("serial") != ADAPTER or
            link.get("bitrate") != 1000000 or link.get("operstate") != "UP" or
            link.get("state") != "ERROR-ACTIVE"):
        raise ValueError("取盒需要 B 臂原绑定的 can1，状态正常且速率为 1 Mbit/s")
    if any(cameras[k]["serial"] != SERIALS[k] for k in (TOP, WRIST)):
        raise ValueError("取盒和示教的顶视、腕部相机不一致")


def handover(folder, request, trial, policy):
    """Verify the exact run, not just a successful process exit or the last report on disk."""
    folder = Path(folder).resolve(strict=True)
    if folder.parent != RUNS.resolve():
        raise ValueError("取盒报告不在本机取盒目录")
    cfg = json.loads((folder/"config_snapshot.json").read_text())
    if (cfg.get("capture_request") != request or cfg.get("capture_trial") != trial
            or not request or cfg.get("run_id") != folder.name or cfg.get("policy") != policy):
        raise ValueError("取盒记录与本次清单请求不匹配")
    result = json.loads((folder/"result.json").read_text())
    if (result.get("task") != "pick_from_table" or result.get("policy") != policy or
            result.get("outcome") != "p5_reached" or result.get("error")):
        raise ValueError(f"未完成取盒到 P5，结果 {result.get('outcome')}　{result.get('error', '')}")
    if result.get("can_port") != "can1" or result.get("color") != expected(trial, policy):
        raise ValueError("取盒臂或盒色与计划不一致")
    check_station(result["can_transport"], result["cameras"])
    hold = result.get("hold") or {}
    if hold.get("confirmed") is not True or hold.get("sent") is not True:
        raise ValueError("未确认原位保持，禁止交接")
    events = result.get("events") or {}
    if not (isinstance(events.get("held"), int) and isinstance(events.get("p5"), int)
            and 0 <= events["held"] <= events["p5"]):
        raise ValueError("缺少持盒或 P5 到位事件")
    trigger = result.get("p5_at_trigger") or {}
    distance = trigger.get("position_error_mm")
    radius = result.get("p5_position_radius_mm")
    if not (isinstance(distance, (int, float)) and isinstance(radius, (int, float))
            and 0 <= distance <= radius <= 6.0):
        raise ValueError("缺少有效的 P5 到位误差或超出取盒半径")
    joints = hold.get("feedback_rad", [])
    if len(joints) != 6 or not all(math.isfinite(q) for q in joints):
        raise ValueError("缺少原位保持的关节反馈")
    return dict(trial=trial, request=request, policy=policy, color=result["color"],
                run_id=folder.name, report=str(folder/"result.json"), hold_confirmed=True,
                held_tick=events["held"], p5_tick=events["p5"], trigger_mm=distance,
                held_joints_rad=joints)
