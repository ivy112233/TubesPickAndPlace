"""Read-only P5 plan and attempt metadata. No robot commands or camera access."""
import csv
from datetime import datetime
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from .mask import base_flange
from .signals import CAMERAS, FIELDS

PLAN = json.loads(Path(__file__).with_name("p5_plan.json").read_text(encoding="utf-8"))
PLAN_ID = PLAN["source_sha256"]
KEYS = ("trial", "pickup", "color", "weight_class", "side", "p5_setting", "dx_mm", "dy_mm",
        "dz_mm", "axis", "angle_deg", "planned_grasp", "result", "mass_g", "balance",
        "actual_grasp", "record_id", "notes", "first_landing", "push_count", "regrasp_count",
        "return_s", "sync_review", "measured_dx_mm", "measured_dy_mm", "measured_dz_mm",
        "measured_angle_deg", "measured_gap_mm", "box_id", "pickup_version")
TRIALS = {row[0]: dict(zip(KEYS[:12], row, strict=True)) for row in PLAN["rows"]}
if list(TRIALS) != list(range(1, 55)) or len(PLAN["rows"]) != 54:
    raise ValueError("P5 清单序号不完整")
# The GUI follows the run order. Trial IDs and exports retain the workbook order.
CAPTURE_ORDER = (*range(19, 55), *range(1, 19))
CHOICES = {
    "result": ("待复核", "合格", "需补采"),
    "actual_grasp": ("居中", "偏左", "偏右", "夹持偏深", "夹持偏浅", "顺时针偏转", "逆时针偏转",
                     "左偏＋顺时针", "左偏＋逆时针", "右偏＋顺时针", "右偏＋逆时针", "其他", "不确定"),
    "first_landing": ("直接入座", "上沿平稳", "半入座", "承托不稳", "未落盒", "看不清"),
    "sync_review": ("待查", "通过", "缺帧", "时序异常", "缺动作"),
}
PUSH_CHOICES = {
    2: ("前", "后", "左", "右", "其他"), 3: ("边中", "近左角", "近右角", "其他"),
    6: ("平移为主", "偏航为主", "复合偏差", "其他"), 7: ("改善", "无明显变化", "变差", "不确定"),
    8: ("已入座", "重新观察", "换接触点", "恢复", "终止"), 13: ("标定视觉", "人工分档", "其他")
}
EDITABLE = (*KEYS[12:16], *KEYS[17:23], *KEYS[28:])
OUTCOMES = {"合格": "success", "需补采": "failure", "待复核": "pending_review"}

# box_transfer fixture_pick: second taught point + 95 mm Y, +30 +50 mm Z.
# This is the fixture handover, NOT point 5 of the white-table pushing sequence.
P5_XYZ_MM = np.array([511.9397377290573, -19.12163180956908, 216.856])
P5_ROT = Rotation.from_quat([.7071064312740796, -.0007034563491731294,
                             .7071064312740797, .0007034563491731295])
TCP_Z_MM = 132.5  # box_transfer/motion/tool.py, along the local flange Z axis


def new_attempt(number, record_id, handover=None):
    item = dict(TRIALS[number], plan_id=PLAN_ID, record_id=record_id, result="需补采",
                notes="录制中断或未完成对齐", pushes=[])
    if handover is not None and handover.get("kind") == "reset":
        from .reset import validate_handover
        item.update(reset_handover=validate_handover(handover, number, handover["request"]))
    elif handover is not None:
        if (item["pickup"] != "是" or handover["trial"] != number
                or handover["hold_confirmed"] is not True):
            raise ValueError("取盒交接与本次示教不对应")
        item.update(pickup_version=handover["policy"], pickup_handover=handover)
    return item


def deviation(joints):
    """TCP displacement and rotation vector of the change about the fixed base axes."""
    pose = base_flange(joints)
    rotation = Rotation.from_matrix(pose[:3, :3])
    delta = pose[:3, 3] * 1000 + pose[:3, 2] * TCP_Z_MM - P5_XYZ_MM
    return delta, (rotation * P5_ROT.inv()).as_rotvec(degrees=True)


def measure(joints, gap_m):
    delta, rotation_vector = deviation(joints)
    degrees = np.linalg.norm(rotation_vector)
    values = np.r_[delta, degrees, gap_m * 1000]
    if not np.isfinite(values).all():
        raise ValueError("P5 起点实测值无效")
    return dict(zip(KEYS[23:28], values.round(4).tolist()))


def complete_attempt(f, item, outcome):
    """Derive actual TCP from the first aligned sample, never from the planned offsets."""
    if outcome == "interrupted":
        return
    row = f["robot"][0]
    measured = measure([row[k] for k in FIELDS[9:15]], row["gap_m"])
    grid = f["time_ns"]
    gaps = {}
    for key in CAMERAS:
        diff = np.diff(f[key]["frame_number"][:])
        gaps[key] = int(np.maximum(diff - 1, 0).sum())
    item = dict(item, **measured, result="待复核", notes="", frame_gaps=gaps,
                sync_review="缺帧" if any(gaps.values()) else "待查",
                frames=len(grid), recorded_s=round((int(grid[-1])-int(grid[0])) / 1e9, 3),
                measurement="first_aligned_fk", reference_xyz_mm=P5_XYZ_MM.tolist(),
                reference_quat_xyzw=P5_ROT.as_quat().tolist(), tcp_z_mm=TCP_Z_MM)
    f.attrs["collection_trial"] = json.dumps(item, ensure_ascii=False, allow_nan=False)


def read_attempt(f):
    a = json.loads(f.attrs.get("collection_trial", "null"))
    if not a or a.get("plan_id") != PLAN_ID:
        return None
    if (a.get("trial") not in TRIALS or
            any(a[k] != v for k, v in TRIALS[a["trial"]].items())):
        raise ValueError("P5 计划内容与原片不一致")
    # Incomplete writes cannot count as passes.
    status = f.attrs["outcome"]
    if status == "interrupted":
        a["result"] = "需补采"
    elif status == "pending_review":
        a["result"] = "待复核"
    elif OUTCOMES.get(a.get("result")) != status:
        raise ValueError("P5 标记与片段状态不一致")
    return a


def history(root):
    """Rebuild progress from the recording root. Never count demo or unrelated recordings."""
    records = []
    seen = set()
    for path in sorted(Path(root).glob("record_*/raw/*/raw.h5")):
        with h5py.File(path, "r") as f:
            if f.attrs.get("sim", True) or "collection_trial" not in f.attrs:
                continue
            item = read_attempt(f)
        if item:
            if item["record_id"] in seen:
                raise ValueError(f"重复记录 ID　{item['record_id']}")
            seen.add(item["record_id"])
            records.append((path, item))
    return records


def progress(records):
    current = {}
    for path, item in records:
        index = item["trial"]
        if index not in current or current[index][1]["result"] != "合格":
            current[index] = (path, item)
    return current


def suggested(current):
    for i in CAPTURE_ORDER:
        if i not in current or current[i][1]["result"] == "需补采":
            return i
    return None


def counts(current):
    results = [v[1]["result"] for v in current.values()]
    return (f"合格 {results.count('合格')}/54　待复核 {results.count('待复核')}　"
            f"需补采 {results.count('需补采')}　未录 {54-len(current)}")


def describe(t):
    p = f"{t['trial']:02d}　{t['color']}盒 · {t['weight_class']}载 → {t['side']}座"
    if t["pickup"] == "是":
        return p + "　白桌取盒 → P5 停稳，沿用实测，保持自然夹持"
    rot = "不旋转" if t["axis"] == "无" else f"基座 {t['axis']} 轴 {t['angle_deg']:+g}°"
    return (p + f"　空爪复位 · {t['p5_setting']}　ΔXYZ "
            f"({t['dx_mm']:+g}, {t['dy_mm']:+g}, {t['dz_mm']:+g}) mm　{rot}　{t['planned_grasp']}")


def number(value, *, integer=False, signed=False):
    if value is None or value == "":
        return None
    n = float(value)
    if not np.isfinite(n) or (not signed and n < 0) or (integer and not n.is_integer()):
        raise ValueError("请检查数字、正负号及整数栏")
    return int(n) if integer else n


def assessed(item, fields, pushes):
    """Validate operator inputs against the workbook, keeping the plan and measurements immutable."""
    result = dict(item)
    for k in EDITABLE:
        value = fields.get(k)
        if k in CHOICES and value and value not in CHOICES[k]:
            raise ValueError("请选择清单中的选项")
        if k in ("mass_g", "return_s", "push_count", "regrasp_count"):
            value = number(value, integer=k.endswith("_count"))
        result[k] = value
    if item.get("pickup_handover"):
        result["pickup_version"] = item["pickup_handover"]["policy"]
    if item.get("reset_handover"):
        result["pickup_version"] = ""
    if result["result"] not in OUTCOMES:
        raise ValueError("请选择采集结果")
    if result["result"] == "合格":
        if not result["mass_g"] or not result["actual_grasp"]:
            raise ValueError("合格记录需填写总重和手内实测抓姿")
        if item["recorded_s"] < 1:
            raise ValueError("全段不足 1 秒，无法包含退清后的 1 秒静置，请补采")
        if result["sync_review"] != "通过" or any(item["frame_gaps"].values()):
            raise ValueError("同步未通过或相机有跳帧，请待复核或补采")
    result["pushes"] = []
    for i, push in enumerate(pushes, 1):
        if len(push) != len(PLAN["push_columns"])-2:
            raise ValueError("逐推记录列数不正确")
        row = [item["record_id"], i, *push]
        for col, choices in PUSH_CHOICES.items():
            if row[col] and row[col] not in choices:
                raise ValueError("逐推记录选项无效")
        for col in (4, 5, 9, 10, 11, 12):
            row[col] = number(row[col], integer=col in (4, 5), signed=col >= 10)
        start, end = row[4:6]
        if (any(k is not None and not 1 <= k <= item["frames"] for k in (start, end))
                or (start and end and start > end)):
            raise ValueError(f"第 {i} 推帧号须在 1 至 {item['frames']} 内且顺序正确")
        result["pushes"].append(row)
    if pushes and (result["push_count"] is None or result["push_count"] < len(pushes)):
        raise ValueError("推次数不能少于逐推记录数")
    return result


def review(path, fields, pushes):
    """Only pending attempts are editable. Publish success after all metadata is persisted."""
    with h5py.File(path, "r+") as f:
        if f.attrs["outcome"] != "pending_review" or "robot" not in f:
            raise ValueError("仅可登记已对齐的待复核片段")
        item = read_attempt(f)
        if item is None:
            raise ValueError("不是本批 P5 回座片段")
        result = assessed(item, fields, pushes)
        f.attrs["collection_trial"] = json.dumps(result, ensure_ascii=False, allow_nan=False)
        f.flush()
        f.attrs["outcome"] = OUTCOMES[result["result"]]
        return result


def save_tables(root, records):
    """UTF-8 CSV snapshots. All attempts remain recoverable from raw.h5."""
    current = progress(records)
    folder = Path(root) / datetime.now().strftime("P5进度_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)

    def write(name, columns, rows):
        with (folder/name).open("x", encoding="utf-8-sig", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(columns)
            for row in rows:
                out.writerow(["'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                              else v for v in row])

    def cells(item):
        return [item.get(k) for k in KEYS]

    write("采集清单.csv", PLAN["columns"],
          [cells(current[i][1] if i in current else t) for i, t in TRIALS.items()])
    write("全部尝试.csv", [*PLAN["columns"], "原片路径"],
          [cells(t) + [str(p)] for p, t in records])
    write("逐推记录.csv", PLAN["push_columns"], [row for _, t in records for row in t["pushes"]])
    return folder
