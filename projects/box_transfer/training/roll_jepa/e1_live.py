"""Fixed-observation E0/E1 replay of two known failure traces. CPU only."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import cv2
import numpy as np
import torch

from common.diagnostics import configure_logging
from train_placement import normalized_goal_center
from tube_box_transfer.motion.relative_tcp import tcp_poses
from tube_box_transfer.policy.roll_jepa import checkpoint, verify_checkpoint
from .inference import ReplayPolicy
from .inputs import HORIZON, context
from .metrics import _ensemble
from .prepare import PROJECT, sha256


RECORDS = {
    "place": ("place_on_table/20261228_104933_939205_roll-jepa", 1229),
    "pick": ("pick_from_table/20261228_105314_814120_roll-jepa", 2056),
}
PARITY_ATOL = 1e-4  # metres and radians, E0 CPU vs recorded CUDA
ANGLE_RTOL = 1e-3  # follow verify.py for rotvec components


def _image(png, task):
    # The input trace already includes the green box. Mirror live._rgb_inputs.
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (480, 640, 3):
        raise ValueError("Expected a marked global or an unmarked wrist frame at 640x480")
    if task == "place":
        image = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (160, 120),
                      interpolation=cv2.INTER_AREA)


@torch.inference_mode()
def observations(task, model):
    """Stream all PNGs once, keeping only frozen E0 features and small arrays."""
    name, n = RECORDS[task]
    folder = PROJECT / "output" / name
    result = json.loads((folder / "result.json").read_text())
    if (result["policy"] != "roll-jepa" or result["fps"] != 30 or
            result["action_horizon"] != HORIZON or result["ensemble_window_steps"] != HORIZON):
        raise ValueError("Unexpected trace policy or control rate")
    uv = normalized_goal_center(result["goal_xyxy_px"], (640, 480))
    qpos = np.empty((n, 7), np.float32)
    logged = np.empty((n, HORIZON, 7), np.float32)
    targets = np.empty((n, 8), np.float64)
    digest = hashlib.sha256()
    features, images = [], []
    path = folder / "act_trace.sqlite3"
    sql = """SELECT tick, d455_png, d435_png, qpos_f32, chunk_f32, xyz_quat_width_f64, error
             FROM ticks JOIN tcp_targets USING (tick) ORDER BY tick"""
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        count = 0
        for t, global_png, wrist_png, state, chunk, goal, error in db.execute(sql):
            if t != count or t >= n or error:
                raise ValueError(f"Unexpected {task} tick {t} or error {error}")
            for blob in (global_png, wrist_png, state, chunk, goal):
                digest.update(blob)
            images.extend((_image(global_png, task), _image(wrist_png, task)))
            qpos[t] = np.frombuffer(state, np.float32)
            logged[t] = np.frombuffer(chunk, np.float32).reshape(HORIZON, 7)
            targets[t] = np.frombuffer(goal, np.float64)
            count += 1
            if len(images) == 64 or count == n:
                encoded = model.backbone(torch.from_numpy(np.stack(images)))
                features.append(encoded.view(-1, 2, 20, 256))
                images.clear()
        if count != n:
            raise ValueError(f"Incomplete {task} trace")
    info = dict(record=name, ticks=n, goal_xyxy_px=result["goal_xyxy_px"],
                result_sha256=sha256(folder / "result.json"), replay_blobs_sha256=digest.hexdigest())
    return (torch.cat(features), torch.from_numpy(context(qpos, uv)),
            tcp_poses(qpos[:, :6])[0], logged, targets[:, [0, 1, 2, 7]], info)


def aligned_targets(xyz, chunks):
    """Predictors have distinct anchors. Align absolute targets before averaging."""
    absolute = chunks[:, :, [0, 1, 2, 6]].astype(np.float64)
    absolute[:, :, :3] += xyz[:, None, :]
    return _ensemble(absolute)


def diagnose(task, xyz, chunks):
    """Translate absolute ensemble positions back to offsets from current E0 FK."""
    targets = aligned_targets(xyz, chunks)
    delta = (targets[:, :3] - xyz) * 1000
    first, last = chunks[:, 0, :3].astype(float)*1000, chunks[:, -1, :3].astype(float)*1000

    def window(start, end, axis):
        a, b, c = (x[start:end, axis] for x in (first, last, delta))
        return dict(ticks=[start, end], axis="XYZ"[axis], first_mean_mm=float(a.mean()),
                    last_mean_mm=float(b.mean()), ensemble_mean_mm=float(c.mean()),
                    first_positive=int((a > 0).sum()), ensemble_positive=int((c > 0).sum()))

    if task == "place":
        y = delta[:, 1]
        switch = next((t for t in range(1092, 1168-4) if np.all(y[t:t+5] <= 0)), None)
        return dict(aligned_tick=1092, first_mm=float(first[1092, 1]),
                    last_mm=float(last[1092, 1]), ensemble_mm=float(y[1092]),
                    near_goal=window(1092, 1127, 1),
                    before_mean_mm=float(y[1077:1092].mean()),
                    after_mean_mm=float(y[1092:1107].mean()), first_five_nonpositive=switch)
    if task != "pick":
        raise ValueError(task)
    stalled = window(1633, 2056, 1)
    stalled.update(ensemble_over_1mm=int((delta[1633:2056, 1] > 1).sum()),
                   width_under_70mm=int((targets[1633:2056, 3] < .070).sum()))
    return dict(push_out=window(720, 886, 2), stalled=stalled)


@torch.inference_mode()
def predict(model, features, states):
    chunks = model.from_features(features, states)[0].numpy()
    if not np.isfinite(chunks).all():
        raise ValueError("Non-finite predicted chunk")
    chunks[:, :, 6] = np.clip(chunks[:, :, 6], 0, .090)
    return chunks


def check_baseline(xyz, pred, logged, targets):
    error = np.abs(pred - logged)
    peak = error.max(axis=(0, 1))
    aligned = np.abs(aligned_targets(xyz, pred) - targets).max(axis=0)
    if (not np.all(np.r_[peak[:3], peak[6], aligned] <= PARITY_ATOL) or
            not np.allclose(pred[:, :, 3:6], logged[:, :, 3:6],
                            atol=PARITY_ATOL, rtol=ANGLE_RTOL)):
        raise ValueError(f"E0 CPU trace parity failed: {peak}, {aligned}")
    exceeded = np.any(error[:, :, 3:6] > PARITY_ATOL, axis=(1, 2))
    return dict(chunk_max_abs_m_rad_m=peak.tolist(), ensemble_xyz_width_max_abs_m=aligned.tolist(),
                angle_ticks_above_absolute_only=np.flatnonzero(exceeded).tolist())


def replay(task, run):
    baseline = checkpoint(PROJECT, task)
    verify_checkpoint(baseline, task)
    e0 = ReplayPolicy(baseline, task)
    features, states, xyz, logged, targets, info = observations(task, e0)
    pred = predict(e0, features, states)
    info.update(check_baseline(xyz, pred, logged, targets))
    path = run / task / "full50_42/policy.pt"
    e1 = ReplayPolicy(path, task)
    if (e1.config["e0_sha256"] != sha256(baseline) or
            e1.config["design_sha256"] != sha256(run / "design.json")):
        raise ValueError("E1 does not reference this baseline and study design")
    for model, name in ((e0, "E0"), (e1, "E1")):
        cfg = model.config
        if (cfg.get("experiment", "E0") != name or cfg["variant"] != "full50" or
                cfg["seed"] != 42 or cfg["train_trials"] != list(range(1, 51)) or
                cfg["validation_trials"]):
            raise ValueError(f"Expected {name} full50_42")
    # Shared features are valid only for identical frozen feature extractors.
    candidate = e1.backbone.state_dict()
    for key, value in e0.backbone.state_dict().items():
        if not torch.equal(value, candidate[key]):
            raise ValueError(f"E1 backbone differs at {key}")
    return dict(trace=info, E0_sha256=sha256(baseline), E1_sha256=sha256(path),
                E0=diagnose(task, xyz, pred), E1=diagnose(task, xyz, predict(e1, features, states)))


def markdown(result):
    lines = [
        "# E0 / E1 全量权重在 E0 历史轨迹上的离线诊断",
        "",
        "每个任务各一条已知记录，固定原双图、目标和真实反馈。CPU 重放先逐拍检查 E0 的"
        " 16×7 动作块及集成 XYZ 和开度，位置和开度允许 0.1 mm 绝对误差。"
        "旋转向量按 verify.py 允许 0.1 mrad 加实录分量绝对值的 0.1%，超出纯绝对门限的拍号单列。"
        "各自锚定到实测 TCP，再按部署端 16 拍权重集成。原始首步、第 16 步与集成位移都相对当前实测 TCP，单位 mm。",
        "",
        "拍号从零开始，窗口左闭右开。正 Y 为放盒前推或取盒伸爪，正 Z 为抬高。"
        "相邻拍相关，位移不能累加。取盒停滞片段在盒子翻落和人工复位之后。"
        "结果仅描述同一观测下的指令倾向，无法预测闭环轨迹、落点、实际接触或成功率。",
        "",
        "| E0 记录窗口 | 模型 | 首步均值 | 末步均值 | 集成均值 | 首步正向拍数 | 集成正向拍数 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for task, key, label in (("place", "near_goal", "放盒到位至峰值"),
                             ("pick", "push_out", "取盒反推"),
                             ("pick", "stalled", "取盒停滞")):
        for name in ("E0", "E1"):
            w = result[task][name][key]
            lo, hi = w["ticks"]
            lines.append(f"| {label} {w['axis']} [{lo},{hi}) | {name} | {w['first_mean_mm']:.3f} | "
                         f"{w['last_mean_mm']:.3f} | {w['ensemble_mean_mm']:.3f} | "
                         f"{w['first_positive']}/{hi-lo} | {w['ensemble_positive']}/{hi-lo} |")
    lines.append("")
    for name in ("E0", "E1"):
        p = result["place"][name]
        s = result["pick"][name]["stalled"]
        turn = p["first_five_nonpositive"] or "未出现"
        lines.append(f"- **{name}** 放盒第 1092 拍，首步、第 16 步和集成 ΔY 分别为 "
                     f"{p['first_mm']:.3f}、{p['last_mm']:.3f}、{p['ensemble_mm']:.3f}。"
                     f"[1077,1092) 和 [1092,1107) 集成均值为 {p['before_mean_mm']:.3f} 和 "
                     f"{p['after_mean_mm']:.3f}。[1092,1168) 内首次连续 5 拍集成 ΔY ≤ 0 的起始拍为 {turn}。"
                     f"取盒停滞期间，集成 ΔY > 1 mm 共 {s['ensemble_over_1mm']} 拍，"
                     f"集成开度 < 70 mm 共 {s['width_under_70mm']} 拍。")
    lines.append("")
    for task, label in (("place", "放盒"), ("pick", "取盒")):
        trace = result[task]["trace"]
        peak = np.asarray(trace["chunk_max_abs_m_rad_m"]) * 1000
        aligned = max(trace["ensemble_xyz_width_max_abs_m"]) * 1000
        lines.append(f"- {label} {trace['ticks']} 拍，E0 最大偏差为位置 {peak[:3].max():.5f} mm、"
                     f"旋转分量 {peak[3:6].max():.5f} mrad、开度 {peak[6]:.5f} mm、"
                     f"集成位置与开度 {aligned:.5f} mm。旋转分量超过纯绝对门限的拍号 "
                     f"{trace['angle_ticks_above_absolute_only']}。")
    lines.extend(["", "[原始数值、来源与一致性核验](summary.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    logger = configure_logging("tube_box_transfer", color=False)
    result = dict(parity_atol=PARITY_ATOL, angle_rtol=ANGLE_RTOL,
                  source_sha256=sha256(Path(__file__)))
    for task in RECORDS:
        logger.info("%s | E0/E1 历史轨迹只读回放 | %s", task, args.run)
        result[task] = replay(task, args.run)
    out = args.run / "live"
    out.mkdir(exist_ok=False)
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (out / "README.md").write_text(markdown(result))
    logger.info("两条历史记录 E0 一致性检查已通过，离线诊断已保存到 %s", out)


if __name__ == "__main__":
    main()
