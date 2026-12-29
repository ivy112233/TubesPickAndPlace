"""Offline D455 pick stop-box feasibility. Zero policy changes, no device inputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common.diagnostics import configure_logging
from ..prepare import SOURCES, manifest, sha256

EDGES = ("x0", "y0", "x1_exclusive", "y1_exclusive")
METHODS = {"fixed_edge": "固定外缘", "affine": "初始中心线性拟合"}


def rectangles(boxes):
    a = np.asarray(boxes, dtype=float)
    if (a.ndim != 2 or a.shape[1] != 4 or not np.isfinite(a).all() or (a < 0).any()
            or (a[:, 2:] > [640, 480]).any() or (a[:, 2:] <= a[:, :2]).any()):
        raise ValueError("Invalid D455 rectangle")
    return a


def center(a):
    return (a[:, 2:] + a[:, :2]) / 2


def proxy(path):
    """Reference only. This tracker uses a future view after withdrawal."""
    with path.open() as stream:
        boxes = [[int(r[k]) for k in EDGES] for r in csv.DictReader(stream)
                 if r["mode"] == "table_edge"]
    if not boxes:
        raise ValueError(f"Missing reference in {path}")
    return np.median(rectangles(boxes), axis=0)


def fit(initial, target):
    x, y = rectangles(initial), rectangles(target)
    design = np.c_[np.ones(len(x)), center(x)]
    coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != 3:
        raise ValueError("Initial positions must span the table")
    w, h = np.median(y[:, 2:] - y[:, :2], axis=0)
    return dict(x1=float(np.median(y[:, 2])), width=float(w), height=float(h),
                shift_v=float(np.median(center(y)[:, 1] - center(x)[:, 1])),
                coefficients=coef.tolist())


def predict(initial, params):
    """Both mappings take only a box visible before the pick starts."""
    uv = center(rectangles(initial))
    v = uv[:, 1] + params["shift_v"]
    x = np.full(len(v), params["x1"])
    fixed = np.c_[x-params["width"], v-params["height"]/2, x, v+params["height"]/2]
    affine = np.c_[np.ones(len(uv)), uv] @ np.asarray(params["coefficients"])
    return {"fixed_edge": rectangles(fixed), "affine": rectangles(affine)}


def evaluate(root, rows, held):
    # Trials 1-5 used another planned push endpoint, 10 mm farther outward.
    group = {r["trial"]: r for r in rows if 6 <= r["trial"] <= 50}
    train = sorted(set(group) - set(held))
    if (len(train) != 40 or held != [6, 11, 27, 30, 36] or
            any(r["source_size"] != [640, 480] or r["push_end_y_mm"] != 415.787
                or (r["split"] == "train") != (t in train) for t, r in group.items())):
        raise ValueError("Unexpected acquisition regime or split")
    hashes = {}

    def targets(ids):
        result = []
        for t in ids:
            path = root / "tracked_d455" / f"trial_{t:02d}.csv"
            hashes[t] = sha256(path)
            result.append(proxy(path))
        return rectangles(result)

    params = fit([group[t]["first_seen"] for t in train], targets(train))
    initial = [group[t]["first_seen"] for t in held]
    predictions = predict(initial, params)
    truth = targets(held)  # validation references are read only after prediction
    records, scores = [], {}
    for method, boxes in predictions.items():
        residuals = center(boxes) - center(truth)
        right = boxes[:, 2] - truth[:, 2]
        scores[method] = dict(center_mae_px=abs(residuals).mean(0).tolist(),
                              mean_distance_px=float(np.linalg.norm(residuals, axis=1).mean()),
                              right_mae_px=float(abs(right).mean()), right_max_px=float(abs(right).max()))
        for i, t in enumerate(held):
            record = dict(trial=t, method=method, error_u_px=residuals[i, 0],
                          error_v_px=residuals[i, 1], error_right_px=right[i])
            for name, box in (("first", initial[i]), ("predicted", boxes[i]), ("proxy", truth[i])):
                record.update({f"{name}_{k}": val for k, val in zip(EDGES, box)})
            records.append(record)
    summary = dict(train_trials=train, validation_trials=held, excluded_trials=list(range(1, 6)),
                   observed_input="first_seen on first D455 frame",
                   offline_proxy="median xyxy of table_edge rows after reverse push",
                   convention="640x480 pixels, exclusive upper bounds, unrounded predictions",
                   fit=params, validation=scores, audit_sha256=SOURCES["pick"][2],
                   csv_sha256=hashes, code_sha256=sha256(Path(__file__)))
    return summary, records


def markdown(summary, records):
    f = summary["fit"]
    lines = [
        "# 取盒反推的停止框可以从哪里来", "",
        "在这台固定 D455 的同一视角下，仅用启动前看到的盒子就能给出候选目标框。"
        "现有取盒绿框代表初始盒位，保留其语义。候选停止框与当前实测盒框应分别表示。"
        "本检查独立于 E3 训练，未改动模型或设备。", "",
        "## 启动时生成一次", "",
        "1. 在未画框的 D455 图像中找出唯一稳定的盒子，取初始中心 (u, v)。本轮离线用首帧检测 first_seen 近似初始锁定结果。",
        f"2. 固定外缘法取预先拟合的右边界 u = {f['x1']:.1f} px，中心纵坐标取 v {f['shift_v']:+.1f} px，"
        f"框宽 {f['width']:.1f} px、高 {f['height']:.1f} px。这个右边界是成功示范的期望盒外缘，不能当作桌沿像素或通用物理限值。",
        "3. 另一方案用 [1, u, v] 乘以 summary.json 中的 3×4 系数矩阵，输出四条框边。"
        "两种方案均在动作开始前固定目标。后续跟踪实际可见的盒外缘，与固定目标计算有方向的偏差。"
        "若给策略新增输入，需在训练与部署中采用同一生成方法。", "",
        "## 五条原留出轨迹的像素误差", "",
        "统一采用计划反推终点 Y 为 415.787 mm 的第 6–50 条，排除计划值相差 10 mm 的第 1–5 条。"
        "仅在其中 40 条训练示范上拟合，另 5 条按轨迹等权评估。框为 640×480 原图的半开边界，保留浮点值。", "",
        "| 方法 | 中心水平 MAE | 中心垂直 MAE | 中心平均距离 | 右边界 MAE | 右边界最大绝对误差 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in METHODS.items():
        s = summary["validation"][key]
        u, v = s["center_mae_px"]
        lines.append(f"| {label} | {u:.2f} | {v:.2f} | {s['mean_distance_px']:.2f} | "
                     f"{s['right_mae_px']:.2f} | {s['right_max_px']:.2f} |")
    lines += ["", "逐条误差为预测减伪标签，正数表示向右或向下，单位 px。", "",
              "| 试次 | 方法 | 中心 Δu | 中心 Δv | 右边界 Δu |", "|---:|---|---:|---:|---:|"]
    for r in records:
        lines.append(f"| {r['trial']:02d} | {METHODS[r['method']]} | {r['error_u_px']:+.2f} | "
                     f"{r['error_v_px']:+.2f} | {r['error_right_px']:+.2f} |")
    lines += [
        "", "## 解释边界", "",
        "参考框取 tracked_d455 中 table_edge 行各坐标的中位数。原跟踪程序借用了撤手后 open_for_grasp 时刻的画面，"
        "并做居中滤波，这些行可能重复同一个框。它们仅用作离线监督和参考，不能作为实时观测。"
        "未测得接触瞬间的真实盒位，也无法证明闭环停推、外伸量或抓取成功率。", "",
        "本机视角、桌边或盒型变化时，需要重新标定或复核。若要按物理外伸量定义停止框，可在基座系确定桌沿和期望外伸，"
        "结合初始沿桌边位置、盒尺寸及方向，把目标盒盖四角投影到 D455。应考虑盒盖与台面的高度差。"
        "观测不足时应显式标记缺测，不从未来帧回填。", "",
        "[逐条原始框与误差](per_trial.csv) · [系数、数据划分与来源校验](summary.json)", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    logger = configure_logging("tube_box_transfer", color=False)
    summary, rows = evaluate(*manifest("pick"))
    payload = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    text = markdown(summary, rows)
    out = args.run / "goal_box"
    out.mkdir(exist_ok=False)
    (out / "summary.json").write_text(payload)
    (out / "README.md").write_text(text)
    with (out / "per_trial.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("D455 反推停止框 | 40 条拟合、5 条留出 | %s", out)


if __name__ == "__main__":
    main()
