#!/usr/bin/env python3
"""Export one frozen detection as numbered native images and a note-ready overview."""

import argparse
from hashlib import sha256
import html
import importlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size, index=2)


def signed_heat(values):
    amount = np.clip(abs(values) / 12., 0, 1)[..., None]
    blue, red = np.array([215, 100, 45]), np.array([45, 55, 220])  # BGR
    target = np.where((values >= 0)[..., None], red, blue)
    return np.rint(245 * (1 - amount) + target * amount).astype(np.uint8)


def magnitude_heat(values):
    pixels = np.rint(np.clip(values / 12., 0, 1) * 255).astype(np.uint8)
    return cv2.applyColorMap(pixels, cv2.COLORMAP_INFERNO)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="Frozen single-best experiment root")
    parser.add_argument("--sample", required=True, help="Exact sample ID")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        source = Path(__file__).resolve().parents[1] / "src"
        if (source / "wrist_tube_sorter/recording/paths.py").is_file():
            sys.path.insert(0, str(source))
            from wrist_tube_sorter.recording.paths import output_directory
            args.output = output_directory("tests", "slot_steps")
        else:
            from datetime import datetime
            args.output = args.dataset / "experiments" / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_slot_steps")

    dataset, run, output = (p.resolve() for p in (args.dataset, args.run, args.output))
    metadata = json.loads((dataset / "dataset.json").read_text())
    entry = next(s for s in metadata["samples"] if s["sample_id"] == args.sample)
    sample_path = dataset / entry["record"]["path"]
    assert sha256(sample_path.read_bytes()).hexdigest() == entry["record"]["sha256"]
    sample = json.loads(sample_path.read_text())
    image_path = dataset / sample["image"]["path"]
    image_bytes = image_path.read_bytes()
    assert sha256(image_bytes).hexdigest() == sample["image"]["sha256"]
    report = json.loads((run / "summary.json").read_text())
    assert report["selection_strategy"] == "best_valid_line_per_side"
    for name, digest in report["software_hashes"].items():
        assert sha256((run / name).read_bytes()).hexdigest() == digest
    sys.path.insert(0, str(run / "code"))
    global_module = importlib.import_module("global_slot_experiment.slot_global_sides")
    boundary = importlib.import_module("global_slot_experiment.slot_boundary")
    pipeline = importlib.import_module("global_slot_experiment.slot_detection")
    result_path = run / args.sample / "global_sides.json"
    result = json.loads(result_path.read_text())
    image = cv2.imread(str(image_path))
    context = sample["experiment_context"]
    options = boundary.BoundaryOptions(**result["options"])
    processing = pipeline.PreprocessingOptions(**result["preprocessing"])
    h = np.array(context["image_to_rectified"])
    inverse = np.linalg.inv(h)
    replay, stages = global_module.extract_global_side_intersections(
        image, h, lower_anchor_rectified=context["lower_anchor_rectified"],
        clear_width_pitch=context["clear_width_pitch"], options=options, preprocessing=processing)
    for key, value in json.loads(json.dumps(replay)).items():
        assert result[key] == value, key
    _, local_rgb, _, local_smooth, local_gx, local_gy, _ = boundary._prepare_patch(
        image, h, context["lower_anchor_rectified"], context["clear_width_pitch"], options,
        content_mask=False, signal_transform=lambda p: pipeline.processed_signal(p, processing))

    def preprocessing(rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=processing.clahe_clip_limit,
                               tileGridSize=tuple(processing.clahe_tile_grid)).apply(gray)
        sharp = pipeline.processed_signal(rgb, processing)
        smooth = cv2.GaussianBlur(sharp.astype(np.float32), (5, 5), .8)
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) / 8
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) / 8
        return gray, clahe, sharp, smooth, gx, gy

    lg, lc, ls, lm, lx, ly = preprocessing(local_rgb)
    np.testing.assert_array_equal(lm, local_smooth)
    np.testing.assert_array_equal(lx, local_gx)
    np.testing.assert_array_equal(ly, local_gy)
    gg, gc, gs, gm, gx, gy = preprocessing(stages["global_rgb"])
    np.testing.assert_array_equal(gs, stages["global_signal"])
    lower_signal = np.maximum(-ly, 0)
    lower_signal[abs(lx) > abs(ly) * .7] = 0
    vertical = abs(gx)
    vertical[abs(gy) > abs(gx) * .7] = 0
    np.testing.assert_array_equal(vertical, stages["vertical_gradient"])
    bottom = result["lines_rectified"]["lower"]
    x = np.array([context["lower_anchor_rectified"][0] - 60,
                  context["lower_anchor_rectified"][0] + 60])
    y = bottom["intercept"] + bottom["slope"] * (x - bottom["origin"])
    lower_ends = np.rint(boundary._map(np.c_[x, y], inverse)).astype(int)

    def lower_on(pixels):
        out = pixels.copy()
        cv2.line(out, tuple(lower_ends[0]), tuple(lower_ends[1]), (255, 100, 0), 1, cv2.LINE_AA)
        return out

    lower_support = lower_on(image)
    for point in np.rint(boundary._map(bottom["support_independent_dependent"], inverse)).astype(int):
        cv2.circle(lower_support, tuple(point), 1, (0, 255, 0), -1)
    raw_candidates, raw_inliers, raw_lines = image.copy(), image.copy(), image.copy()
    for index, name in enumerate(("left", "right")):
        side = result["global_sides"][name]
        colour = (255, 255, 0) if index == 0 else (255, 0, 255)
        for points, target in ((side["observation_points_rectified"], raw_candidates),
                               (side["line"]["support_points_rectified"], raw_inliers)):
            for point in np.rint(boundary._map(points, inverse)).astype(int):
                cv2.circle(target, tuple(point), 1, colour, -1)
        line = side["line"]
        ys = np.array([result["atlas_y_offset"], result["atlas_y_offset"] + result["atlas_size_wh"][1] - 1])
        xs = line["intercept"] + line["slope"] * (ys - line["origin"])
        ends = np.rint(boundary._map(np.c_[xs, ys], inverse)).astype(int)
        cv2.line(raw_lines, tuple(ends[0]), tuple(ends[1]), colour, 1, cv2.LINE_AA)
    combined = lower_on(raw_lines)
    intersections = combined.copy()
    endpoints = np.rint(result["diagnostic_endpoints_uv"]).astype(int)
    cv2.line(intersections, tuple(endpoints[0]), tuple(endpoints[1]), (0, 255, 255), 2, cv2.LINE_AA)
    for point in endpoints:
        cv2.circle(intersections, tuple(point), 4, (0, 255, 255), 1, cv2.LINE_AA)
    final = intersections.copy()
    u, v = result["diagnostic_midpoint_uv"]
    cv2.drawMarker(final, (round(u), round(v)), (0, 255, 0), cv2.MARKER_CROSS, 17, 2)
    cv2.putText(final, f"M ({u:.2f}, {v:.2f})", (min(round(u) + 12, 460), round(v) + 23),
                cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(final, f"M ({u:.2f}, {v:.2f})", (min(round(u) + 12, 460), round(v) + 23),
                cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 255, 0), 1, cv2.LINE_AA)
    images = [
        ("original_rgb", "原始 RGB", "640×480；同一原图分别供两个支路使用", image),
        ("local_rectified_rgb", "局部校正 RGB", "下边界支路；4×4 节距，320×320", local_rgb),
        ("local_gray", "局部 Gray", "RGB → 单通道灰度", lg),
        ("local_clahe", "局部 CLAHE", "clip=1.5；tiles=4×4", lc),
        ("local_unsharp", "局部锐化", "反差锐化：a=0.5，σ=1", ls),
        ("local_smooth", "局部高斯平滑", "5×5，σ=0.8；实际检测输入", np.rint(lm).astype(np.uint8)),
        ("local_gx", "局部 Gx", "左右亮度梯度；蓝负红正，显示±12", signed_heat(lx)),
        ("local_gy", "局部 Gy", "上下亮度梯度；蓝负红正，显示±12", signed_heat(ly)),
        ("lower_edge_signal", "下边界边缘证据", "−Gy＋方向筛选；热图显示0～12", magnitude_heat(lower_signal)),
        ("lower_fit_and_inliers", "下边界拟合及内点", "蓝线＝拟合下边界；绿点＝拟合内点", lower_support),
        ("global_rectified_rgb", "全高度校正 RGB", "由01原图另起支路；保留完整可见高度", stages["global_rgb"]),
        ("global_gray", "全局 Gray", "全局侧边支路：RGB → 灰度", gg),
        ("global_clahe", "全局 CLAHE", "clip=1.5；tiles=4×4", gc),
        ("global_unsharp", "全局锐化", "反差锐化：a=0.5，σ=1", gs),
        ("global_smooth", "全局高斯平滑", "5×5，σ=0.8；实际检测输入", np.rint(gm).astype(np.uint8)),
        ("global_gx", "全局 Gx", "左右亮度梯度；蓝负红正，显示±12", signed_heat(gx)),
        ("global_gy", "全局 Gy", "上下亮度梯度；蓝负红正，显示±12", signed_heat(gy)),
        ("vertical_edge_signal", "侧边边缘证据", "|Gx|＋方向筛选；热图显示0～12", magnitude_heat(vertical)),
        ("global_edge_points", "左右列带的候选边缘点", "逐行提取梯度峰；此时尚未拟合直线", raw_candidates),
        ("global_fit_inliers", "最优直线的拟合内点", "每行最多一个内点；允许中间遮挡断开", raw_inliers),
        ("global_best_lines", "每侧一条最优直线", "青＝左线；品红＝右线；无多组合判定", raw_lines),
        ("lower_line", "下边界检测结果", "与全局侧边共用同一原图坐标系", lower_on(image)),
        ("combined_lines", "左右侧边与下边界汇合", "两条侧线分别与同一下边界求交", combined),
        ("intersections", "两个唯一交点", "黄色圆圈＝交点；黄段＝截取的下边界", intersections),
        ("midpoint", "下边界中点", f"校正平面取中点 → 原图 ({u:.2f}, {v:.2f})", final),
    ]
    output.mkdir(parents=True, exist_ok=False)
    steps = output / "steps"
    steps.mkdir()
    records = []
    for index, (name, title, note, pixels) in enumerate(images, 1):
        path = steps / f"{index:02d}_{name}.png"
        if index == 1:
            shutil.copyfile(image_path, path)
        elif not cv2.imwrite(str(path), pixels):
            raise OSError(path)
        records.append({"step": index, "title": title, "description": note,
                        "path": str(path.relative_to(output)), "width": pixels.shape[1],
                        "height": pixels.shape[0], "sha256": sha256(path.read_bytes()).hexdigest()})
    shutil.copyfile(steps / "25_midpoint.png", output / "final_full_frame.png")
    shutil.copyfile(result_path, output / "detection.json")
    shutil.copyfile(sample_path, output / "sample_context.json")
    shutil.copyfile(__file__, output / "export_slot_steps.py")
    np.savez_compressed(output / "numeric_stages.npz", local_detector_input=lm, local_gx=lx,
                        local_gy=ly, lower_signal=lower_signal, global_detector_input=gm,
                        global_gx=gx, global_gy=gy, vertical_signal=vertical)

    # Five columns retain an entire native image per card, with aspect ratio preserved.
    card_w, image_h, card_h, gap, margin = 640, 430, 536, 16, 28
    width = margin * 2 + 5 * card_w + 4 * gap
    strips = {0: "01—10｜下边界支路：原图 → 局部预处理 → 梯度 → 下边界拟合",
              2: "11—20｜全局侧边支路：由同一原图另起 → 全高度预处理 → 边缘点 → 内点",
              4: "21—25｜两支路汇合：每侧一条最优线 ＋ 下边界 → 交点 → 中点"}
    height = 190 + 5 * card_h + 4 * gap + 3 * 60 + 98
    board = Image.new("RGB", (width, height), "#edf1f5")
    draw = ImageDraw.Draw(board)
    draw.text((margin, 22), "E5｜单次数据的完整检测步骤", font=font(46, True), fill="#142c42")
    draw.text((margin, 88), f"样本：{args.sample}   ·   单侧最优直线   ·   无内容 MASK", font=font(25), fill="#40566b")
    draw.text((margin, 132), "01 同时供两支路使用；各图保持原始宽高比。梯度热图仅作显示映射，浮点数组另存。", font=font(23), fill="#40566b")
    y = 190
    for row in range(5):
        if row in strips:
            draw.rounded_rectangle((margin, y, width - margin, y + 46), radius=8, fill="#193e60")
            draw.text((margin + 15, y + 6), strips[row], font=font(25, True), fill="white")
            y += 60
        for col in range(5):
            index = row * 5 + col
            x = margin + col * (card_w + gap)
            draw.rounded_rectangle((x, y, x + card_w, y + card_h), radius=10, fill="white")
            draw.text((x + 14, y + 10), f"{index+1:02d}  {images[index][1]}", font=font(25, True), fill="#17344f")
            draw.text((x + 14, y + 52), images[index][2], font=font(19), fill="#516274")
            pixels = images[index][3]
            rgb = cv2.cvtColor(pixels, cv2.COLOR_GRAY2RGB if pixels.ndim == 2 else cv2.COLOR_BGR2RGB)
            tile = Image.fromarray(rgb)
            tile.thumbnail((card_w - 24, image_h), getattr(Image, "Resampling", Image).LANCZOS)
            board.paste(tile, (x + (card_w - tile.width) // 2,
                              y + 91 + (image_h - tile.height) // 2))
        y += card_h + (gap if row < 4 else 0)
    draw.text((margin, y + 14), "颜色：青＝左侧线  品红＝右侧线  蓝＝下边界  黄＝交点/截取段  绿十字＝中点", font=font(24), fill="#17344f")
    draw.text((margin, y + 52), "说明：长直线跨越遮挡处属于外推；当前为离线特征检测结果，未独立确认物理口沿或定位准确率。", font=font(22), fill="#516274")
    board.save(output / "E5_pipeline_overview.png", dpi=(200, 200))
    manifest = {"kind": "note_reference_single_slot_steps", "sample_id": args.sample,
                "source_image": {"path": str(image_path), "sha256": sample["image"]["sha256"]},
                "source_detection": {"path": str(result_path), "sha256": sha256(result_path.read_bytes()).hexdigest()},
                "frozen_software_hashes": report["software_hashes"], "exact_replay_verified": True,
                "original_source_unchanged": image_path.read_bytes() == image_bytes,
                "content_mask": False, "motion_commands_sent": False, "steps": records,
                "overview_size_wh": list(board.size), "midpoint_raw_uv": [u, v]}
    write_json(output / "manifest.json", manifest)
    body = ('<!doctype html><meta charset="utf-8"><title>E5 检测步骤参考图</title>'
            '<style>body{font:16px sans-serif;max-width:1400px;margin:24px auto;line-height:1.6}'
            'img{max-width:100%;height:auto}li{margin:14px 0}</style>'
            '<h1>E5：单次数据步骤参考图</h1><p><a href="E5_pipeline_overview.png">完整高清总图</a> · '
            '<a href="final_full_frame.png">最终整图640×480</a> · <a href="E5_steps_bundle.zip">全部步骤打包下载</a></p>'
            '<p>01—10为下边界支路，11—20为全局侧边支路，21—25为结果汇合；两支路都来自01原图。'
            '各独立PNG保留真实处理尺寸，未为了排版拉伸。Gx/Gy和梯度图经过显示映射，浮点结果在numeric_stages.npz中。</p>'
            '<a href="E5_pipeline_overview.png"><img src="E5_pipeline_overview.png"></a><ol>'
            + ''.join(f'<li><a href="{r["path"]}">{r["step"]:02d} {html.escape(r["title"])}</a>：'
                      f'{html.escape(r["description"])}（{r["width"]}×{r["height"]}）</li>' for r in records)
            + '</ol>')
    (output / "index.html").write_text(body)
    with zipfile.ZipFile(output / "E5_steps_bundle.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output.rglob("*")):
            if path.is_file() and path.suffix != ".zip":
                archive.write(path, path.relative_to(output))
    print(json.dumps({"output": str(output), "steps": len(records), "overview_size_wh": board.size,
                      "exact_replay_verified": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
