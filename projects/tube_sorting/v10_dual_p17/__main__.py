"""Station file analysis only. None of these commands opens a camera or an arm."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import cv2
import torch
from ppo.policy_io import ga

from .archive import inspect_survey, read_start, read_survey
from .policy import PROFILE, Policy, slots


def parse(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V10.2 仅限文件推理、回放与静态路径预检")
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("check", help="验证并加载六份权重和工位配置")
    for name, desc in (
        ("survey", "按孔号查询归档原图"),
        ("plan", "只做离线路径和净空检查"),
        ("replay", "按 V5 或 V10 存档时序回放"),
        ("press", "复算旧 PPO 松爪和上撤事件"),
    ):
        cmd = commands.add_parser(name, help=desc)
        if name in ("survey", "plan"):
            cmd.add_argument("source", type=str.upper)
            cmd.add_argument("destination", type=str.upper)
        cmd.add_argument("--record", type=Path, required=True)
    return parser.parse_args(argv)


def evaluate(args) -> dict:
    if args.mode == "press":
        from .press import assess

        return assess(args.record)
    policy = Policy()
    if args.mode == "replay":
        from .replay import replay

        return replay(args.record, policy)
    if args.mode == "survey":
        return inspect_survey(args.record, slots(args.source, args.destination), policy)
    from ppo import live

    from .bridge import Handoff

    cfg, _, profile = live.settings()
    if args.mode == "check":
        from .fingerprint import identity

        return {
            "kind": "offline_assets",
            "profile": PROFILE["profile"],
            "models": policy.hashes,
            "source": identity(),
            "reference_close_z_m": profile["reference_close_z_m"],
            "release_z_m": profile["release_z_m"],
            "hardware_operated": False,
        }
    pair = slots(args.source, args.destination)
    survey = read_survey(args.record, pair, policy)
    start = read_start(args.record)
    handoff = Handoff.prepare(cfg, survey, start, profile)
    return handoff.preview


def main(argv=None) -> None:
    args = parse(argv)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    data = evaluate(args)
    parent = Path("experiments/ppo/v10_dual_p17")
    here = parent / (datetime.now().strftime("%Y%m%d_%H%M%S_%f_") + args.mode)
    here.mkdir(parents=True)
    path = here / "result.json"
    ga.save(path, data)
    print("V10.2 离线记录", path, flush=True)
    if args.mode == "check":
        print(f"已载入 {len(data['models'])} 份模型。设备未打开。")
    elif args.mode == "survey":
        print(data["pair"], "占用分数", data["logits"], "有管到空孔", data["ready_for_planning"])
    elif args.mode == "plan":
        print(data["pair"], "仅完成名义几何与运动学预检。未验证物理落座。")
    elif args.mode == "replay":
        print(data["pair"], "抓取与放置帧数", data["counts"], "固定历史。无闭环结果。")
        if data["uncommitted_images"]:
            print("仅保存图像，未形成有效决策", data["uncommitted_images"], data["source_error"])
        elif data["source_error"]:
            print("原单停止原因", data["source_error"], "原单反馈", data["source_io"])
        for view in data["axis_checks"]:
            print(f"原单高位复测 {view['label']} · 停稳残差 {view['error_mm']:.3f} / 0.340 mm")
        if data["auto_place"]["authorized"]:
            print("原单自动放置已授权，停稳复核记录", data["auto_place"]["recheck"])
        if data["alignment_wait_stop"]:
            print("原单视觉对准已通过，人工确认前静止复核中止。未浅插、未松爪、未按压。")
        if data["stopped_high"]:
            print("原单停止在高位。未浅插，未触发低力复核，未续插、松爪或按压。")
        if data["insertion"]:
            print("原单浅插记录，回放不推定恢复", data["insertion"])
        first = data["first_review"]
        if first:
            print(
                f"P17 首次停稳 {first['parent']} · 固定像素 {first['fixed_mm']:.3f} mm，"
                f"高度校正 {first['calibrated_mm']:.3f} mm，原位新图 {first['fresh_count']}/2 组"
            )
            if not first["recorded"]:
                print("该姿态缺少原位复拍，不能推定抓取。后续帧只属于历史路径。")
        corrected = data["correction_review"]
        if corrected:
            print(
                f"P17 末段微调复检 {corrected['parent']} · 固定参考 {corrected['fixed_mm']:.6f} mm，"
                f"高度校正 {corrected['calibrated_mm']:.6f} mm，原位新图 {corrected['fresh_count']}/2 组"
            )
            if not corrected["recorded"]:
                print("缺少微调后原位复拍，不能推定抓取。微调前后两帧不能代替复拍。")
        pair = data["paired_capture"]
        if pair is not None:
            print("历史双帧复核", "通过" if pair["confirmed"] else "未通过", pair["matches"])
            print("仅回放。未连接设备，未发闭爪指令。")
        if data["still_review"]:
            review = data["still_review"]
            print("最终姿态复拍", len(data["still_frames"]), "/ 2", review["reason"])
            if review.get("method") == "same_plane_d415":
                print("同平面双指复核 · D415 持管参照，旧投影最大差 (mm)", review["prior_closest"]["worst_mm"])
            if local := review.get("same_plane_closest"):
                print("同平面双指复核未通过，最接近的共同参照", local)
            for m in review["matches"]:
                (a, b), (c, d) = m["left_right_mm"]
                print(f"共同参照 {m['reference']} · 左右指 (mm) {a:.6f} / {b:.6f} 和 {c:.6f} / {d:.6f}")
            if near := review.get("closest"):
                print("最接近的共同参照，仅供排查", near)
            print("以上仅为存档图像复算，未执行闭爪或提离。")
    else:
        print("原记录的按压阶段", data["phases"], "落座已确认", data["seating_verified"])


if __name__ == "__main__":
    main()
