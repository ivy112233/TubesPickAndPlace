"""Offline checks read only saved data. No station startup or SDK calls."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .policy import Pair, ROOT, REFERENCE, station_rgb
from .servo import clip_step


def verify_predictions() -> dict:
    checks = []
    for name, ref in REFERENCE["examples"].items():
        actor = Pair(ref["seed"])
        with np.load(ROOT / name) as d:
            wrist, side, stages = d["w"], d["b"], d["ij"]
        outputs = []
        for _ in range(2):
            actor.reset()
            raw, applied = [], []
            for (part, k), w, b in zip(stages, wrist, side, strict=True):
                if part != actor.part:
                    actor.handoff()
                value = actor.step(w, b)
                raw.append(value)
                applied.append(clip_step(3*part+k, value))
            outputs.append(np.asarray(raw))
        np.testing.assert_array_equal(*outputs)
        np.testing.assert_allclose(outputs[0], ref["raw"], rtol=0, atol=REFERENCE["limit_mm"])
        if "action" in ref:
            np.testing.assert_allclose(applied, ref["action"], rtol=0, atol=REFERENCE["limit_mm"])
        checks.append(dict(name=name, seed=actor.seed, steps=len(raw),
                           original_outcome=ref.get("outcome"),
                           max_error_mm=float(np.max(np.abs(outputs[0] - ref["raw"])))))
    return dict(checks=checks, decisions=sum(t["steps"] for t in checks),
                max_error_mm=max(t["max_error_mm"] for t in checks))


def rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def record_frames(record: Path, seed: int) -> list:
    """Inspect chronological source and dest close-ups, not synthetic full orders."""
    pair = Pair(seed)
    result = []
    last_pose = None
    with (record / "live.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["kind"] == "command":
                last_pose = event["measured_pose"]
            if event["kind"] != "rgb":
                continue
            label = event["label"]
            if not label.startswith(("source_", "dest_")):
                continue
            stage = int(label.startswith("dest_"))
            if stage != pair.part:
                pair.handoff()
            w = cv2.imread(str(record / f"{label}_wrist.png"))
            s = rgb(record / f"{label}_side.png")
            raw = pair.step(*station_rgb(w, s))
            result.append(dict(label=label, part=stage, source_rgb=event, raw_mm=raw,
                               last_feedback_m_rad=last_pose, template_scores=pair.match))
    if not result:
        raise ValueError("存档没有源孔或目标孔双路近景")
    return result


def archived_survey(folder: Path, pair: tuple[str, str], out: Path):
    from ppo.calibration.settings import GRID
    from ppo.pick_survey import PickSurvey
    from ppo.policy_io import Reading, ga

    obs = folder / "observation"
    side = GRID["side"]
    camera = dict(serial=side["serial"], matrix=side["K"], distortion=side["distortion"],
                  width=side["size"][0], height=side["size"][1])
    survey = PickSurvey(pair, ga.read(obs / "camera_intrinsics.json"), camera)
    survey.station = survey.inventory_only = survey.allow_center_refit = True
    out.mkdir()
    survey.register(rgb(obs / "wrist_original.png"), rgb(folder / "survey_side_original.png"),
                    ga.read(obs / "frame.json")["T_base_flange"], out)
    start = ga.read(folder / "start.json")
    return survey, Reading(np.asarray(start["tcp"]), np.asarray(start["q"]), start["width_m"], 0.)


def check(out: Path, args) -> dict:
    from ppo import live
    from ppo.policy_io import ga
    from .preview import locate, nominal_path

    prediction = verify_predictions()
    print(f"复算 {prediction['decisions']} 帧，最大误差 {prediction['max_error_mm']:.9g} mm")
    result = dict(status="offline_passed", hardware_operated=False, predictions=prediction)
    if args.record:
        frames = record_frames(args.record, args.seed)
        original = ga.read(args.record / "operator.json")["pair"]
        ga.save(out / "rgb.json", dict(record=str(args.record), pair=original, seed=args.seed, frames=frames))
        result["record_pair"] = original
        result["record_frames"] = [sum(f["part"] == i for f in frames) for i in (0, 1)]
        result["zero_template_frames"] = [
            sum(f["part"] == i and not np.any(f["template_scores"]) for f in frames) for i in (0, 1)]
        print("旧程序实拍", original, "抓取、放置近景各", result["record_frames"],
              "组，腕部模板得分全零各", result["zero_template_frames"], "组。仅作图像诊断。")
    if args.survey:
        cfg, _, profile = live.settings()
        survey, start = archived_survey(args.survey, args.pair, out / "survey")
        ga.verify_start(cfg, start.pose, start.q, start.width)
        reg, profile = locate(survey, args.pair, profile, start)
        plan = nominal_path(cfg, reg, profile, start)
        ga.save(out / "nominal.json", plan)
        result["nominal"] = plan["motion"]
        print("存档观测下标称路径检查完成", args.pair, "无硬件动作")
    return result
