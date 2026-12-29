"""Run the trained model in its CUDA environment on a private parent/child socket."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from multiprocessing.connection import Connection
from pathlib import Path
import sys
import time

import numpy as np
import torch

from tube_box_transfer.policy import roll_jepa
from tube_box_transfer.motion.act_actions import ACTION_SPECS, ACT_REPRESENTATIONS
from train_placement import CAMERAS, SIZE, act_inputs, load_checkpoint, normalized_goal_center, predict

logger = logging.getLogger("tube_box_transfer.placement_inference_worker")
PICK_KINDS = ("pick-act", "pick-v8c", "pick-v8c-xyz")


def load_pick(kind, path):
    """Keep the pick task separate from both placement and single-stage weights."""
    from train_placement import ACT
    from export_picks import STAGES
    from train_pick_v8c import template, SELECTED
    model, stats, ck = load_checkpoint(path)
    spec = dict(task="pick_from_table", prompt="fixed_initial_d455_box", stages=list(STAGES))
    config = dict(ACT)
    required = {"qpos_mean", "qpos_std", "action_mean", "action_std"}
    if kind in ("pick-v8c", "pick-v8c-xyz"):
        config.update(placement_template=template(),
                      visual_phase=dict(cameras=[CAMERAS[0]], grid=[512,4,5], use_actions=True),
                      visual_action=dict(camera=CAMERAS[0], phases=list(SELECTED), axis="y",
                                         goal="D", continuous=True, use_image=False, tcp_y_error=True))
        required.update(("target_mean", "target_std", "push_end_y_coef_mm"))
    if kind == "pick-v8c-xyz":
        from pick_contact import CONTACT
        config.update(contact_xyz=CONTACT)
        required.add("contact_xyz_coef_mm")
        if (stats["contact_xyz_coef_mm"].shape != (3, 3)
                or not torch.equal(model.mean_mm, stats["action_mean"][:3]*1000)
                or not torch.equal(model.std_mm, stats["action_std"][:3]*1000)
                or not torch.isfinite(model.head.reach_mm).all() or model.head.reach_mm.min() <= 0):
            raise ValueError("初触点标定或 XYZ 残差尺度不匹配")
    if (kind not in PICK_KINDS or ck.get("kind") != "act"
            or ck.get("stage_spec") != spec or ck.get("config") != config
            or ck.get("action_representation") != "relative_tcp"
            or ck.get("action_spec") != ACTION_SPECS["relative_tcp"]
            or ck.get("fps") != 30 or ck.get("cameras") != list(CAMERAS)
            or ck.get("input_size_wh") != list(SIZE) or set(stats) != required
            or not all(torch.isfinite(x).all() for x in stats.values())):
        raise ValueError("取盒权重任务、输入或相对 TCP 动作规格不匹配")
    return model, stats


def load_model(kind: str, path: Path, *, joint_goal=None, stage_spec=None):
    model, stats, metadata = load_checkpoint(path)
    if stage_spec is None and "stage_spec" in metadata:
        raise ValueError("单阶段权重需要 FSM 调度，不能单独执行完整放置任务")
    if stage_spec is not None:
        from train_placement import ACT
        config = dict(ACT, push_progress=True) if "progress" in stage_spec else ACT
        keys = {"qpos_mean", "qpos_std", "action_mean", "action_std"}
        if config.get("push_progress"):
            keys.update(("push_progress_mean", "push_progress_std"))
        if metadata.get("stage_spec") != stage_spec or metadata["config"] != config or set(stats) != keys:
            raise ValueError("阶段权重或输入不匹配")
    representation = metadata.get("action_representation", "absolute_joints")
    if representation != ACT_REPRESENTATIONS.get(kind, "absolute_joints"):
        raise ValueError("权重动作表示与策略入口不匹配")
    if representation in ACTION_SPECS and metadata.get("action_spec") != ACTION_SPECS[representation]:
        raise ValueError("ACT 权重的锚点、坐标系或夹爪定义不匹配")
    if kind in ACT_REPRESENTATIONS:
        kind = "act"
    if (metadata["kind"] != kind or metadata["fps"] != 30 or metadata["cameras"] != list(CAMERAS)
            or metadata["input_size_wh"] != list(SIZE)):
        raise ValueError("策略权重或输入规格不匹配")
    if joint_goal is not None:
        config = metadata["config"]
        if (representation != "relative_tcp" or "placement_template" in config
                or bool(config.get("joint_goal")) != joint_goal
                or config.get("goal_center") or config.get("release_x_error") or model.model.num_queries != 50):
            raise ValueError("双模型入口要求联合监督和原版相对末端 ACT，动作块均为 50 拍")
    return model, stats


def load_stages(run, version=1):
    from train_multistage import NAME, STAGES, V2_NAME, V2_STAGES, stage_path, stage_spec
    protocol = json.loads((run/"protocol.json").read_text())
    expected, events = {1: (NAME, STAGES), 2: (V2_NAME, V2_STAGES)}[version]
    if protocol["name"] != expected or protocol["stages"] != {k: list(v) for k, v in events.items()}:
        raise ValueError("多阶段版本或切分边界与推理入口不一致")
    report = json.loads((run/"results.json").read_text())
    hashes = report["checkpoint_sha256"]
    progress = report.get("push_progress", False)
    if progress and (json.loads((run/"push_progress/protocol.json").read_text())["reference"]
                     != json.loads((run/"feedback.json").read_text())["reference"]):
        raise ValueError("推盒目标映射与训练配置不一致")
    stages = {}
    for name in events:
        path = stage_path(run, name, progress)
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"{name} 权重与验证记录不符")
        spec = stage_spec(protocol, name, progress)
        stages[name] = load_model("act-relative", path, stage_spec=spec)
    return stages


def serve_roll_jepa(link, task, path, version="e0"):
    from roll_jepa.inference import ReplayPolicy

    roll_jepa.verify_checkpoint(path, task, version)
    model = ReplayPolicy(path, task, "cuda")
    cfg = model.config
    # E0 predates the experiment field. Later releases record the matched baseline.
    if (cfg.get("experiment", "E0") != version.upper() or cfg["task"] != task or cfg["seed"] != 42
            or (version == "e2" and cfg.get("e0_sha256") != roll_jepa.CHECKSUMS[task])
            or (version == "e3-c" and cfg.get("e2_sha256") != roll_jepa.E2_CHECKSUMS[task])):
        raise ValueError("Roll-JEPA 权重版本、任务或基线不匹配")
    if (cfg["variant"] != "full50" or cfg["train_trials"] != list(range(1, 51))
            or cfg["validation_trials"] or cfg["horizon"] != roll_jepa.HORIZON
            or max(cfg["lags"]) + 1 != roll_jepa.HISTORY):
        raise ValueError("Roll-JEPA 任务、训练清单或时间窗口不匹配")
    rgb = np.zeros((2, SIZE[1], SIZE[0], 3), dtype=np.uint8)
    warm = np.tile(model.stats["state_mean"][:7].cpu().numpy(), (roll_jepa.HISTORY, 1))
    box = (271, 194, 369, 287)
    for _ in range(5):
        model.predict(rgb, warm, box)
    start = time.monotonic()
    model.predict(rgb, warm, box)
    link.send((roll_jepa.HORIZON, time.monotonic() - start, True, None))
    while True:
        try:
            tick, images, states, goal = link.recv()
        except EOFError:
            return
        if (type(tick) is not int or tick < 0 or images.shape != (1, *rgb.shape)
                or states.shape != (min(tick + 1, roll_jepa.HISTORY), 7)):
            raise ValueError("Roll-JEPA 观测时序或维度不匹配")
        link.send((tick, model.predict(images[0], states, goal)))


def serve(link: Connection, kind: str, path: Path, base_checkpoint: Path | None = None) -> None:
    torch.set_num_threads(2)
    if base_checkpoint is not None and kind != "act-relative":
        raise ValueError("双模型仅适用于相对末端 ACT")
    if kind in roll_jepa.TASKS:
        task, version = roll_jepa.ROUTES[kind]
        return serve_roll_jepa(link, task, path, version)
    torch.set_float32_matmul_precision("high")
    stages = None
    pick_phase_filter = kind == "pick-v8c-xyz"
    if kind in PICK_KINDS:
        model, stats = load_pick(kind, path)
        kind = "act"
    elif kind in ("act-multistage", "act-multistage-v2"):
        stages = load_stages(path, version=2 if kind.endswith("-v2") else 1)
        model, stats = stages["carry"]
        kind = "act"
    else:
        model, stats = load_model(kind, path, joint_goal=True if base_checkpoint is not None else None)
    base = load_model(kind, base_checkpoint, joint_goal=False) if base_checkpoint is not None else None
    if kind in ACT_REPRESENTATIONS:
        kind = "act"
    history = 2 if kind == "dp" else 1
    if kind == "dp":
        from diffusers import DDIMScheduler
        model.noise_scheduler = DDIMScheduler.from_config(model.noise_scheduler.config)
        # eval_real_robot.py exposes every future waypoint of the sampled trajectory.
        model.num_inference_steps = 16
        if model.n_obs_steps != history:
            raise ValueError("DP 权重的观测历史与双帧入口不匹配")
        model.n_action_steps = model.horizon - model.n_obs_steps + 1
        model.reset()
    horizon = model.n_action_steps if kind == "dp" else model.model.num_queries

    goal_uv = "goal_uv_mean" in stats or "push_end_y_coef_mm" in stats
    if goal_uv and (kind != "act" or base is not None or
                    ("goal_uv_mean" in stats and "goal_uv_std" not in stats)):
        raise ValueError("目标框坐标输入仅支持单模型 ACT 和完整归一化参数")

    @torch.inference_mode()
    def infer(images: np.ndarray, states: np.ndarray, box=None, *, stage=None, progress=None):
        batch = {"qpos": torch.as_tensor(states[None], device="cuda")}
        if goal_uv:
            if box is None:
                raise ValueError("缺少本拍的 D455 目标框")
            uv = normalized_goal_center(box, (640, 480))
            batch["goal_uv"] = torch.as_tensor(uv[None], device="cuda")
        for i, camera in enumerate(CAMERAS):
            rgb = torch.as_tensor(images[:, i], device="cuda").permute(0, 3, 1, 2)
            batch[camera] = rgb.unsqueeze(0).float().div_(255)
        active, norm = stages[stage] if stages else (model, stats)
        if "push_progress_mean" in norm:
            features = np.asarray(progress, dtype=np.float32)
            if features.shape != (2,) or not np.isfinite(features).all():
                raise ValueError("缺少推盒进度观测")
            batch["push_progress"] = torch.as_tensor(features[None], device="cuda")
        if pick_phase_filter:
            # Use the same forward pass for the action and its actual per-axis correction flags.
            normalized, _, _, info = active.outputs(*act_inputs(batch, norm))
            result = normalized[0] * norm["action_std"] + norm["action_mean"]
            routes = torch.cat((info["phase"][0, :, None], info["mask"][0]), dim=1).to(torch.uint8)
        else:
            result = predict(kind, active, batch, norm)[0]
        if base is not None:
            result = torch.stack((result, predict(kind, base[0], batch, base[1])[0]))
        actions = result.cpu().numpy()
        expected = (horizon, 7) if base is None else (2, horizon, 7)
        if actions.shape != expected or not np.isfinite(actions).all():
            raise ValueError("策略输出长度或数值无效")
        if pick_phase_filter:
            return actions, routes.cpu().numpy()
        return actions

    warm_images = np.zeros((history, 2, SIZE[1], SIZE[0], 3), dtype=np.uint8)
    warm_states = np.tile(stats["qpos_mean"].cpu().numpy(), (history, 1))
    warm_box = (271, 194, 369, 287) if goal_uv else None
    latencies = []
    for stage in stages or [None]:
        for _ in range(5 if base is not None or goal_uv or stages else 1):
            infer(warm_images, warm_states, warm_box, stage=stage, progress=(0, 0))
        start = time.monotonic()
        infer(warm_images, warm_states, warm_box, stage=stage, progress=(0, 0))
        latencies.append(time.monotonic()-start)
        if stages:
            logger.info("%s · CUDA %.1f ms", stage, latencies[-1]*1000)
    link.send((horizon, max(latencies), goal_uv, getattr(model, "site", None)))
    while True:
        try:
            tag, images, states, *extra = link.recv()
        except EOFError:
            return
        if len(extra) != int(goal_uv):
            raise ValueError("目标框与模型输入不匹配")
        stage = tag[1] if stages else None
        progress = tag[2] if stages and len(tag) == 3 else None
        link.send((tag, infer(images, states, *extra, stage=stage, progress=progress)))


if __name__ == "__main__":
    from common.diagnostics import configure_logging

    configure_logging("tube_box_transfer", color=sys.stdout.isatty())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fd", type=int)
    parser.add_argument("kind", choices=(*ACT_REPRESENTATIONS, "dp", "act-multistage", "act-multistage-v2",
                                         *PICK_KINDS, *roll_jepa.TASKS))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--base-checkpoint", type=Path)
    args = parser.parse_args()
    with Connection(args.fd) as connection:
        serve(connection, args.kind, args.checkpoint, args.base_checkpoint)
