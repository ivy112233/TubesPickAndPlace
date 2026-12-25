"""Train and evaluate the authors' ACT and Diffusion Policy on audited placements."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import cv2
import h5py
import numpy as np
import torch

from export_placements import CAMERAS


SIZE = (160, 120)  # (width, height), full field of view
ACT = dict(num_queries=50, hidden_dim=512, dim_feedforward=3200, kl_weight=10,
           state_dim=7, camera_names=list(CAMERAS), backbone="resnet18", nheads=8,
           enc_layers=4, dec_layers=7, lr=1e-5, lr_backbone=1e-5)
SHAPES = dict(obs={**{c: dict(type="rgb", shape=[3, SIZE[1], SIZE[0]]) for c in CAMERAS},
                   "qpos": dict(type="low_dim", shape=[7])}, action=dict(shape=[7]))
DP = dict(horizon=16, n_obs_steps=2, n_action_steps=8, num_inference_steps=100,
          diffusion_step_embed_dim=128, down_dims=[256, 512, 1024], kernel_size=5,
          n_groups=8, cond_predict_scale=True, obs_as_global_cond=True)


@contextmanager
def act_cli() -> Iterator[None]:
    # The original ACT builder parses the host CLI even with explicit overrides.
    saved = sys.argv
    sys.argv = ["act", "--ckpt_dir", ".", "--policy_class", "ACT", "--task_name",
                "piper_table", "--seed", "42", "--num_epochs", "1"]
    try:
        yield
    finally:
        sys.argv = saved


def normalized_goal_center(box: np.ndarray, size_wh: np.ndarray) -> np.ndarray:
    xyxy = np.asarray(box, dtype=np.float64)
    wh = np.asarray(size_wh, dtype=np.float64)
    if (xyxy.shape != (4,) or wh.shape != (2,) or not np.isfinite(xyxy).all()
            or not np.isfinite(wh).all() or not np.all(wh > 0)
            or not np.all((xyxy[:2] >= 0) & (xyxy[2:] <= wh) & (xyxy[:2] < xyxy[2:]))):
        raise ValueError(f"Invalid D455 goal {box} for image {size_wh}")
    return ((xyxy[:2] + xyxy[2:]) / (2 * wh)).astype(np.float32)


class GoalStateProjection(torch.nn.Module):
    """Extend the original ACT state projection without changing its initialization."""
    def __init__(self, state: torch.nn.Linear, goal_dim: int = 2) -> None:
        super().__init__()
        self.state = state
        self.goal_weight = torch.nn.Parameter(state.weight.new_zeros((state.out_features, goal_dim)))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        state, goal = observation.split([self.state.in_features, self.goal_weight.shape[1]], dim=-1)
        return self.state(state) + torch.nn.functional.linear(goal, self.goal_weight)


def build_policy(kind: str, config: dict) -> torch.nn.Module:
    if kind == "act":
        if "contact_xyz" in config:
            from pick_contact import PickContactACT
            base = config.copy()
            contact = base.pop("contact_xyz")
            return PickContactACT(build_policy(kind, base), contact)
        if "decoder_readout" in config:
            base = config.copy()
            if base.pop("decoder_readout") != "last":
                raise ValueError("Unknown ACT decoder readout")
            policy = build_policy(kind, base)
            # DETRVAE selects hs[0]. Return only the normalized final layer with
            # a singleton layer axis, both in training and when loading weights.
            decoder = policy.model.transformer.decoder
            if len(decoder.layers) != base["dec_layers"] or decoder.norm is None:
                raise ValueError("Incompatible ACT decoder")
            decoder.return_intermediate = False
            return policy
        if "visual_subgoals" in config:
            from train_visual_subgoals import add_visual_inputs
            base = config.copy()
            channels = base.pop("visual_subgoals")
            return add_visual_inputs(build_policy(kind, base), channels)
        if "goal_attention" in config:
            from goal_attention import GoalAttentionACT
            base = config.copy()
            site = base.pop("goal_attention")
            return GoalAttentionACT(build_policy("act", base), site)
        if "placement_template" in config:
            from placement_template import build_placement_template
            base = config.copy()
            spec = base.pop("placement_template")
            vision = base.pop("visual_phase", None)
            residual = base.pop("visual_action", None)
            return build_placement_template(build_policy("act", base), spec, base,
                                            vision=vision, residual=residual)
        if config.get("phase_goal"):
            from phase_goal_act import PhaseGoalACT
            base = {k: v for k, v in config.items() if k not in ("joint_goal", "phase_goal", "phase_threshold")}
            return PhaseGoalACT(build_policy("act", base), config["phase_threshold"])
        if config.get("joint_goal"):
            from joint_goal_act import JointGoalACT
            base_config = {k: v for k, v in config.items() if k != "joint_goal"}
            return JointGoalACT(build_policy("act", base_config))
        from policy import ACTPolicy
        with act_cli():
            extras = ("goal_center", "release_x_error", "push_progress")
            policy = ACTPolicy({k: v for k, v in config.items() if k not in extras})
        if any(config.get(k) for k in extras):
            optimizer = policy.configure_optimizers()
            for name in ("encoder_joint_proj", "input_proj_robot_state"):
                state = getattr(policy.model, name)
                projection = GoalStateProjection(state, 1 if config.get("release_x_error") else 2)
                if config.get("push_progress"):
                    torch.nn.init.uniform_(projection.goal_weight, -.25, .25)
                group = next(g for g in optimizer.param_groups
                             if any(p is state.weight for p in g["params"]))
                group["params"].append(projection.goal_weight)
                setattr(policy.model, name, projection)
        return policy
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
    from diffusion_policy.model.vision.model_getter import get_resnet
    from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
    from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
    config = config.copy()
    shapes = SHAPES
    if config.pop("release_x_error", False):
        shapes = dict(action=SHAPES["action"], obs=dict(SHAPES["obs"], error_x=dict(type="low_dim", shape=[1])))
    encoder = MultiImageObsEncoder(shapes, get_resnet("resnet18"), use_group_norm=True,
                                   imagenet_norm=True)
    scheduler = DDPMScheduler(num_train_timesteps=100, beta_schedule="squaredcos_cap_v2",
                              clip_sample=True, prediction_type="epsilon", variance_type="fixed_small")
    return DiffusionUnetImagePolicy(shapes, scheduler, encoder, **config)


def read_trial(path: Path, goal_center: bool = False) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as f:
        trial = dict(qpos=f["observations/qpos"][:], action=f["action"][:])
        if goal_center:
            trial["goal_uv"] = normalized_goal_center(
                f.attrs["goal_bbox_xyxy_px"], f.attrs["goal_image_size_px"])
        for camera in CAMERAS:
            source = f["observations/images/" + camera]
            frames = np.empty((len(source), SIZE[1], SIZE[0], 3), dtype=np.uint8)
            for offset in range(0, len(source), 32):
                for i, frame in enumerate(source[offset:offset+32], offset):
                    frames[i] = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
            trial[camera] = frames
    return trial


def make_batch(dataset: dict, points: list, kind: str) -> dict[str, torch.Tensor]:
    history, start, horizon = (1, 0, ACT["num_queries"]) if kind == "act" else (2, -1, DP["horizon"])
    keys = ("qpos", *CAMERAS, "action", "pad")
    rows = {key: [] for key in keys}
    for trial, t in points:
        episode = dataset[trial]
        if "visual_subgoals" in episode:
            rows.setdefault("visual_subgoals", []).append(episode["visual_subgoals"][t])
        if "goal_uv" in episode:
            rows.setdefault("goal_uv", []).append(episode["goal_uv"])
        if "push_progress" in episode:
            rows.setdefault("push_progress", []).append(episode["push_progress"][t])
        last = len(episode["action"]) - 1
        obs = np.maximum(0, np.arange(t-history+1, t+1))
        if "tcp_x_m" in episode:
            index = obs if kind == "dp" else t
            rows.setdefault("tcp_x_m", []).append(episode["tcp_x_m"][index])
        future = np.arange(t+start, t+start+horizon)
        for k in ("qpos", *CAMERAS):
            rows[k].append(episode[k][obs])
        if "relative_chunks" in episode:
            if episode.get("relative_first_offset", 0) != start or episode["relative_chunks"].shape[1] != horizon:
                raise ValueError("Relative action labels do not match the policy time grid")
            rows["action"].append(episode["relative_chunks"][t])
        else:
            rows["action"].append(episode["action"][np.clip(future, 0, last)])
        rows["pad"].append(future > last)
    batch = {k: torch.from_numpy(np.stack(v)).cuda() for k, v in rows.items()}
    for camera in CAMERAS:
        batch[camera] = batch[camera].permute(0, 1, 4, 2, 3).float().div_(255)
    return batch


def release_error_input(batch: dict, stats: dict) -> torch.Tensor:
    if "goal_uv" not in batch or "tcp_x_m" not in batch:
        raise ValueError("D455 goal center and measured TCP X are required")
    coef = stats["release_x_coef_m"]
    target = coef[0] + (batch["goal_uv"] * coef[1:]).sum(-1, keepdim=True)
    tcp = batch["tcp_x_m"]
    if tcp.ndim == 3:
        target = target.unsqueeze(1)
    return (target - tcp - stats["error_x_mean"]) / stats["error_x_std"]


def act_inputs(batch: dict, stats: dict) -> tuple[torch.Tensor, torch.Tensor]:
    q = (batch["qpos"][:, -1] - stats["qpos_mean"]) / stats["qpos_std"]
    if "push_progress_mean" in stats:
        progress = (batch["push_progress"] - stats["push_progress_mean"]) / stats["push_progress_std"]
        q = torch.cat((q, progress), dim=-1)
    elif "push_end_y_coef_mm" in stats:
        from tcp_y_error import error_feature, remaining_mm
        if "goal_uv" not in batch:
            raise ValueError("V8-C requires the D455 target center")
        errors = remaining_mm(batch["qpos"][:, -1], batch["goal_uv"], stats["push_end_y_coef_mm"],
                              stats.get("contact_xyz_coef_mm"))
        if errors.ndim == 1:
            q = torch.cat((q, error_feature(errors)[:, None]), dim=-1)
        else:
            q = torch.cat((q, error_feature(errors[:, :1]), errors[:, 1:]), dim=-1)
    elif "release_x_coef_m" in stats:
        q = torch.cat((q, release_error_input(batch, stats)), dim=-1)
    elif "goal_uv_mean" in stats:
        if "goal_uv" not in batch:
            raise ValueError("Goal-conditioned ACT requires the D455 box center (cx/W, cy/H)")
        uv = (batch["goal_uv"] - stats["goal_uv_mean"]) / stats["goal_uv_std"]
        q = torch.cat((q, uv), dim=-1)
    if "visual_scale" in stats:
        q = torch.cat((q, batch["visual_subgoals"] / stats["visual_scale"]), dim=-1)
    return q, torch.stack([batch[c][:, -1] for c in CAMERAS], dim=1)


def dp_obs(batch: dict, stats: dict | None = None) -> dict[str, torch.Tensor]:
    obs = {k: batch[k] for k in (*CAMERAS, "qpos")}
    if stats is not None and "release_x_coef_m" in stats:
        if "tcp_x_m" not in batch or batch["tcp_x_m"].shape != batch["qpos"].shape[:2] + (1,):
            raise ValueError("DP needs one measured TCP X per observation in its history")
        obs["error_x"] = release_error_input(batch, stats)
    return obs


@torch.no_grad()
def predict(kind: str, policy: torch.nn.Module, batch: dict, stats: dict) -> torch.Tensor:
    """Unnormalized action chunk in the checkpoint's action representation."""
    if kind == "dp":
        return policy.predict_action(dp_obs(batch, stats))["action"]
    normalized = policy(*act_inputs(batch, stats))
    return normalized * stats["action_std"] + stats["action_mean"]


def load_checkpoint(path: Path) -> tuple[torch.nn.Module, dict, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    policy = build_policy(ckpt["kind"], ckpt["config"])
    policy.load_state_dict(ckpt["weights"])
    return policy.cuda().eval(), {k: v.cuda() for k, v in ckpt["stats"].items()}, ckpt


@torch.inference_mode()
def evaluate(kind: str, model: torch.nn.Module, stats: dict, dataset: dict,
             ids: list[int], batch_size: int) -> dict[str, float]:
    points = [(i, int(t)) for i in ids for t in np.linspace(0, len(dataset[i]["action"])-8, 32)]
    errors = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(2026)
        for offset in range(0, len(points), batch_size):
            items = points[offset:offset+batch_size]
            batch = make_batch(dataset, items, kind)
            first_future = 0 if kind == "act" else DP["n_obs_steps"] - 1
            truth = batch["action"][:, first_future:first_future+8]
            errors.append((predict(kind, model, batch, stats)[:, :8] - truth).abs())
    mae = torch.cat(errors).mean((0, 1))
    if not torch.isfinite(mae).all():
        raise ValueError("Non-finite held-out predictions")
    metrics = dict(gripper_mae_mm=1000*mae[6].item(),
                   normalized_mae=(mae/stats["action_std"]).mean().item())
    episode = dataset[ids[0]]
    representation = episode.get("representation", "relative_tcp" if "relative_chunks" in episode else "absolute_joints")
    if representation in ("absolute_tcp", "relative_tcp"):
        metrics.update(position_axis_mae_mm=1000*mae[:3].mean().item(),
                       rotvec_axis_mae_deg=torch.rad2deg(mae[3:6]).mean().item())
    else:
        metrics["joint_mae_deg"] = torch.rad2deg(mae[:6]).mean().item()
    if "transition_tick" in episode:
        # Include the actual transition. Uniform eight-step windows can miss
        # nearly all of the short opening sequence.
        axis = episode["transition_axis"]
        event_points = [(i, dataset[i]["transition_tick"]+offset)
                        for i in ids for offset in range(-8, 5)]
        errors = []
        for k in range(0, len(event_points), batch_size):
            batch = make_batch(dataset, event_points[k:k+batch_size], kind)
            delta = predict(kind, model, batch, stats)[:, 0, axis] - batch["action"][:, 0, axis]
            errors.append(delta.abs())
        transition = torch.cat(errors).mean()
        if not torch.isfinite(transition):
            raise ValueError("Non-finite transition predictions")
        metrics.update(transition_mae_mm=transition.item()*1000,
                       selection_score=metrics["normalized_mae"]+.1*(transition/stats["action_std"][axis]).item())
        if episode.get("first_open"):
            # Compare the last held observation at the first open command
            # with an earlier negative. Later images may show an open jaw.
            points = [(i, dataset[i]["transition_tick"]+offset) for i in ids for offset in (-32, 0)]
            batch = make_batch(dataset, points, kind)
            jaw = predict(kind, model, batch, stats)[:, 0, 6]
            error = (jaw - batch["action"][:, 0, 6]).abs().mean().item()
            metrics.update(first_open_mae_mm=error*1000, first_open_detected=int((jaw[1::2] >= .070).sum()))
            metrics["selection_score"] = metrics["normalized_mae"] + error/.040
    return metrics


def transition_points(rng, data, train_ids, batch_size):
    """Use one quarter of the batch around the release or push reversal."""
    points = []
    for j, i in enumerate(rng.choice(train_ids, batch_size)):
        ep = data[i]
        if ep.get("first_open") and j < max(1, batch_size // 8):
            t = ep["transition_tick"]
        elif ep.get("first_open") and j < batch_size // 4:
            t = ep["transition_tick"] + rng.integers(-32, 5)
        elif j < max(1, batch_size // 4):
            t = ep["transition_tick"] + rng.integers(-12, 5)
        else:
            t = rng.integers(len(ep["action"]))
        points.append((i, t))
    return points


def train(kind: str, root: Path, audit_hash: str, data: dict, train_ids: list[int],
          val_ids: list[int], steps: int, batch_size: int, refine_dp: bool = False, release_fit=None,
          *, stage_spec: dict | None = None, last_decoder: bool = False) -> None:
    from diffusers.optimization import get_cosine_schedule_with_warmup
    from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
    from diffusion_policy.model.diffusion.ema_model import EMAModel

    out = root / kind
    seed = 43 if refine_dp else 42
    if refine_dp:
        out = out / "refined"
    out.mkdir()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config = ACT if kind == "act" else DP
    if last_decoder:
        if kind != "act":
            raise ValueError("Decoder readout only applies to ACT")
        config = dict(config, decoder_readout="last")
    if release_fit:
        from release_x import segmented_points
        config = dict(config, release_x_error=True)
    elif "goal_uv" in data[train_ids[0]]:
        config = dict(config, goal_center=True)
    elif "push_progress" in data[train_ids[0]]:
        config = dict(config, push_progress=True)
    model = build_policy(kind, config)
    values = {k: torch.from_numpy(np.concatenate([data[i][k] for i in train_ids]))
              for k in ("qpos", "action")}
    if config.get("push_progress"):
        values["push_progress"] = torch.from_numpy(np.concatenate([data[i]["push_progress"] for i in train_ids]))
    if config.get("goal_center"):
        # Trial sampling is uniform. Each trial carries one fixed placement goal.
        values["goal_uv"] = torch.from_numpy(np.stack([data[i]["goal_uv"] for i in train_ids]))
    if release_fit:
        coef = np.asarray(release_fit["coef_m"], dtype=np.float32)
        errors = [(coef[0] + data[i]["goal_uv"] @ coef[1:]) - data[i]["tcp_x_m"] for i in train_ids]
        values["error_x"] = torch.from_numpy(np.concatenate(errors))
    episode = data[train_ids[0]]
    representation = episode.get("representation", "absolute_joints")
    action_spec = episode.get("action_spec", {})
    if "relative_chunks" in episode:
        from relative_tcp import REPRESENTATION, SPEC, valid_labels
        if representation != "relative_joints":
            representation, action_spec = REPRESENTATION, SPEC
        values["action"] = torch.from_numpy(np.concatenate([valid_labels(data[i]) for i in train_ids]))
        if kind == "dp":
            action_spec = dict(action_spec, training_window="k=-1..14 relative to latest observation t",
                               returned_window="starts at k=0")
        # The absolute jaw command has the same semantics as the baseline.
        jaw_values = torch.from_numpy(np.concatenate([data[i]["action"][:, 6] for i in train_ids]))
    stats = {}
    for k, v in values.items():
        stats[k+"_mean"] = v.mean(0).cuda()
        stats[k+"_std"] = v.std(0).clamp(min=.01).cuda()
    if release_fit:
        stats["release_x_coef_m"] = torch.from_numpy(coef).cuda()
    if "relative_chunks" in episode:
        stats["action_mean"][6] = jaw_values.mean()
        stats["action_std"][6] = jaw_values.std().clamp(min=.01)
    ema = scheduler = None
    if kind == "dp":
        norm = LinearNormalizer()
        norm.fit({k: values[k] for k in ("qpos", "action")}, last_n_dims=1, mode="limits")
        if release_fit:
            norm["error_x"] = SingleFieldLinearNormalizer.create_identity()
        for camera in CAMERAS:
            norm[camera] = SingleFieldLinearNormalizer.create_identity()
        model.set_normalizer(norm)
        if refine_dp:
            parent = torch.load(out.parent/"best.pt", weights_only=True, map_location="cpu")
            if (parent["audit_sha256"] != audit_hash or parent["train_trials"] != train_ids
                    or parent["validation_trials"] != val_ids or parent["config"] != config
                    or parent.get("action_representation", "absolute_joints") != representation):
                raise ValueError("DP checkpoint and current training data or configuration differ")
            model.load_state_dict(parent["weights"])
            del parent
        model.cuda()
        ema = EMAModel(copy.deepcopy(model), power=.75)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5 if refine_dp else 1e-4,
                                      betas=(.95, .999), weight_decay=1e-6)
        scheduler = get_cosine_schedule_with_warmup(optimizer, 500, steps)
    else:
        optimizer = model.configure_optimizers()
    best = float("inf")
    losses = []
    with (out / "metrics.jsonl").open("x", buffering=1) as log:
        for step in range(1, steps+1):
            model.train()
            if release_fit:
                points = segmented_points(rng, data, train_ids, batch_size)
            elif "transition_tick" in episode:
                points = transition_points(rng, data, train_ids, batch_size)
            else:
                points = [(i, rng.integers(len(data[i]["action"]))) for i in rng.choice(train_ids, batch_size)]
            batch = make_batch(data, points, kind)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if kind == "act":
                    a = (batch["action"]-stats["action_mean"])/stats["action_std"]
                    inputs = act_inputs(batch, stats)
                    loss = model(*inputs, a, batch["pad"])["loss"]
                    if "transition_tick" in episode:
                        # Supervise the same zero-latent predictions as at runtime,
                        # including the first open command before the jaw has moved.
                        axis = episode["transition_axis"]
                        prior = model(*inputs)[:, :8, axis].float()
                        valid = ~batch["pad"][:, :8]
                        aux = torch.nn.functional.smooth_l1_loss(prior, a[:, :8, axis], reduction="none")
                        loss = loss + .25 * (aux*valid).sum()/valid.sum()
                else:
                    loss = model.compute_loss(dict(obs=dp_obs(batch, stats), action=batch["action"]))
            loss.backward()
            optimizer.step()
            if ema:
                scheduler.step()
                ema.step(model)
            losses.append(loss.detach())
            if step % 100 == 0 or step == steps:
                average = torch.stack(losses).mean().item()
                if not np.isfinite(average):
                    raise ValueError(f"Non-finite {kind} loss at step {step}")
                losses.clear()
                row = dict(step=step, train_loss=average)
                if step % 500 == 0 or step == steps:
                    candidate = (ema.averaged_model if ema else model).eval()
                    row.update(evaluate(kind, candidate, stats, data, val_ids, batch_size))
                    score = row.get("selection_score", row["normalized_mae"])
                    if score < best:
                        best = score
                        ckpt = dict(kind=kind, config=config, weights=candidate.state_dict(),
                                    stats=stats, input_size_wh=list(SIZE), cameras=list(CAMERAS),
                                    fps=30, step=step, validation=row.copy(),
                                    initialization="dp/best.pt" if refine_dp else "original", seed=seed,
                                    action_representation=representation, action_spec=action_spec,
                                    training_steps=steps, batch_size=batch_size, train_trials=list(train_ids),
                                    validation_trials=list(val_ids), audit_sha256=audit_hash)
                        if stage_spec is not None:
                            ckpt["stage_spec"] = stage_spec
                        tmp = out/"best.tmp"
                        torch.save(ckpt, tmp)
                        tmp.replace(out/"best.pt")
                print(json.dumps(row), file=log)
                print(kind, row, flush=True)
    del model, candidate, ema, optimizer, scheduler, ckpt, loss
    torch.cuda.empty_cache()
    reloaded, saved_stats, saved = load_checkpoint(out/"best.pt")
    metrics = evaluate(kind, reloaded, saved_stats, data, val_ids, batch_size)
    (out/"verified.json").write_text(json.dumps(dict(step=saved["step"], **metrics), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--policy", choices=["act", "dp", "both"], default="both")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--refine-dp", action="store_true", help="Fine-tune the run's best DP at 2e-5")
    parser.add_argument("--relative-tcp-output", type=Path, help="Train a relative TCP policy into a new run directory")
    parser.add_argument("--last-decoder", action="store_true",
                        help="Read the final ACT decoder layer for the relative TCP baseline")
    parser.add_argument("--goal-center", action="store_true",
                        help="Also condition relative TCP ACT on D455 box center (cx/W, cy/H)")
    parser.add_argument("--release-x-recordings", type=Path,
                        help="Condition on estimated release X minus feedback TCP X and stratify carry sampling")
    parser.add_argument("--relative-dp-refine-steps", type=int, default=0,
                        help="Refine the new relative DP from its best EMA checkpoint")
    args = parser.parse_args()
    if args.last_decoder and (args.policy != "act" or not args.relative_tcp_output
                              or args.goal_center or args.release_x_recordings):
        parser.error("--last-decoder requires plain --policy act with --relative-tcp-output")
    relative_dp = bool(args.relative_tcp_output and args.policy == "dp")
    if args.relative_dp_refine_steps < 0 or (args.relative_dp_refine_steps and not relative_dp):
        parser.error("--relative-dp-refine-steps is for a new relative DP run")
    if relative_dp and args.refine_dp:
        parser.error("Use --relative-dp-refine-steps when training a new relative DP")
    if relative_dp and args.goal_center:
        parser.error("--goal-center is supported for ACT")
    if args.release_x_recordings and (args.goal_center or not args.relative_tcp_output):
        parser.error("--release-x-recordings requires --relative-tcp-output and replaces --goal-center")
    if args.goal_center and not args.relative_tcp_output:
        parser.error("--goal-center requires --relative-tcp-output")
    if args.relative_tcp_output and args.policy == "both":
        parser.error("Select one policy for the relative TCP output")
    if args.steps < 1 or args.batch_size < 1:
        parser.error("steps and batch size must be positive")
    if args.refine_dp and args.policy != "dp":
        parser.error("--refine-dp requires --policy dp")
    root = args.run.resolve()
    audit = (root/"audit.json").read_bytes()
    records = json.loads(audit)["episodes"]
    ids = sorted(r["trial"] for r in records)
    if ids != list(range(1, 51)) or any(r["marked_training_frames"] < 8 for r in records):
        raise ValueError("Expected 50 audited placement trials")
    # Sample one complete held-out trial per consecutive group of ten (color-ordered collection).
    rng = np.random.default_rng(42)
    val_ids = sorted(int(rng.choice(group)) for group in np.array_split(ids, 5))
    train_ids = sorted(set(ids)-set(val_ids))
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    destination = root
    audit_hash = hashlib.sha256(audit).hexdigest()
    if args.relative_tcp_output:
        from relative_tcp import add_relative_chunks
        baseline = torch.load(root/"act/best.pt", map_location="cpu", weights_only=True)
        if (baseline["audit_sha256"] != audit_hash or baseline["train_trials"] != train_ids
                or baseline["validation_trials"] != val_ids or baseline["config"] != ACT
                or baseline.get("seed", 42) != 42 or baseline["input_size_wh"] != list(SIZE)):
            raise ValueError("Absolute ACT checkpoint, data split or configuration mismatch")
        del baseline
        destination = args.relative_tcp_output.resolve()
        destination.mkdir(exist_ok=False, parents=True)
    needs_goal = bool(args.goal_center or args.release_x_recordings)
    data = {r["trial"]: read_trial(root/"episodes"/r["hdf5"], needs_goal) for r in records}
    release_fit = None
    if args.relative_tcp_output:
        for episode in data.values():
            add_relative_chunks(episode, DP["horizon"] if relative_dp else ACT["num_queries"],
                                keep_tcp_x=bool(args.release_x_recordings), first_offset=-1 if relative_dp else 0)
    if args.release_x_recordings:
        from release_x import prepare_release_fit
        release_fit = prepare_release_fit(data, train_ids, {r["trial"]: r for r in records},
                                          root/"episodes", args.release_x_recordings)
        (destination/"release_fit.json").write_text(json.dumps(release_fit, indent=2))
    for kind in (("act", "dp") if args.policy == "both" else (args.policy,)):
        train(kind, destination, audit_hash, data, train_ids, val_ids,
              args.steps, args.batch_size, args.refine_dp, release_fit, last_decoder=args.last_decoder)
    if args.relative_dp_refine_steps:
        train("dp", destination, audit_hash, data, train_ids, val_ids,
              args.relative_dp_refine_steps, args.batch_size, True, release_fit)


if __name__ == "__main__":
    main()
