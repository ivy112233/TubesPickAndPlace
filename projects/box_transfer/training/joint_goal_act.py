"""Fine-tune relative TCP ACT with visual release XYZ and push-stroke supervision."""
from pathlib import Path
import argparse
import csv
import hashlib
import json

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from placement_matrix import BASE, REL_ACT, MATRIX, ROOT
from relative_tcp import add_relative_chunks, tcp_poses
from train_placement import ACT, CAMERAS, act_inputs, build_policy, load_checkpoint, make_batch, read_trial

PROJECT = ROOT.parents[1]
RUN = ROOT / "20261213_joint_goal_act"
BASELINE = REL_ACT / "best.pt"
STEPS = 4000
BATCH = 16


def marker_features(rgb):
    """Find long green edges in the same 160x120 RGB observation that ACT receives."""
    mask = rgb[:, 1] - torch.maximum(rgb[:, 0], rgb[:, 2]) > .35
    coords = []
    for axis, center in ((1, 40.), (2, 48.)):
        lines = mask.sum(axis) > 9
        idx = torch.arange(lines.shape[-1], device=rgb.device)
        first = torch.where(lines, idx, lines.shape[-1]).amin(-1)
        last = torch.where(lines, idx, -1).amax(-1)
        coords.append(((first + last + 1)*.5 - center)/12.)
    return torch.stack(coords, -1)


class JointGoalACT(nn.Module):
    """The predicted visual goal is shared between the auxiliary task and the action decoder."""
    def __init__(self, act):
        super().__init__()
        self.act = act
        self.goal = nn.Linear(2, 4)
        self.local = nn.Sequential(nn.Linear(15, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(),
                                   nn.Linear(96, 4))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)
        self.register_buffer("time", torch.linspace(1/50, 1, 50).view(1, -1, 1))

    @property
    def model(self):
        # The placement worker reads the ACT query horizon from this attribute.
        return self.act.model

    def outputs(self, qpos, images, actions=None, pad=None):
        from torchvision.transforms.functional import normalize
        goals = self.goal(marker_features(images[:, 0])).float()
        rgb = normalize(images, [.485, .456, .406], [.229, .224, .225])
        action, _, latent = self.act.model(qpos, rgb, None, actions, pad)
        state = qpos[:, None].expand(-1, action.shape[1], -1)
        features = torch.cat((state, action, self.time.expand(len(qpos), -1, -1)), -1)
        bias, gain = self.local(features).float().chunk(2, -1)
        # Only release X and total push Y vary in this task. The decoder predicts
        # a separate sensitivity to each target at every future step.
        xy = action[..., :2].float() + bias + gain*goals[:, None, [0, 3]]
        return torch.cat((xy, action[..., 2:]), -1), goals, gain, latent

    def forward(self, qpos, images):
        return self.outputs(qpos, images)[0]


def labels(record):
    folder = PROJECT/"datasets/place_on_table"/record["source"]
    with (folder/"stages.csv").open() as f:
        events = list(csv.DictReader(f))
    with h5py.File(BASE/"episodes"/record["hdf5"]) as f:
        if f.attrs["source_episode"] != record["source"] or len(f["action"]) != record["marked_training_frames"]:
            raise ValueError(f"Source mismatch: {folder}")
        times = f["time_ns"][:]
        stages = []
        for name in ("open", "push", "clear"):
            stamps = [int(e["source_stamp_ns"]) for e in events if e["stage"] == name]
            if len(stamps) != 1:
                raise ValueError(f"Bad event {name} in {folder}")
            stages.append(int(np.searchsorted(times, stamps[0])))
        op, push, clear = stages
        if not 0 < op < push < clear-1 < len(times)-1:
            raise ValueError(f"Bad event order in {folder}")
        xyz = tcp_poses(f["action"][[op, push, clear-1], :6])[0]
    target = np.r_[xyz[0], xyz[2, 1]-xyz[1, 1]]
    plan = json.loads((folder/"episode.json").read_text())["collection_trial"]
    if not np.allclose(target[[0,3]]*1000, [plan["x_mm"], plan["push_mm"]], atol=.1):
        raise ValueError(f"Expert command differs from plan: {folder}")
    return dict(trial=record["trial"], source=record["source"], open_tick=op, push_tick=push,
                clear_tick=clear, target_m=target.tolist(), push_end_y_m=xyz[2,1])


def progress_targets(ep, row):
    """Fraction of remaining expert stroke traversed at each horizon, before release or during push."""
    op, ps, cl = (row[k] for k in ("open_tick", "push_tick", "clear_tick"))
    xyz = tcp_poses(ep["action"][:, :6])[0]
    ticks = np.arange(len(xyz))
    future = np.minimum(ticks[:, None]+np.arange(50), len(xyz)-1)
    weights = np.zeros((len(xyz), 50, 2), np.float32)
    for axis, first, stop in ((0, 0, op), (1, ps, cl-1)):
        current = xyz[first:stop, axis, None]
        remaining = xyz[stop, axis]-current
        traveled = xyz[np.minimum(future[first:stop], stop), axis]-current
        # Near a stationary endpoint, avoid supervising a large response to a tiny denominator.
        weights[first:stop, :, axis] = np.clip(traveled*np.sign(remaining)/np.maximum(abs(remaining), .04), 0, 1)
    return weights


@torch.inference_mode()
def validate(model, data, ids, stats):
    model.eval()
    points = [(i, int(t)) for i in ids for t in np.linspace(0, len(data[i]["action"])-8, 32)]
    errors, goal_errors = [], []
    for offset in range(0, len(points), BATCH):
        items = points[offset:offset+BATCH]
        batch = make_batch(data, items, "act")
        action, goal, _, _ = model.outputs(*act_inputs(batch, stats))
        predicted = action[:, :8]*stats["action_std"]+stats["action_mean"]
        target = torch.as_tensor(np.stack([data[i]["target"] for i,t in items]), device="cuda")
        goal_errors.append((goal*stats["target_std"]+stats["target_mean"]-target).abs())
        errors.append((predicted-batch["action"][:, :8]).abs())
    mae = torch.cat(errors).mean((0,1))
    goal_mae = torch.cat(goal_errors).mean(0)
    return dict(normalized_mae=(mae/stats["action_std"]).mean().item(),
                position_axis_mae_mm=1000*mae[:3].mean().item(),
                rotvec_axis_mae_deg=torch.rad2deg(mae[3:6]).mean().item(),
                gripper_mae_mm=1000*mae[6].item(), target_mae_mm=(1000*goal_mae).tolist())


def train(run):
    from policy import kl_divergence
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    audit = (BASE/"audit.json").read_bytes()
    records = json.loads(audit)["episodes"]
    parent = torch.load(BASELINE, map_location="cpu", weights_only=True)
    index = json.loads((MATRIX/"checkpoints.json").read_text())["relative_tcp_act"]
    if (hashlib.sha256(BASELINE.read_bytes()).hexdigest() != index["sha256"]
            or parent["audit_sha256"] != hashlib.sha256(audit).hexdigest()
            or parent["config"] != ACT or parent["action_representation"] != "relative_tcp"
            or sorted(r["trial"] for r in records) != list(range(1,51))):
        raise ValueError("Baseline or audit mismatch")
    train_ids, val_ids = parent["train_trials"], parent["validation_trials"]
    if val_ids != [1,18,27,35,45] or sorted(train_ids+val_ids) != list(range(1,51)):
        raise ValueError("Trial split mismatch")
    out = run/"act"
    out.mkdir(parents=True, exist_ok=False)
    rows = {r["trial"]: labels(r) for r in records}
    (run/"labels.json").write_text(json.dumps(list(rows.values()), indent=2))
    print("Labels checked; reading 50 audited episodes", flush=True)
    data = {}
    for rec in records:
        i = rec["trial"]
        ep = read_trial(BASE/"episodes"/rec["hdf5"])
        add_relative_chunks(ep, 50)
        ep["target"] = np.array(rows[i]["target_m"], dtype=np.float32)
        ep["progress"] = progress_targets(ep, rows[i])
        data[i] = ep
    stats = {k:v.cuda() for k,v in parent["stats"].items()}
    targets = torch.from_numpy(np.stack([data[i]["target"] for i in train_ids])).cuda()
    stats.update(target_mean=targets.mean(0), target_std=targets.std(0).clamp(min=.01))
    act = build_policy("act", ACT)
    act.load_state_dict(parent.pop("weights"))
    model = JointGoalACT(act).cuda()
    # Initialize the trainable linear visual head on training images only.
    sample = torch.from_numpy(np.stack([data[i][CAMERAS[0]][0] for i in train_ids])).cuda()
    feat = marker_features(sample.permute(0,3,1,2).float()/255)
    design = torch.cat((feat, torch.ones_like(feat[:,:1])), 1)
    normalized = (targets-stats["target_mean"])/stats["target_std"]
    coef = torch.linalg.lstsq(design.cpu().double(), normalized.cpu().double()).solution.float()
    with torch.no_grad():
        model.goal.weight.copy_(coef[:2].T)
        model.goal.bias.copy_(coef[2])
    opt = torch.optim.AdamW([dict(params=model.act.parameters(), lr=3e-6),
                             dict(params=model.goal.parameters(), lr=2e-4),
                             dict(params=model.local.parameters(), lr=5e-4)], weight_decay=1e-4)
    config = dict(ACT, joint_goal=True)
    best = float("inf")
    history = []
    with (out/"metrics.jsonl").open("x", buffering=1) as log:
        for step in range(1, STEPS+1):
            model.train()
            points = [(i, rng.integers(len(data[i]["action"]))) for i in rng.choice(train_ids, BATCH)]
            batch = make_batch(data, points, "act")
            target = torch.from_numpy(np.stack([data[i]["target"] for i,t in points])).cuda()
            progress = torch.from_numpy(np.stack([data[i]["progress"][t] for i,t in points])).cuda()
            truth = (target-stats["target_mean"])/stats["target_std"]
            actions = (batch["action"]-stats["action_mean"])/stats["action_std"]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, goal, gain, latent = model.outputs(*act_inputs(batch, stats), actions, batch["pad"])
                valid = (~batch["pad"]).unsqueeze(-1)
                l1 = ((pred-actions).abs()*valid).mean()
                kl = kl_divergence(*latent)[0][0]
                release = F.smooth_l1_loss(goal[:, :3],truth[:, :3], beta=.05)
                push = F.smooth_l1_loss(goal[:, 3],truth[:, 3], beta=.05)
                # Swap the two learned task targets within the batch, holding the
                # ACT trajectory fixed. Supervise the change, not an absolute pose.
                delta = (goal.roll(1,0)-goal)[:, None, [0,3]]
                physical = (target.roll(1,0)-target)[:, None, [0,3]]
                contrast = ((gain*delta-progress*physical/stats["action_std"][:2]).abs()*valid).mean()
                loss = l1 + ACT["kl_weight"]*kl + release + push + .15*contrast
            loss.backward()
            opt.step()
            history.append(torch.stack([loss,l1,kl,release,push,contrast]).detach())
            if step % 100:
                continue
            values = torch.stack(history).mean(0).tolist()
            history.clear()
            if not np.isfinite(values).all():
                raise ValueError(f"Invalid training loss at {step}")
            row = dict(zip(("loss","l1","kl","release","push","contrast"), values), step=step)
            if step % 500 == 0:
                row.update(validate(model,data,val_ids,stats))
                if row["normalized_mae"] < best:
                    best = row["normalized_mae"]
                    ckpt = dict(parent, config=config, weights=model.state_dict(), stats=stats,
                                step=step, validation=row, seed=42, training_steps=STEPS, batch_size=BATCH,
                                initialization="relative_tcp_act", parent_sha256=index["sha256"],
                                target_spec=["release_x_m","release_y_m","release_z_m","push_dy_m"],
                                loss_weights=dict(kl=10,release=1,push=1,contrast=.15))
                    torch.save(ckpt,out/"best.tmp")
                    (out/"best.tmp").replace(out/"best.pt")
            print(json.dumps(row),file=log)
            print(row,flush=True)
    reloaded, saved_stats, saved = load_checkpoint(out/"best.pt")
    verified = validate(reloaded,data,val_ids,saved_stats)
    for k,v in verified.items():
        np.testing.assert_allclose(v,saved["validation"][k],rtol=1e-5,atol=1e-6)
    (out/"verified.json").write_text(json.dumps(dict(step=saved["step"], **verified), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    train(parser.parse_args().run)
