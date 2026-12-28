"""Export unaggregated relative TCP ACT predictions on the original validation trials."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from common.diagnostics import configure_logging
from relative_tcp import SPEC, add_relative_chunks
from train_placement import ACT, CAMERAS, SIZE, load_checkpoint, predict, read_trial


PLACE = Path("output/placement_policies")
PICK = Path("output/pick_policies/20261224_pick50")
SOURCES = {
    "place": (PLACE / "20261211_1412", PLACE / "20261211_194823_act_relative_tcp", [1, 18, 27, 35, 45]),
    "pick": (PICK, PICK, [6, 11, 27, 30, 36]),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.inference_mode()
def replay(model, stats, episode, batch_size):
    """Only current feedback and the two already marked RGB observations enter ACT."""
    n = len(episode["qpos"])
    chunks = []
    for start in range(0, n, batch_size):
        window = slice(start, start + batch_size)
        batch = dict(qpos=torch.from_numpy(episode["qpos"][window]).cuda()[:, None])
        for camera in CAMERAS:
            rgb = torch.from_numpy(episode[camera][window]).cuda().permute(0, 3, 1, 2)
            batch[camera] = rgb[:, None].float().div_(255)
        chunks.append(predict("act", model, batch, stats).cpu().numpy())
    pred = np.concatenate(chunks)
    if pred.shape != (n, 50, 7) or pred.dtype != np.float32 or not np.isfinite(pred).all():
        raise ValueError("Invalid ACT output")
    return pred


def export(task, out, batch_size, logger):
    data, run, val = SOURCES[task]
    checkpoint = run / "act/best.pt"
    audit = data / "audit.json"
    rows = json.loads(audit.read_text())["episodes"]
    train = sorted(set(range(1, 51)) - set(val))
    model, stats, ck = load_checkpoint(checkpoint)
    if (ck["kind"] != "act" or ck["config"] != ACT or ck["fps"] != 30
            or ck["cameras"] != list(CAMERAS) or ck["input_size_wh"] != list(SIZE)
            or ck["action_representation"] != "relative_tcp" or ck["action_spec"] != SPEC
            or ck["train_trials"] != train or ck["validation_trials"] != val
            or ck["audit_sha256"] != sha256(audit)
            or sorted(r["trial"] for r in rows) != list(range(1, 51))):
        raise ValueError(f"{task} checkpoint incompatible with original ACT audit or policy")
    report = {k: v for k, v in ck.items() if k not in ("weights", "stats")}
    # Original ACT runs all decoder layers but bypasses the CVAE posterior at inference.
    posterior = ("encoder.", "cls_embed.", "encoder_action_proj.", "encoder_joint_proj.", "latent_proj.")
    report.update(checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                  checkpoint_bytes=checkpoint.stat().st_size, audit=str(audit),
                  parameters=sum(p.numel() for p in model.parameters()),
                  inference_parameters=sum(p.numel() for k, p in model.model.named_parameters()
                                           if not k.startswith(posterior)), predictions=[])
    out.mkdir()
    errors = []
    for row in rows:
        trial = row["trial"]
        if trial not in val:
            continue
        source = data / "episodes" / row["hdf5"]
        episode = read_trial(source)
        pred = replay(model, stats, episode, batch_size)
        if len(pred) != row["marked_training_frames"]:
            raise ValueError(f"Unexpected trial length for {source}")
        path = out / f"{trial:02d}.npy"
        np.save(path, pred, allow_pickle=False)
        report["predictions"].append(dict(trial=trial, hdf5=str(source), hdf5_sha256=sha256(source),
                                          path=path.name, sha256=sha256(path), shape=list(pred.shape)))
        # Reproduce the original 32 starts per trial separately from the dense comparison.
        add_relative_chunks(episode, 8)
        starts = np.linspace(0, len(pred) - 8, 32).astype(int)
        errors.append(np.abs(pred[starts, :8] - episode["relative_chunks"][starts]))
        logger.info("ACT %s 试次 %02d 已导出 %d 帧", task, trial, len(pred))
    mae = np.concatenate(errors).mean((0, 1), dtype=np.float64)
    check = dict(position_axis_mae_mm=1000 * mae[:3].mean(),
                 rotvec_axis_mae_deg=np.rad2deg(mae[3:6].mean()), gripper_mae_mm=1000 * mae[6],
                 normalized_mae=(mae / stats["action_std"].cpu().numpy()).mean())
    for key, value in check.items():
        np.testing.assert_allclose(value, ck["validation"][key], rtol=1e-3, atol=1e-6)
    report["replayed_validation_160x8"] = check
    logger.info("ACT %s 第 %d 步，原验证窗口 XYZ 每轴 MAE %.5f mm", task, ck["step"],
                check["position_axis_mae_mm"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for both ACT baselines")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.output.exists() or args.batch_size < 1:
        parser.error("Supply a new output directory and a positive batch size")
    logger = configure_logging("tube_box_transfer", color=False)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    import policy
    upstream = Path(policy.__file__).parent
    commit = subprocess.check_output(["git", "-C", upstream, "rev-parse", "HEAD"], text=True).strip()
    patch = subprocess.check_output(["git", "-C", upstream, "diff", "HEAD"])
    report = dict(command=shlex.join(["env", "PYTHONPATH=" + os.environ["PYTHONPATH"],
                                     sys.executable, *sys.argv]), cwd=str(Path.cwd()),
                  act_commit=commit, act_diff_sha256=hashlib.sha256(patch).hexdigest(),
                  script_sha256=sha256(Path(__file__)), batch_size=args.batch_size,
                  torch_version=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(), matmul_precision=torch.get_float32_matmul_precision())
    logger.info("ACT 双任务离线回放，设备 %s，输出 %s", report["gpu"], args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp) / "act"
        work.mkdir()
        for task in SOURCES:
            report[task] = export(task, work / task, args.batch_size, logger)
        (work / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        work.rename(args.output)
    logger.info("两组 ACT 基线已通过原验证指标核对并保存到 %s", args.output)


if __name__ == "__main__":
    main()
