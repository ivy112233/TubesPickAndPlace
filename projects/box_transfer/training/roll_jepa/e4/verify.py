"""Re-run E4 from pre-query frames on the original videos, including online tracking."""
import argparse
import json
import logging
from pathlib import Path
import time

import cv2
import h5py
import numpy as np
import torch

from common.diagnostics import configure_logging
from ..e2.events import E0
from ..prepare import manifest, sha256
from .cache import clock, plan, source
from .features import Startup, encode, geometry, place_prompt
from .policy import Replay, Stream


@torch.inference_mode()
def measure(run, task, device, trial=2):
    labels = ("E4-A", "E4-B", "E4-C")
    models = {m:Replay(run/"models"/m/task/"full50_42/policy.pt", task, device) for m in labels}
    root, rows, _ = manifest(task)
    row = rows[trial-1]
    path = run/"cache"/task/f"{trial:02d}.npz"
    with np.load(path) as data:
        tracks, prompt = data["tracks"], data["prompt"]
    expected = encode(geometry(task, prompt, tracks), "E4-C")
    ep = torch.load(E0/"cache"/task/f"{trial:02d}.pt", weights_only=True, map_location="cpu")
    indices, delay, stamps = clock(task, root, row)
    coeff = json.loads((run/"cache/calibration.json").read_text())["coefficients"]
    video = source(task, row)/"global_d455.mp4"
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS,1])
    # A single stream for the three models. Record the elapsed observation work once per tick.
    actions, latencies = {m:[] for m in labels}, {m:[] for m in labels}
    queries = np.linspace(0, len(indices)-1, 272, dtype=int)
    local_features = []
    handle = models[labels[0]].backbone.register_forward_hook(
        lambda module, inputs, output: local_features.append(output.detach()))
    try:
        lock = Startup()
        for i in range(indices[0]):
            ok, raw = cap.read()
            if not ok:
                raise RuntimeError("Truncated startup")
            if i in stamps and task == "pick":
                lock.step(stamps[i], raw)
        goal = lock.locked if task == "pick" else place_prompt(np.dot(plan(row), coeff))
        if not np.array_equal(goal, prompt):
            raise ValueError("Startup prompt mismatch")
        stream = Stream(task, goal)
        current = indices[0]-1
        with h5py.File(root/"episodes"/row["hdf5"]) as f:
            qpos = f["observations/qpos"][:]
            wrists = f["observations/images/wrist_d435_1"]
            for t, index in enumerate(indices):
                while current < index:
                    ok, raw = cap.read()
                    if not ok:
                        raise ValueError("Missing D455 frame")
                    current += 1
                start = time.perf_counter_ns()
                obs = stream.observe(raw, qpos[t])
                elapsed = time.perf_counter_ns()-start
                if (not np.array_equal(stream.recent[-1], tracks[t])
                        or not np.array_equal(encode(obs[1], "E4-C")[0], expected[t])):
                    raise ValueError(f"D455 online vs batch mismatch at {task} {t}")
                if t in queries:
                    wrist = cv2.resize(wrists[t], (160,120), interpolation=cv2.INTER_AREA)
                    for m, model in models.items():
                        start = time.perf_counter_ns()
                        pred = stream.query(model, obs, wrist)
                        latencies[m].append((time.perf_counter_ns()-start+elapsed)*1e-6)
                        actions[m].append(pred)
    finally:
        cap.release()
        handle.remove()
    local_features = torch.stack(local_features)
    result = {}
    for m, model in models.items():
        x, state = model.episode(run, trial, ep)
        ref = model.from_features(x[queries], state[queries])[0].cpu().numpy()
        local = model.from_features(local_features, state[queries])[0].cpu().numpy()
        diff = np.abs(np.stack(actions[m])-ref)
        matches = np.isclose(actions[m], ref, rtol=.001, atol=.0001)
        local_matches = np.isclose(actions[m], local, rtol=.001, atol=.0001)
        if not matches.all():
            logging.getLogger("tube_box_transfer").warning(
                "原始跨设备容差未通过 | %s %s | %d 个分量",task,m,int((~matches).sum()))
        elapsed = latencies[m][16:]
        result[m] = dict(policy_sha256=model.digest, trial=trial, matched_boxes=len(indices),
                         queries=len(queries), matched_queries=int(matches.all(axis=(1,2)).sum()),
                         violations=(~matches).sum(axis=(0,1)).tolist(),
                         violating_ticks=queries[~matches.all(axis=(1,2))].tolist(),
                         same_device_queries=int(local_matches.all(axis=(1,2)).sum()),
                         local_max_abs_m_rad_m=np.abs(np.stack(actions[m])-local).max(axis=(0,1)).tolist(),
                         max_camera_delay_ms=float(delay.max()/1e6),
                         median_ms=float(np.median(elapsed)), p95_ms=float(np.percentile(elapsed,95)),
                         samples_ms=elapsed, max_abs_m_rad_m=diff.max(axis=(0,1)).tolist(),
                         inference_parameters=model.config["inference_parameters"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    logger = configure_logging("tube_box_transfer", color=False)
    out = args.run/"verify"
    out.mkdir(exist_ok=True)
    report = dict(code_sha256=sha256(Path(__file__)), device=args.device)
    for task in ("place","pick"):
        report[task] = measure(args.run, task, args.device)
        logger.info("E4 单帧核验 | %s %s | %d 帧 | P95 ms %s", args.device, task,
                    report[task]["E4-C"]["matched_boxes"],
                    [round(r["p95_ms"],2) for r in report[task].values()])
    with (out/f"{args.device}.json").open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
