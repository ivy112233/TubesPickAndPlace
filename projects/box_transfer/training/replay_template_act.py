"""Check template bypass and correction timing against two recorded validation runs."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from phase_data import PHASES
from placement_inference_worker import load_model
from replay_phase_goal import VALIDATION, replay, summarize

# Observed motion events, not inputs to the policy or labels for training.
TRACES = {
    "upper": ("20261214_155832_act-relative_19b1301a", 504, 923, 1145, 1218),
    "lower": ("20261214_161045_act-relative_d40e4518", 539, 981, 1209, 1394),
}


@torch.inference_mode()
def check(run):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    checkpoint = run/"act/best.pt"
    model, stats = load_model("act-relative", checkpoint)
    result = dict(sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    out = run/"recordings"
    out.mkdir(exist_ok=True)
    for name, (trace, release, push, closest, peak) in TRACES.items():
        data = replay(model, stats, VALIDATION/trace, disabled_kwargs=dict(enabled_goals=[]))
        np.savez_compressed(out/f"{name}.npz", **data)
        # summarize expects phase IDs in the original cache order.
        data["phase"] = np.array([PHASES.index(p) for p in model.phases])[data["phase"]]
        events = dict(release=release, push=push, peak=peak)
        report = summarize(data, events, name)
        report["trace"] = trace
        report["closest"] = closest
        for j, axis in enumerate(model.axes):
            selected = np.flatnonzero(data["mask"][:, :, j].any(1))
            if len(selected):
                report[axis] = dict(first=int(selected[0]), last=int(selected[-1]), count=len(selected),
                                    after_closest=int((selected >= closest).sum()))
        report["forward_near_goal"] = {key: int((data[key][closest:peak, 0, 1] > 0).sum())
                                       for key in ("raw", "pred")}
        result[name] = report
        print(name, report, flush=True)
    (out/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    check(parser.parse_args().run)
