"""Read-only replay of the paired V3 withdrawal experiments on both V2 traces."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from placement_inference_worker import load_model
from relative_tcp import tcp_poses
from replay_phase_goal import VALIDATION, replay
from replay_template_act import TRACES
from train_withdrawal import CLEAR, V2, Y


def ensemble_delta(y, dy):
    """Match 50-step absolute position aggregation, oldest query first."""
    result = []
    for i in range(len(y)):
        age = np.arange(min(i, dy.shape[1]-1), -1, -1)
        target = y[i-age] + dy[i-age, age]
        result.append(np.average(target, weights=np.exp(-.01*np.arange(len(age)))) - y[i])
    return np.asarray(result)


def summary(data, closest, peak):
    y = tcp_poses(data["state"][:, :6])[0][:, Y]*1000
    dy = data["pred"][..., Y]*1000
    ens = ensemble_delta(y, dy)
    clear = data["phase"][:, 0] == CLEAR
    active = clear & data["mask"][:, 0, Y]
    def first(mask):
        ticks = np.flatnonzero(mask & (np.arange(len(y)) >= closest))
        return int(ticks[0]) if ticks.size else None
    def stable_negative(signal):
        return first(np.r_[np.convolve((signal < 0).astype(int), np.ones(8), mode="valid") == 8,
                           np.zeros(7, bool)])
    return dict(closest=closest, peak=peak, first_clear_label=first(clear), first_clear_active=first(active),
                active_before_closest=int(active[:closest].sum()), active_from_closest=int(active[closest:].sum()),
                active_closest_to_peak=int(active[closest:peak].sum()),
                forward_to_peak=int((dy[closest:peak, 0] > 0).sum()),
                ensemble_forward_to_peak=int((ens[closest:peak] > 0).sum()),
                first_negative_8=stable_negative(dy[:, 0]), ensemble_negative_8=stable_negative(ens),
                ensemble_peak_to_end_forward=int((ens[peak:] > 0).sum()))


@torch.inference_mode()
def check(run):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    baseline = json.loads((V2/"recordings/summary.json").read_text())
    assert baseline["sha256"] == json.loads((run/"validation.json").read_text())["parent_sha256"]
    reports = {}
    for key in ("V2", "V3-A", "V3-B"):
        if key != "V2":
            out = run/key/"recordings"
            out.mkdir(exist_ok=True)
            model, stats = load_model("act-relative", run/key/"act/final.pt")
        reports[key] = {}
        for name, (trace, _, _, closest, peak) in TRACES.items():
            assert baseline[name]["trace"] == trace
            with np.load(V2/f"recordings/{name}.npz") as cached:
                base = dict(cached)
            data = base
            if key != "V2":
                data = replay(model, stats, VALIDATION/trace, disabled_kwargs=dict(enabled_goals=[]))
                np.savez_compressed(out/f"{name}.npz", **data)
                for field in ("phase", "tick", "state", "raw", "target"):
                    assert np.array_equal(base[field], data[field]), field
                added = data["mask"] & ~base["mask"]
                assert not (base["mask"] & ~data["mask"]).any()
                assert not added[:, :, [0, 2, 3, 4, 5, 6]].any()
                assert np.all(data["phase"][added[..., Y]] == CLEAR)
                assert np.array_equal(data["pred"][~added], base["pred"][~added])
            result = summary(data, closest, peak)
            diff = (data["pred"][:, :, Y]-base["pred"][:, :, Y])*1000
            result.update(max_delta_mm=float(abs(diff).max()),
                          max_delta_before_peak_mm=float(abs(diff[:peak]).max()))
            print(key, name, result, flush=True)
            reports[key][name] = result
        if key != "V2":
            reports[key]["sha256"] = hashlib.sha256((run/key/"act/final.pt").read_bytes()).hexdigest()
        (run/"replay.json").write_text(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    check(parser.parse_args().run)
