"""Recover the exact normalized inputs for V3-B from the two recorded RGB streams."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

import cv2
import numpy as np
import torch

from compare_relative_goal import live_rgb
from replay_template_act import TRACES, VALIDATION
from train_phase_transition import V3, frozen
from train_placement import CAMERAS, act_inputs


def trace_inputs(trace, stats):
    uri = (VALIDATION/trace/"act_trace.sqlite3").as_uri()+"?mode=ro&immutable=1"
    offset = 0
    with closing(sqlite3.connect(uri, uri=True)) as db:
        stream = db.execute("SELECT tick,qpos_f32,d455_png,d435_png FROM ticks ORDER BY tick")
        while True:
            block = stream.fetchmany(32)
            if not block:
                break
            ticks, states, glob, wrist = zip(*block)
            assert list(ticks) == list(range(offset, offset+len(block)))
            states = np.stack([np.frombuffer(s, "<f4") for s in states])
            batch = {"qpos": torch.from_numpy(states).cuda()[:, None]}
            for cam, blobs in zip(CAMERAS, (glob, wrist)):
                rgb = np.stack([live_rgb(cv2.imdecode(np.frombuffer(b, np.uint8), 1)) for b in blobs])
                batch[cam] = torch.from_numpy(rgb).cuda().permute(0,3,1,2)[:,None].float()/255
            q, images = act_inputs(batch, stats)
            yield q, images
            offset += len(block)


@torch.inference_mode()
def cache(out):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    model, stats, _, digest = frozen()
    for name, (trace, *_) in TRACES.items():
        rows = []
        for q, images in trace_inputs(trace, stats):
            raw, marker = model.act(q, images), model.features(images)
            rows.append((q.cpu(), raw.cpu(), marker.cpu()))
        data = dict(zip(("q", "raw", "marker"), map(torch.cat, zip(*rows))))
        raw = data["raw"].cuda()*stats["action_std"]+stats["action_mean"]
        with np.load(V3/f"V3-B/recordings/{name}.npz") as base:
            assert np.array_equal(raw.cpu().numpy(), base["raw"])
        torch.save(dict(data=data, parent_sha256=digest, trace=trace), out/f"{name}.pt")
        print(name, len(raw), "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    cache(parser.parse_args().run)
