"""Cache frozen ResNet feature grids alongside their verified V3-B observations."""
import argparse
import json
from pathlib import Path

import cv2
import torch

from cache_phase_recordings import TRACES
from phase_data import BASE, RUN
from train_phase_transition import frozen
from train_placement import CAMERAS, act_inputs, make_batch, read_trial
from visual_phase import act_with_maps


@torch.inference_mode()
def cache(out):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    model, stats, ck, digest = frozen()
    dest = out/"cache"
    dest.mkdir(parents=True, exist_ok=True)
    assert list(CAMERAS) == list(model.model.camera_names)
    audit = json.loads((BASE/"audit.json").read_text())
    meta = dict(parent_sha256=digest, cameras=list(CAMERAS), audit=ck["audit_sha256"])
    manifest = dest/"source.json"
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise ValueError("Incompatible visual cache")
    manifest.write_text(json.dumps(meta, indent=2))
    for record in audit["episodes"]:
        trial = record["trial"]
        path = dest/f"{trial}.pt"
        if path.exists():
            continue
        expected = torch.load(RUN/"cache"/path.name, weights_only=True, map_location="cpu")
        episode = read_trial(BASE/"episodes"/record["hdf5"])
        n = len(episode["qpos"])
        assert len(expected["raw"]) == n
        maps = []
        max_error = 0.
        for start in range(0, n, 64):
            stop = min(n, start+64)
            batch = make_batch({trial: episode}, [(trial,t) for t in range(start,stop)], "act")
            q, images = act_inputs(batch, stats)
            raw, visual = act_with_maps(model.act, q, images, CAMERAS)
            for key, value in (("q", q), ("raw", raw), ("marker", model.features(images))):
                actual, reference = value.cpu(), expected[key][start:stop]
                torch.testing.assert_close(actual, reference, rtol=0, atol=1e-5 if key == "raw" else 1e-6)
                max_error = max(max_error, float((actual-reference).abs().max()))
            maps.append(visual.half().cpu())
        maps = torch.cat(maps)
        assert torch.isfinite(maps).all()
        torch.save(maps, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        print(trial, list(maps.shape), max_error, flush=True)
    for name, (trace, *_) in TRACES.items():
        path = dest/f"{name}.pt"
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            assert saved["parent_sha256"] == digest and saved["trace"] == trace
            continue
        from cache_phase_recordings import trace_inputs
        blocks = []
        for q, images in trace_inputs(trace, stats):
            raw, maps = act_with_maps(model.act, q, images, CAMERAS)
            blocks.append((q.cpu(), raw.cpu(), model.features(images).cpu(), maps.half().cpu()))
        data = dict(zip(("q","raw","marker","visual"), map(torch.cat, zip(*blocks))))
        assert len(data["q"]) == 1800 and torch.isfinite(data["visual"]).all()
        torch.save(dict(data=data, parent_sha256=digest, trace=trace), path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        print(name, list(data["visual"].shape), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    cache(parser.parse_args().run)
