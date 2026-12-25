"""Verify the serialized V6 in the single-model worker and on both complete traces."""
import argparse
import json
from pathlib import Path

import cv2
import torch

from check_visual_phase import samples
from placement_inference_worker import load_model
from replay_template_act import TRACES
from train_visual_action import V5, frozen


@torch.inference_mode()
def check(out):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    parent, stats, ck, digest = frozen()
    protocol = json.loads((out/"protocol.json").read_text())
    assert digest == protocol["v5_sha256"]
    model, saved = load_model("act-relative", out/"final.pt")
    assert all(torch.equal(stats[k], v) for k,v in saved.items())
    weights = model.state_dict()
    assert all(torch.equal(weights[k].cpu(), v) for k,v in ck["weights"].items())
    head = torch.load(out/f'D455_{protocol["seeds"][0]}.pt', map_location="cpu", weights_only=True)
    assert all(torch.equal(head[k], v.cpu()) for k,v in model.visual_action.state_dict().items())
    calls = []
    observations = 0
    for q, images in samples(stats):
        hook = model.model.backbones[0].register_forward_hook(lambda *_: calls.append(1))
        try:
            pred, goal, logits, info = model.outputs(q, images)
        finally:
            hook.remove()
        a, g, p, d = parent.outputs(q, images)
        assert torch.equal(g, goal) and torch.equal(p, logits)
        assert torch.equal(d["mask"], info["mask"]) and torch.equal(d["raw"], info["raw"])
        assert torch.equal(model(q, images, enabled_goals=[]), info["raw"])
        assert torch.equal(model(q, images, enabled_goals=["X"]), parent(q, images, enabled_goals=["X"]))
        assert torch.isfinite(pred).all() and torch.equal(pred[..., 2:], a[..., 2:])
        observations += 1
    assert len(calls) == 2*observations
    results = dict(frozen_verified=True, disabled_exact=True, single_frames=observations,
                   backbone_calls=len(calls), traces={})
    for name in TRACES:
        data = torch.load(V5/f"cache/{name}.pt", map_location="cpu", weights_only=True)["data"]
        q, raw, marker, maps = [data[k].cuda() for k in ("q","raw","marker","visual")]
        a, g, l, d = parent.decode(q, raw, marker, visual=maps[:, :1])
        pred, goal, logits, info = model.decode(q, raw, marker, visual=maps[:, :1])
        assert torch.equal(g, goal) and torch.equal(l, logits) and torch.equal(d["mask"], info["mask"])
        active = model.activation(info)
        assert torch.equal(a[..., 0], pred[..., 0]) and torch.equal(a[..., 2:], pred[..., 2:])
        same = ~active.any(1)
        assert torch.equal(a[..., 1][same], pred[..., 1][same])
        assert torch.isfinite(pred).all()
        count = (active & (pred[..., 1] != a[..., 1])[:,None]).any(2).sum(0)
        assert min(count) > 0
        results["traces"][name] = dict(ticks=len(q), changed_frames=dict(zip(model.selected,count.tolist())))
    print(results)
    (out/"checks.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    check(parser.parse_args().run)
