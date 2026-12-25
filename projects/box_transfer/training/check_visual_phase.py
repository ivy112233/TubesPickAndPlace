"""Check production loader, shared backbone, visual sensitivity and frozen weights offline."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import cv2
import numpy as np
import torch

from compare_relative_goal import live_rgb
from placement_inference_worker import load_model
from replay_template_act import TRACES, VALIDATION
from train_phase_transition import frozen
from train_placement import act_inputs, CAMERAS
from train_visual_phase import load_data


def samples(stats):
    for trace, release, push, closest, peak in TRACES.values():
        uri = (VALIDATION/trace/"act_trace.sqlite3").as_uri()+"?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            for tick in (0, 250, release, push, closest-20, closest, closest+30, peak, peak+125, 1700, 1799):
                state, g, w = db.execute("select qpos_f32,d455_png,d435_png from ticks where tick=?",
                                         (tick,)).fetchone()
                batch = {"qpos": torch.from_numpy(np.frombuffer(state, "<f4").copy()).cuda()[None,None]}
                for cam, blob in zip(CAMERAS, (g, w)):
                    rgb = live_rgb(cv2.imdecode(np.frombuffer(blob, np.uint8), 1))
                    batch[cam] = torch.from_numpy(rgb).cuda().permute(2,0,1)[None,None].float()/255
                yield act_inputs(batch, stats)


@torch.inference_mode()
def verify(run):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    original, stats, ck, digest = frozen()
    protocol = json.loads((run/"protocol.json").read_text())
    assert digest == protocol["parent_sha256"]
    pairs = list(samples(stats))
    results = {}
    for name, config in protocol["configs"].items():
        n = len(config["cameras"])
        if not n:
            continue
        model, saved = load_model("act-relative", run/name/"final.pt")
        assert all(torch.equal(t, saved[k]) for k,t in stats.items())
        for k, t in model.state_dict().items():
            if not k.startswith("phase_head."):
                assert torch.equal(t.cpu(), ck["weights"][k]), k
        trained = torch.load(run/name/f'head_{protocol["seeds"][0]}.pt', weights_only=True, map_location="cpu")
        assert all(torch.equal(t.cpu(), trained[k]) for k,t in model.phase_head.state_dict().items())
        calls = []
        for q, images in pairs:
            hook = model.model.backbones[0].register_forward_hook(lambda *_: calls.append(1))
            try:
                a, goal, logits, details = model.outputs(q, images)
            finally:
                hook.remove()
            base = original.act(q, images)
            assert torch.equal(details["raw"], base)
            assert torch.equal(model(q, images, enabled_goals=[]), base)
            assert torch.equal(goal, original.goal(original.features(images)))
            assert torch.equal(a[~details["mask"]], base[~details["mask"]])
            assert a.shape == (1,50,7) and torch.isfinite(a).all() and torch.isfinite(logits).all()
        assert len(calls) == len(pairs)*len(CAMERAS)
        # Misalign only the direct visual path. Do not alter raw actions, goals or states.
        changed, correct = np.zeros(n, dtype=int), np.zeros(n+1, dtype=int)
        frames = 0
        for trial in protocol["validation_trials"]:
            data = load_data(run/"cache", [trial])
            maps = data["visual"][:, :n]
            def classify(x):
                return model.phase_head(data["q"], data["raw"], x)[:,0].argmax(-1)
            truth = data["phase"][:,0]
            pred = classify(maps)
            frames += len(truth)
            correct[0] += int((pred == truth).sum())
            for i in range(n):
                altered = maps.clone()
                altered[:,i] = maps[:,i].roll(len(truth)//2, 0)
                other = classify(altered)
                changed[i] += int((other != pred).sum())
                correct[i+1] += int((other == truth).sum())
        results[name] = dict(frozen_verified=True, disabled_exact=True, samples=len(pairs),
                             backbone_calls=len(calls), aligned=float(correct[0]/frames),
                             shifted=dict(zip(config["cameras"], (correct[1:]/frames).tolist())),
                             changed=dict(zip(config["cameras"], changed.tolist())))
        print(name, results[name], flush=True)
        del model
    (run/"checks.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    verify(parser.parse_args().run)
