"""Score transition timing and Y actions using the same gates and position ensemble as V3-B."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_withdrawal import ensemble_error
from phase_transition import PhaseTransition, history_indices, observation, reroute
from relative_tcp import tcp_poses
from replay_template_act import TRACES
from replay_withdrawal import ensemble_delta
from train_phase_transition import V3, RUN, PHASES, frozen, read_split

CLEAR, PUSH = PHASES.index("clear"), PHASES.index("push")


def first(mask, count=1):
    found = np.flatnonzero(np.convolve(mask.astype(int), np.ones(count), mode="valid") == count)
    return int(found[0]) if found.size else None


def outputs(model, stats, data, heads):
    q, raw, marker = [data[k] for k in ("q", "raw", "marker")]
    goal, _, _, baseline = model.heads(q, raw, marker)
    features = observation(q, raw, goal, baseline)
    for name, (head, window) in heads.items():
        logits = baseline
        if head is not None:
            idx = history_indices([0], len(q), window, q.device)
            logits = torch.cat([head(features[i]) for i in idx.split(256)])
        a, p, mask = reroute(model, q, raw, goal, logits)
        if not torch.equal(a[~mask], raw[~mask]) or not torch.isfinite(a).all():
            raise ValueError("Invalid action")
        action = a*stats["action_std"] + stats["action_mean"]
        yield name, action.cpu().numpy(), p.cpu().numpy(), mask.cpu().numpy()


def demonstration(data, action, phase, mask):
    labels = data["phase"].cpu().numpy()
    truth = labels[:, 0]
    clear = truth == CLEAR
    ticks = np.flatnonzero(clear)
    active = (phase[:, 0] == CLEAR) & mask[:, 0, 1]
    prefix = np.logical_and.accumulate(labels == labels[:, :1], axis=1)
    valid = labels >= 0
    wrong = mask.any(-1) & ((phase != labels) | ~prefix) & valid
    error = (action - data["expert"].cpu().numpy()) * 1000
    y = error[..., 1]
    def delay(condition):
        t = first(condition)
        return None if t is None else int(t - ticks[0])
    return dict(frames=len(truth), correct=int((phase[:, 0] == truth).sum()),
                class_delay=delay(phase[:, 0] == CLEAR), gate_delay=delay(active),
                early_active=int(active[:ticks[0]].sum()), missed=int((clear & ~active).sum()),
                clear_frames=len(ticks), wrong_steps=int(wrong.sum()),
                wrong_current=int(wrong[:, 0].sum()),
                wrong_carry=int((wrong & (phase[:, :1] == PHASES.index("carry"))).sum()),
                wrong_push=int((wrong & (phase[:, :1] == PUSH)).sum()),
                wrong_clear=int((wrong & (phase[:, :1] == CLEAR)).sum()),
                clear_prefix_abs=abs(y[clear[:, None] & prefix]),
                clear_ensemble_abs=abs(ensemble_error(y, ticks)),
                push_ensemble_abs=abs(ensemble_error(y, np.flatnonzero(truth == PUSH))),
                xyz_abs=abs(error[:, :, :3][valid]).mean(1))


def aggregate(rows):
    first_row = next(iter(rows.values()))
    result = {}
    for k, v in first_row.items():
        values = [r[k] for r in rows.values()]
        if k.endswith("_abs"):
            result[k[:-4]+"_mm"] = float(np.concatenate(values).mean())
        elif k.endswith("_delay"):
            result[k] = values
        else:
            result[k] = sum(values)
    result["accuracy"] = result["correct"]/result["frames"]
    result["per_trial_ensemble_mm"] = {i: float(r["clear_ensemble_abs"].mean()) for i,r in rows.items()}
    return result


def recording(base, action, phase, mask, events):
    _, _, push, closest, peak = events
    y = tcp_poses(base["state"][:, :6])[0][:, 1]*1000
    dy = action[..., 1]*1000
    ensemble = ensemble_delta(y, dy)
    delta = ensemble - ensemble_delta(y, base["pred"][..., 1]*1000)
    clear = phase[:, 0] == CLEAR
    active = clear & mask[:, 0, 1]
    current = np.arange(len(y))
    def negative(signal):
        return first((current >= closest) & (signal < 0), 30)
    stats = dict(first_clear=first(clear), first_clear_after_push=first(clear & (current >= push)),
                 first_active=first(active), first_active_after_push=first(active & (current >= push)),
                 early_active=int(active[:closest].sum()), near_active=int(active[closest:peak].sum()),
                 peak_to_end_active=int(active[peak:].sum()),
                 push_after_clear=int(((phase[1:, 0] == PUSH) & clear[:-1]).sum()),
                 negative30=negative(ensemble), first_step_negative30=negative(dy[:, 0]),
                 forward_near=int((ensemble[closest:peak] > 0).sum()),
                 first_step_forward_near=int((dy[closest:peak, 0] > 0).sum()),
                 forward_after_peak=int((ensemble[peak:] > 0).sum()),
                 final100_mean_mm=float(ensemble[-100:].mean()),
                 final100_active=int(active[-100:].sum()),
                 max_abs_delta_mm=float(abs(delta).max()),
                 min_delta_near_mm=float(delta[closest:peak].min()),
                 max_delta_near_mm=float(delta[closest:peak].max()))
    return stats, np.column_stack([current, phase[:, 0], active, mask[:, 0, 1], dy[:, 0], ensemble, delta])


@torch.inference_mode()
def evaluate(out):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model, stats, ck, digest = frozen()
    info = json.loads((out/"protocol.json").read_text())
    assert info["parent_sha256"] == digest and info["validation_trials"] == ck["validation_trials"]
    heads = {"V3-B": (None, 1)}
    for window in info["windows"]:
        for seed in info["seeds"]:
            key = f"history{window}_{seed}"
            saved = torch.load(out/f"{key}.pt", weights_only=True, map_location="cpu")
            assert saved["parent_sha256"] == digest and (saved["window"], saved["seed"]) == (window, seed)
            head = PhaseTransition(**saved["dimensions"])
            head.load_state_dict(saved["weights"])
            heads[key] = (head.cuda().eval(), window)
    val = {k: {} for k in heads}
    for trial in info["validation_trials"]:
        data = read_split(RUN/"cache", [trial])
        for name, a, phase, mask in outputs(model, stats, data, heads):
            val[name][trial] = demonstration(data, a, phase, mask)
    result = {k: aggregate(v) for k,v in val.items()}
    for k, r in result.items():
        print(k, r["gate_delay"], r["wrong_steps"], r["clear_ensemble_mm"], flush=True)
    (out/"validation.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    reports = {}
    for trace, events in TRACES.items():
        saved = torch.load(out/f"{trace}.pt", weights_only=True, map_location="cpu")
        assert saved["trace"] == events[0] and saved["parent_sha256"] == digest
        data = {k:v.cuda() for k,v in saved["data"].items()}
        with np.load(V3/f"V3-B/recordings/{trace}.npz") as cached:
            base = dict(cached)
        reports[trace] = {}
        for key, a, phase, mask in outputs(model, stats, data, heads):
            if key == "V3-B":
                assert np.array_equal(phase, base["phase"]) and np.array_equal(mask, base["mask"])
                np.testing.assert_allclose(a, base["pred"], atol=1e-6, rtol=0)
            reports[trace][key], table = recording(base, a, phase, mask, events)
            np.savetxt(out/f"{trace}_{key}.csv", table, delimiter=",", fmt="%.7g", comments="",
                       header="tick,phase,clear_active,y_active,first_y_mm,ensemble_y_mm,change_vs_v3b_mm")
            print(trace, key, reports[trace][key], flush=True)
    (out/"replay.json").write_text(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    evaluate(parser.parse_args().run)
