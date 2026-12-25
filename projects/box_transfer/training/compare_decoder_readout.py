"""Offline comparison of the original and final-layer relative TCP ACT checkpoints."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from ensemble_reset import reset_ensemble
from phase_data import BASE, RUN, baseline_hash
from placement_inference_worker import load_model
from placement_matrix import REL_ACT
from relative_tcp import add_relative_chunks
from train_placement import ACT, act_inputs, build_policy, evaluate, make_batch, predict, read_trial


def read_json(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_config(before, after):
    for key in ("kind", "audit_sha256", "train_trials", "validation_trials", "initialization",
                "seed", "training_steps", "batch_size", "action_representation", "action_spec",
                "input_size_wh", "cameras", "fps"):
        if before[key] != after[key]:
            raise ValueError(f"Checkpoint mismatch: {key}")
    assert before['config'] == ACT and after['config'] == dict(ACT, decoder_readout='last')
    assert before['action_representation'] == "relative_tcp"
    assert sha(BASE/'audit.json') == before['audit_sha256']
    assert before['stats'].keys() == after['stats'].keys()
    for k, v in before['stats'].items():
        torch.testing.assert_close(v, after['stats'][k], rtol=0, atol=0)


def changed_counts(ck, initial):
    result = []
    for i in range(7):
        prefix = f'model.transformer.decoder.layers.{i}.'
        changes = [int((ck['weights'][k] != v).sum()) for k,v in initial.items() if k.startswith(prefix)]
        assert len(changes) == 18
        result.append(sum(changes))
    return result


def gradient_check(policy, stats, batch):
    """Use a training sample after evaluation. No optimizer steps."""
    policy.train()
    policy.zero_grad(set_to_none=True)
    torch.manual_seed(42)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        truth = (batch['action']-stats['action_mean'])/stats['action_std']
        loss = policy(*act_inputs(batch, stats), truth, batch['pad'])['loss']
    loss.backward()
    layers = policy.model.transformer.decoder.layers
    norms = [float(sum(p.grad.square().sum() for p in layer.parameters() if p.grad is not None).sqrt())
             for layer in layers]
    policy.zero_grad(set_to_none=True)
    policy.eval()
    return norms


@torch.inference_mode()
def score_sequence(policy, stats, ep, events):
    n = len(ep['action'])
    raw = []
    for i in range(0, n, 64):
        points = [(0, t) for t in range(i, min(i+64, n))]
        batch = make_batch({0:ep}, points, 'act')
        raw.append(predict('act', policy, batch, stats).cpu().numpy())
    err = np.concatenate(raw) - ep['relative_chunks']
    assert np.isfinite(err).all()
    valid = np.arange(n)[:,None] + np.arange(50) < n
    abs_err = np.abs(err[valid]).astype(np.float64)
    # Each prediction and expert action share the measured anchor. In translation
    # the difference of the absolute target ensembles equals the ensemble of errors.
    dx, dy = (reset_ensemble(err[:,:,axis]*1000) for axis in (0,1))
    op, push, clear, wait = [events[k] for k in ('open','push','clear','wait_for_box_to_settle')]
    assert 49 < op < push < clear < wait < n
    row = dict(frames=n, valid_steps=int(valid.sum()),
               position_axis_50_mm=float(abs_err[:,:3].mean()*1000),
               rotvec_axis_50_deg=float(np.rad2deg(abs_err[:,3:6]).mean()),
               gripper_50_mm=float(abs_err[:,6].mean()*1000),
               release_x_signed_mm=float(dx[op]), push_end_y_signed_mm=float(dy[clear-1]),
               release_x_mm=abs(float(dx[op])), push_end_y_mm=abs(float(dy[clear-1])),
               push_y_mm=float(abs(dy[push:clear]).mean()), push_frames=clear-push,
               clear_y_mm=float(abs(dy[clear:wait]).mean()), clear_frames=wait-clear)
    return row


def aggregate(rows):
    avg = {}
    for key in rows[0]:
        if key in ('frames','valid_steps','push_frames','clear_frames'):
            avg[key] = sum(row[key] for row in rows)
        else:
            weight = 'valid_steps' if '_50_' in key else {'push_y_mm':'push_frames',
                                                            'clear_y_mm':'clear_frames'}.get(key)
            avg[key] = float(np.average([row[key] for row in rows],
                                         weights=[row[weight] for row in rows] if weight else None))
    return avg


@torch.inference_mode()
def benchmark(roots, dataset, trials):
    """Paired batch-one latency with resident tensors, excluding camera, IPC and robot I/O."""
    models = {name:load_model('act-relative', folder/'best.pt') for name,folder in roots.items()}
    points = [(i,int(t)) for i in trials for t in np.linspace(0,len(dataset[i]['action'])-8,32)]
    batches = [make_batch(dataset,[pt],'act') for pt in points]
    times = {name:[] for name in models}
    for i,batch in enumerate(batches[:20]+batches):
        for name in list(models)[::(-1 if i%2 else 1)]:
            policy, stats = models[name]
            torch.cuda.synchronize()
            start = time.perf_counter()
            pred = predict('act',policy,batch,stats)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter()-start)*1000
            assert torch.isfinite(pred).all()
            if i >= 20:
                times[name].append(elapsed)
    return {k:dict(count=len(v),p50_ms=float(np.median(v)),p95_ms=float(np.percentile(v,95)))
            for k,v in times.items()}


def compare(run):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    roots = {'original':REL_ACT, 'last':run/'act'}
    ck = {k:torch.load(v/'best.pt', map_location='cpu', weights_only=True) for k,v in roots.items()}
    compare_config(ck['original'], ck['last'])
    assert sha(REL_ACT/'best.pt') == baseline_hash()
    torch.manual_seed(ck['original']['seed'])
    initial = {k:v.cpu().clone() for k,v in build_policy('act',ACT).state_dict().items()
               if k.startswith('model.transformer.decoder.layers.')}
    trials = ck['last']['validation_trials']
    samples = {r['trial']:r for r in read_json(BASE/'audit.json')['episodes']}
    labels = {r['trial']:r for r in read_json(RUN/'labels.json')}
    dataset = {}
    train_id = ck['last']['train_trials'][0]
    for i in [*trials,train_id]:
        assert samples[i]['source'] == labels[i]['source']
        ep = read_trial(BASE/'episodes'/samples[i]['hdf5'])
        add_relative_chunks(ep, 50)
        dataset[i] = ep
    training_batch = make_batch(dataset, [(train_id,t) for t in (20,350,900,1050)], 'act')
    report = dict(equal_metadata_and_stats=True, config=ck['last']['config'],
                  validation_trials=trials, gradient_trial=train_id)
    curves, per_trial = [], []
    for name, root in roots.items():
        model, stats = load_model('act-relative',root/'best.pt')
        decoder = model.model.transformer.decoder
        assert decoder.return_intermediate == (name == 'original') and len(decoder.layers) == 7
        metrics = evaluate('act',model,stats,dataset,trials,ck[name]['batch_size'])
        saved = read_json(root/'verified.json')
        assert saved['step'] == ck[name]['step']
        for key,value in metrics.items():
            np.testing.assert_allclose(value,saved[key],rtol=1e-5,atol=1e-6)
        history = [json.loads(line) for line in (root/'metrics.jsonl').read_text().splitlines()]
        scores = [row for row in history if 'normalized_mae' in row]
        assert [r['step'] for r in scores] == list(range(500,4001,500))
        assert min(scores,key=lambda r:r['normalized_mae'])['step'] == saved['step']
        curves.extend(dict(model=name,**row) for row in scores)
        rows = []
        for i in trials:
            row = score_sequence(model,stats,dataset[i],labels[i]['phase_ticks'])
            rows.append(row)
            per_trial.append(dict(model=name,trial=i,**row))
        changed = changed_counts(ck[name],initial)
        norms = gradient_check(model,stats,training_batch)
        expected = [True] + [name == 'last']*6
        assert [x > 0 for x in norms] == [x > 0 for x in changed] == expected
        report[name] = dict(sha256=sha(root/'best.pt'), selected_step=saved['step'],
                            validation_8=metrics, full=aggregate(rows), gradient_norms=norms,
                            changed_decoder_elements=changed)
        print(name, report[name], flush=True)
        del model, stats, decoder
    report["inference"] = benchmark(roots,dataset,trials)
    for filename, rows in [('per_trial.csv',per_trial),('curves.csv',curves)]:
        with (run/filename).open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (run/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    compare(parser.parse_args().run)
