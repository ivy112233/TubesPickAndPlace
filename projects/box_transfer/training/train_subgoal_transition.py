"""Train only an offline completion head. No robot I/O or updates to ACT checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from multistage_fsm import fit_references
from relative_tcp import tcp_poses
from subgoal_transition import TransitionHead, histories, LAGS
from train_multistage import BASE, V2_RUN, V2_STAGES, audit_segments
from tube_box_transfer.policy.multistage import EventFSM

OUT = V2_RUN.parent/'20261215_multistage_v3_transition'


def read_data():
    digest, train, val, rows = audit_segments(V2_STAGES)
    source = json.loads((V2_RUN/'protocol.json').read_text())
    ref = fit_references(BASE/'episodes', rows, train)
    if (digest != source['audit_sha256'] or train != source['train_trials'] or val != source['validation_trials']
            or hashlib.sha256(json.dumps(rows, indent=2).encode()).hexdigest() != source['segments_sha256']
            or ref != json.loads((V2_RUN/'feedback.json').read_text())['reference']):
        raise ValueError("Changed V2 data or references")
    data = {}
    for row in rows:
        with h5py.File(BASE/'episodes'/row['hdf5']) as f:
            q = f['observations/qpos'][:]
            goal = f.attrs['goal_bbox_xyxy_px'].reshape(2, 2).mean(0)
        xyz, quat = tcp_poses(q[:, :6])
        pose = np.column_stack((xyz, q[:, 6])) * 1000
        data[row['trial']] = dict(row=row, poses=pose, quat=quat, goal=goal, x=EventFSM(ref, goal).x)
    return source, ref, data


def examples(data, ids, device, augment=False):
    batches, events = [], []
    offset = 0
    for i in ids:
        ep = data[i]
        a, b = [ep['row']['windows'][s][0] for s in ('reposition', 'push')]
        speeds = [1., .7, .87, 1.13, 1.35, 1.5] if augment else [1.]
        for speed in speeds:
            idx = np.floor(np.arange(0, len(ep['poses']), speed)).astype(int).clip(max=len(ep['poses'])-1)
            batches.append(histories(ep['poses'][idx], ep['x']))
            first, second = np.searchsorted(idx, [a, b])
            events.extend([(offset, offset+first, 0), (offset+first, offset+second, 1)])
            offset += len(idx)
    return torch.tensor(np.concatenate(batches), device=device), torch.tensor(events, device=device)


def augmented_batch(x, start, end, stage):
    """Train on stationary prefixes, varying speeds and early arrival at the next head."""
    idx = start + ((end-start)*torch.rand_like(end, dtype=torch.float32)).long()
    # Supervise a short completion interval. Hold out the ambiguous preceding frames.
    idx = torch.minimum(idx, end-15)
    idx[:32] = end[:32] - torch.randint(0, 9, (32,), device=x.device)
    idx[32:72] = end[32:72] - torch.randint(15, 85, (40,), device=x.device)
    # A slightly early switch must not make the second goal look complete.
    idx[72:96] = start[72:96] - stage[72:96]*torch.randint(0, 81, (24,), device=x.device)
    batch = x[idx]
    # Append a pause at the last observed pose without borrowing future measurements.
    length = batch.size(1)
    extra = torch.randint(0, length+1, (len(idx), 1), device=x.device)
    extra[::2] = 0
    positions = torch.arange(length, device=x.device)[None] + extra
    batch = batch.gather(1, positions.clamp(max=length-1).unsqueeze(2).expand_as(batch))
    batch[:, :, 4:].masked_fill_((positions >= length).unsqueeze(-1), 0.)
    return batch, (idx >= end-8).float()


def train(out, steps, seed, augment=False):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    source, ref, data = read_data()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x, events = examples(data, source['train_trials'], device, augment)
    model = TransitionHead().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00005)
    out.mkdir(parents=True, exist_ok=False)
    config = {k: source[k] for k in ('train_trials','validation_trials','audit_sha256','segments_sha256')}
    config.update(seed=seed, steps=steps, lags=LAGS, batch=128, positive='first next ACT tick',
                  negatives='1/4 preceding 40 ticks, 1/2 uniform before event', reference=ref)
    if augment:
        config.update(augment=True, positive='[-8,0] around first next ACT tick',
                      negatives='uniform, [-84,-15], early arrival', speeds=[1.,.7,.87,1.13,1.35,1.5])
    (out/'protocol.json').write_text(json.dumps(config, indent=2))
    for step in range(steps):
        start, end, stage = events[torch.randint(len(events), (128,), device=device)].T
        if augment:
            batch, labels = augmented_batch(x, start, end, stage)
        else:
            idx = start + ((end-start)*torch.rand(128, device=device)).long()
            idx[:32] = end[:32]
            idx[32:64] = end[32:64] - torch.randint(1, 41, (32,), device=device)
            batch, labels = x[idx], (idx == end).float()
        loss = F.binary_cross_entropy_with_logits(model(batch, stage), labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if (step+1) % 250 == 0:
            print(step+1, float(loss.detach()), flush=True)
    torch.save(model.cpu().state_dict(), out/'transition.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--steps', type=int, default=1500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--augment', action='store_true')
    args = parser.parse_args()
    train(args.out, args.steps, args.seed, args.augment)
