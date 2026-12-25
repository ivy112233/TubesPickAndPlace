"""V8-C: fine-tune the V8-A shared head on target TCP Y minus measured TCP Y."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from phase_data import BASE, HORIZON, RUN
from relative_tcp import tcp_poses
from tcp_y_error import error_feature, remaining_mm
from train_continuous_y import prepare_shared
from train_phase_goal import read_split
from train_placement import load_checkpoint, normalized_goal_center
from train_visual_action import BLOCK, V5, blocks, fit
from train_visual_phase import visual_split

SOURCE = RUN.parent/'20261214_continuous_y_v8/A'
PARENT = SOURCE/'final.pt'


def audit_rows(ck):
    audit = (BASE/'audit.json').read_bytes()
    if hashlib.sha256(audit).hexdigest() != ck['audit_sha256']:
        raise ValueError("Episode audit differs from V8-A")
    return {r['trial']:r for r in json.loads(audit)['episodes']}


def centers(rows, ids, starts, n, device):
    uv = [normalized_goal_center(rows[k]['goal_xyxy'], rows[k]['source_size']) for k in ids]
    counts = np.diff(starts + [n])
    if list(counts) != [rows[i]['marked_training_frames'] for i in ids]:
        raise ValueError("Cache alignment mismatch")
    return torch.as_tensor(np.repeat(uv, counts, axis=0), device=device)


def fit_endpoint(rows, ids):
    """Use only observed TCP on the first clear frame of the training demonstrations."""
    labels = {r['trial']:r for r in json.loads((RUN/'labels.json').read_text())}
    design, joints = [], []
    for i in ids:
        row, label = rows[i], labels[i]
        with h5py.File(BASE/'episodes'/row['hdf5']) as f:
            assert row['source'] == label['source'] == f.attrs['source_episode']
            assert row['source_size'] == [640,480] and np.array_equal(row['goal_xyxy'],f.attrs['goal_bbox_xyxy_px'])
            design.append([1., *np.mean(np.reshape(row['goal_xyxy'], (2,2)), axis=0)])
            joints.append(f['observations/qpos'][label['phase_ticks']['clear'],:6])
    target = 1000*tcp_poses(np.array(joints))[0][:,1]
    coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank != 3 or not np.isfinite(coef).all():
        raise ValueError("Degenerate D455 to TCP Y calibration")
    return coef, float(np.mean(np.abs(design @ coef - target)))


def train(out, steps, seeds):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    model, stats, ck = load_checkpoint(PARENT)
    model.requires_grad_(False)
    ids = ck['train_trials']
    assert ck['validation_trials'] == [1,18,27,35,45] and sorted(ids+ck['validation_trials']) == list(range(1,51))
    assert not model.use_image and model.axis == 1 and model.selected == ('push','clear')
    manifest = json.loads((V5/'cache/source.json').read_text())
    assert manifest['audit'] == ck['audit_sha256'] and manifest['parent_sha256'] == ck['v3b_sha256']
    rows = audit_rows(ck)
    coef, mae = fit_endpoint(rows, ids)
    coef_uv = torch.tensor(coef * [1,640,480],dtype=torch.float32)
    starts = []
    data = read_split(RUN/'cache',ids,starts)
    data['visual'] = visual_split(V5/'cache',ids)[:,:1].contiguous()
    cfg = ck['config']['visual_action']
    inputs = prepare_shared(model,data,cfg)
    uv = centers(rows,ids,starts,len(data['q']),data['q'].device)
    measured = data['q'] * stats['qpos_std'] + stats['qpos_mean']
    inputs['goal'] = error_feature(remaining_mm(measured,uv,coef_uv.cuda()))
    ticks = blocks(data['phase'][:,0], starts, model.selected_ids, HORIZON, BLOCK)
    target = (data['expert'][...,1]-stats['action_mean'][1])/stats['action_std'][1]-inputs['base']
    scales = model.visual_action.scale.detach().clone()
    active = inputs['active'][:,0]
    protocol = dict(name='V8-C', parent=str(PARENT.relative_to(RUN.parent)),
                    parent_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),
                    train_trials=ids,validation_trials=ck['validation_trials'],steps=steps,seeds=seeds,
                    selected_seed=seeds[0],blocks_per_batch=8,ticks_per_block=BLOCK,
                    input='asinh((target_tcp_y_mm - measured_tcp_y_mm)/5)',
                    reference='observations/qpos at clear onset',coef_px_mm=coef.tolist(),
                    train_fit_mae_mm=mae,frames=int(active[:,0].sum()),active_steps=int(active.sum()),
                    init='per-seed V8-A, reset former D column to zero', original_route='D')
    print(json.dumps(protocol),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2,allow_nan=False))
    dest=out/'C'
    dest.mkdir()
    for seed in seeds:
        source = torch.load(SOURCE/f'head_{seed}.pt',map_location='cpu',weights_only=True)
        if seed == ck['seed']:
            assert all(torch.equal(source[k],v.cpu()) for k,v in model.visual_action.state_dict().items())
        # Layout: grid embedding, normalized qpos, one scalar, original Y chunk.
        source['branches.0.0.weight'][:,-HORIZON-1].zero_()
        head = fit(inputs,target,scales,ticks,seed,steps,False,initial=source)
        params = {k:v.cpu() for k,v in head.state_dict().items()}
        torch.save(params,dest/f'head_{seed}.pt')
        if seed == seeds[0]:
            weights = dict(ck['weights'])
            weights.update({'visual_action.'+k:v for k,v in params.items()})
            saved = dict(ck,config=dict(ck['config'],visual_action=dict(cfg,tcp_y_error=True)),
                         stats=dict(ck['stats'],push_end_y_coef_mm=coef_uv),weights=weights,
                         v8a_sha256=protocol['parent_sha256'],seed=seed,training_steps=steps,step=steps,
                         initialization='v8a_reset_D_column',experiment='V8-C')
            torch.save(saved,dest/'final.pt')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run',type=Path,required=True)
    cli.add_argument('--steps',type=int,default=2000)
    args=cli.parse_args()
    if args.steps<1 or (args.run/'protocol.json').exists() or (args.run/'C').exists():
        cli.error("Use a new directory and positive update count")
    train(args.run,args.steps,[42,43,44])
