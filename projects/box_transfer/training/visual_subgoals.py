"""Causal per-frame D455 subgoals for multi-ACT V4. No device access."""
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from tube_box_transfer.placement_vision import lid_contours

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'output/placement_policies/20261215_multistage_v4_visual'
KEYS = ROOT/'output/placement_validation/diagnostics/20261215_visual_subgoals'
STAGES = ('carry', 'reposition', 'push')


def detect(frame):
    """Use only the unmarked frame. Exclude the fixture and the left storage area."""
    candidates = []
    for _, (x,y,r,b), contour in lid_contours(frame):
        if not (76 <= (x+r)/2 <= 333 and 20 <= (y+b)/2 <= 456 and 65 <= min(r-x,b-y)
                and max(r-x,b-y) <= 173 and y > 1):
            continue
        m = cv2.moments(contour)
        angle = (cv2.minAreaRect(contour)[2]+45) % 90-45
        candidates.append([m['m10']/m['m00']+.5, m['m01']/m['m00']+.5, angle, 1.])
    return candidates[0] if len(candidates)==1 else [0.,0.,0.,0.]


def extract(row):
    from export_placements import at, stream
    import h5py
    folder = ROOT/'datasets/place_on_table'/row['source']
    with h5py.File(ROOT/'output/placement_policies/20261211_1412/episodes'/row['hdf5']) as f:
        times = f['time_ns'][:]
    ids = at(stream(folder/'global_d455.frames.csv', ('video_index',), True), times)[:,0].astype(int)
    cap = cv2.VideoCapture(str(folder/'global_d455.mp4'))
    n = -1
    values = []
    for index in ids:
        if n != index:
            while n < index:
                if not cap.grab():
                    raise ValueError(folder)
                n += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(folder)
            result = detect(frame)
        values.append(result)
    cap.release()
    return row['trial'], np.array(values,dtype='f'), ids


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    cv2.setNumThreads(1)
    rows = json.loads((OUT.parent/'20261215_multistage_v2_retreat/segments.json').read_text())
    folder = OUT/'observations'
    folder.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i, obs, ids in pool.map(extract,rows):
            np.savez_compressed(folder/f'{i}.npz', box=obs, frame=ids)
            print(i,len(obs),round(float(obs[:,3].mean()),3),flush=True)


def fit_mapping(train_ids):
    """Fit only on training examples. Never request a demonstration's future image at inference."""
    import csv
    with (KEYS/'frames.csv').open() as f:
        rows = list(csv.DictReader(f))
    mapping = {}
    for event in ('before_release', 'g1_exit', 'g2_ready'):
        samples = [r for r in rows if r['event']==event and r['split']=='train']
        if sorted(int(r['trial']) for r in samples) != sorted(train_ids):
            raise ValueError('Subgoal split mismatch')
        values = np.array([[r[k] for k in ('target_u','target_v','box_u','box_v')]
                           for r in samples], dtype=float)
        design = np.c_[np.ones(len(values)), values[:,:2]]
        coef, _, rank, _ = np.linalg.lstsq(design, values[:,2:], rcond=None)
        if rank != 3 or not np.isfinite(coef).all():
            raise ValueError('Invalid visual subgoal mapping')
        mapping[event] = coef.tolist()
    return mapping


CHANNELS = ['visible','error_u','error_v','sin4theta','cos4theta','motion_u','motion_v',
            'goal_u','goal_v','tcp_x_error','relative_x','relative_y','push_rx','push_ry','push_rz']


def features(name, pose, quat, box, goal, ref, mapping):
    """Encode target minus measurement. Relative XY is a local estimate about taught contact."""
    xyz = np.asarray(pose)[:,:3]
    if len(xyz)!=len(box) or not np.isfinite(box).all():
        raise ValueError('Inconsistent D455 observations')
    visible = box[:,3]>0
    uv = box[:,:2]
    angle = np.deg2rad(box[:,2]*4)
    at_goal = np.r_[1.,goal]
    desired = {k:at_goal @ c for k,c in mapping.items()}
    if name == 'carry':
        # Use observed opening to move from pre-release to post-release reference.
        target = np.where((pose[:,3:4]>=80), desired['g1_exit'], desired['before_release'])
    elif name == 'reposition':
        target = desired['g2_ready']
    elif name == 'push':
        target = goal
    else:
        raise ValueError(name)
    err = np.arcsinh((target-uv)/6.)/2
    previous = np.maximum(0,np.arange(len(box))-3)
    speed = np.arcsinh((uv-uv[previous])/3.)
    speed[~visible[previous]]=0
    # The fitted pixel-to-robot Jacobian is an approximation at table height.
    x = (at_goal @ ref['coef_mm'])[0]
    contact = np.array([x,ref['contact']['yz_mm'][0]])
    relative = contact+(uv-desired['g2_ready']) @ np.array(ref['coef_mm'])[1:]-xyz[:,:2]
    rot = (Rotation.from_quat(ref['contact']['quat']).inv()*Rotation.from_quat(quat)).as_rotvec()
    result = np.column_stack((visible, err, np.sin(angle),np.cos(angle),speed,
                              np.broadcast_to((np.asarray(goal)-[160,200])/80,uv.shape),
                              np.arcsinh((x-xyz[:,0])/8.)/2, np.arcsinh(relative/8.)/2, rot))
    result[~visible,1:7]=0
    result[~visible,10:12]=0
    if result.shape!=(len(xyz),len(CHANNELS)) or not np.isfinite(result).all():
        raise ValueError('Invalid visual features')
    return result.astype('f')
