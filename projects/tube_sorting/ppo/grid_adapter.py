"""Grid02 observation registration and action mapping."""
from __future__ import annotations
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

ROOT = Path(__file__).resolve().parent
from .control import TIP, speed, LOCAL_SPEED, TRANSFER_SPEED
from .policy import require, digest, rgb
from .replay import require_reference, A, PAIR, DATA, table, pair_frames, frames, save, encode
from .vision import read, Survey, CALIBRATION, wrist, HAND_EYE
from .station import archive_settings as settings
from tube_sorting.common.kinematics.model import PiperModel
from tube_sorting.common.motion.service import Transport
from tube_sorting.common.calibration.camera.transforms import from_pose
from tube_sorting.common.kinematics.kinematics import rotation_error_rad
from tube_sorting.common.workflow.central_hover import _linear_plan
from .grid_input import H, inputs

from .weights import load
# Optical survey and nominal AG4/BE4 centers in V5 world millimetres.
SURVEY = np.asarray(CALIBRATION["policy"]["survey_mm_mrad"], float)
SIM = rgb.policy_xy_mm(PAIR)
# Commissioned V4 references are used to veto unexpected movement of the racks.
DRY_Z = .285
RACK_DRIFT_LIMIT_M = .003
RELATIVE_RACK_DRIFT_LIMIT_M = .002
BASIS = np.array([[0.,1.],[-1.,0.]])
DOWN = np.array([-np.pi,0.,-np.pi/2])
def wrap(x):
    return (np.asarray(x)+np.pi)%(2*np.pi)-np.pi

def centers(survey):
    pts=[]
    for key in PAIR:
        p=survey.slots[key[0]][wrist.NAMES.index(key[1:])]
        pts.append((survey.poses[key[0]]@np.r_[p,1.])[:3])
    return np.asarray(pts)

def archive_calibration() -> dict:
    return read(ROOT / "calibration/registration.json")


def recorded(out):
    calibration = archive_calibration()
    for name in ('A/arm_state.csv','A/side_d415.mp4','A/handeye.json',
                 'A/wrist_d435.intrinsics.json','A/side_d415.intrinsics.json'):
        require(digest(DATA/name)==calibration['hashes'][name],'A recording changed '+name)
    folder=A/'hover/destination/observation'
    frame=read(folder/'frame.json')
    w,s,states=map(table,('wrist_d435.frames','side_d415.frames','arm_state'))
    i,=[i for i,f in enumerate(w) if int(f['frame_number'])==frame['image_frame_number']]
    pair=pair_frames([i],w,s,states)[i]
    image=folder/'wrist_original.png'
    require(digest(image)==frame['image']['sha256'] and frame['quality']['stationary'],'Unverified survey')
    left=cv2.cvtColor(cv2.imread(str(image)),cv2.COLOR_BGR2RGB)
    side=frames('side_d415',{pair['side_index']})[pair['side_index']]
    survey=Survey(PAIR,read(A/'wrist_d435.intrinsics.json'),read(A/'side_d415.intrinsics.json'))
    marks=survey.register(left,side,frame['T_base_flange'],out)
    obs=frame['feedback'][0]
    anchor=np.array([read(A/'hover/pick/aligned_grasp_pose.json')['tcp_pose'][:2],
                     read(A/'hover/destination/aligned_pose.json')['flange_pose_m_rad'][:2]])
    hist=np.array([calibration['events'][k]['flange_m'][:2] for k in ('after_close','at_upright')])
    require(np.linalg.norm(anchor-hist,axis=1).max()<.0015,'Unexpected taught flange center')
    ref=dict(rack=centers(survey),anchor=anchor,marks=marks,observation=obs,
             width=pair['width_m'],timestamps=pair)
    save(out/'recorded.json',ref)
    return survey,ref

def verify_start(cfg,pose,q,width):
    require(np.isfinite(width) and -.001<=width<=.012,
            'Verify empty jaw at observation, maximum width 12 mm')
    verify_observation_pose(cfg, pose, q)


def verify_observation_pose(cfg, pose, q) -> None:
    seed = cfg['survey_seed']
    distance_m = np.linalg.norm(pose[:3]-np.array(seed['tcp_pose'][:3]))
    angle_rad = rotation_error_rad(pose[3:], seed['tcp_pose'][3:])
    joint_rad = np.max(np.abs(q-np.array(seed['joint_rad'])))
    require(distance_m <= .002 and angle_rad <= .012 and joint_rad <= .009,
            f'观察位 3 到位检查未通过，位置差 {1000*distance_m:.3f}/2 mm，'
            f'姿态差 {angle_rad:.5f}/0.012 rad，最大关节差 {joint_rad:.5f}/0.009 rad')

class RackDriftError(ValueError):
    """Expose the failed geometry without returning a usable mapping."""

    def __init__(self, report: dict):
        self.report = report
        super().__init__("Rack drift from commissioned survey. " + report["summary"])


def check_rack_drift(delta: np.ndarray, limit_m: float, *, reference_only: bool = False,
                     relative_limit_m: float = RELATIVE_RACK_DRIFT_LIMIT_M,
                     report_only: bool = False, pair: tuple[str, str] = PAIR) -> dict:
    """Compare each anchor and their full 3D separation with the commissioned pair."""
    require(delta.shape == (2, 3) and np.isfinite(delta).all(),
            "Rack drift from commissioned survey. 架体偏移数据无效")
    distances = np.linalg.norm(delta, axis=1)
    difference = delta[0] - delta[1]
    relative = np.linalg.norm(difference)
    absolute_ok = distances.max() <= limit_m
    # In source-only mode the reference height is not a placement target.
    # Allow only the part of BE4's Z displacement that increases separation.
    # Never modify measured centres, AG4 height, XY or either absolute test.
    checked = difference.copy()
    if reference_only:
        from tube_sorting.common.vision.observation.rack_refinement import REFERENCE_Z_ALLOWANCE_MM
        if difference[2] * delta[1, 2] < 0:
            allowance_m = min(REFERENCE_Z_ALLOWANCE_MM * .001, abs(delta[1, 2]), abs(difference[2]))
            checked[2] -= np.copysign(allowance_m, difference[2])
    checked_relative = np.linalg.norm(checked)
    require(np.isfinite(relative_limit_m) and relative_limit_m > 0., "Invalid relative rack drift limit")
    relative_ok = checked_relative < relative_limit_m
    detail = (f"，BE4 高度容差计入后 {checked_relative*1000:.3f} mm" if reference_only else "")
    summary = (f"{pair[0]} 偏移 {distances[0]*1000:.3f} mm，"
               f"{pair[1]} 偏移 {distances[1]*1000:.3f} mm（各须 ≤ {limit_m*1000:g} mm），"
               f"两处偏移向量之差 {relative*1000:.3f} mm{detail}"
               f"（须 < {relative_limit_m*1000:g} mm），"
               f"其中 ΔZ={difference[2]*1000:+.3f} mm")
    if report_only:
        summary = "仅记录，" + summary.replace("须", "参考")
    report = dict(pair=pair, delta_xyz_mm=delta*1000, distances_mm=distances*1000,
                  absolute_limit_mm=limit_m*1000, absolute_ok=bool(absolute_ok),
                  difference_xyz_mm=difference*1000, relative_mm=relative*1000,
                  relative_limit_mm=relative_limit_m*1000,
                  relative_ok=bool(relative_ok), summary=summary)
    if reference_only:
        report.update(reference_only=True, reference_z_allowance_mm=REFERENCE_Z_ALLOWANCE_MM,
                      reference_z_used_mm=abs(difference[2] - checked[2])*1000,
                      checked_relative_mm=checked_relative*1000)
    if report_only:
        report.update(report_only=True, slot_ok=dict(zip(pair, (distances <= limit_m).tolist())))
    elif not (absolute_ok and relative_ok):
        raise RackDriftError(report)
    return report


class Mapping:
    """Map the measured survey, tool lever and two visual centers into the raised dry workspace."""
    def __init__(self, survey, ref, origin, *, rack_drift_limit_m=RACK_DRIFT_LIMIT_M,
                 reference_only=False, relative_limit_m=RELATIVE_RACK_DRIFT_LIMIT_M,
                 report_drift_only=False):
        if "live_cells_m" in ref:
            self.xy = ref["sim_xy"].copy()
            self.real = ref["live_cells_m"][:, :2].copy()
        else:
            delta=centers(survey)-np.array(ref['rack'])
            self.rack_drift = check_rack_drift(delta, rack_drift_limit_m, reference_only=reference_only,
                                               relative_limit_m=relative_limit_m, report_only=report_drift_only)
            self.xy=SIM+(1000*delta[:,:2])@BASIS
            self.real=np.array(ref['anchor'])+delta[:,:2]
        self.view = np.r_[self.xy.ravel(), survey.marks.uv.ravel(), 0.]
        a=self.xy[1]-self.xy[0]
        b=self.real[1]-self.real[0]
        self.M=np.array([[b[0],-b[1]],[b[1],b[0]]])@np.linalg.inv(np.array([[a[0],-a[1]],[a[1],a[0]]]))
        require(np.linalg.norm(self.M*1000-BASIS)<.055,'Inconsistent planar registration')
        self.origin=origin.copy()
        self.obs_offset=wrap(origin[3:]-DOWN)-SURVEY[3:]*.001
        self.shift=origin[:3]+from_pose(origin)[:3,:3]@TIP-self.pinch(SURVEY)
        require(.66<wrap(origin[3:]-DOWN)[0]<.85 and np.linalg.norm(self.shift)<.12,'Survey pose mismatch')

    @staticmethod
    def compression(w):
        # Keep the dry low point above the racks, compress the first 60 mm
        # of lift near vertical to stay on the reachable V4 joint branch.
        return .70*(1.-np.clip(w,0.,1.))**2

    def pinch(self,u):
        h=u[2]-882.
        h-=self.compression(u[3]/SURVEY[3])*np.clip(h,0.,60.)
        return np.r_[self.real[0]+self.M@(u[:2]-self.xy[0]),DRY_Z-TIP[2]+.001*h]

    def offset(self,w):
        # Fade out the observation-height correction earlier to keep joint 4 off its stop.
        return self.shift*np.array([w,w,w*w])

    def target(self,a):
        w=a[3]/SURVEY[3]
        ang=wrap(DOWN+a[3:6]*.001+w*self.obs_offset)
        return np.r_[self.pinch(a)+self.offset(w)-Rotation.from_euler('xyz',ang).as_matrix()@TIP,ang]

    def measured(self,pose):
        angles=wrap(pose[3:]-DOWN)
        w=angles[0]/wrap(self.origin[3:]-DOWN)[0]
        p=pose[:3]+from_pose(pose)[:3,:3]@TIP-self.offset(w)
        h=(p[2]-DRY_Z+TIP[2])*1000.
        c=self.compression(w)
        h+=c*np.clip(h/(1.-c),0.,60.)
        return np.r_[self.xy[0]+np.linalg.solve(self.M,p[:2]-self.real[0]),
                     882.+h,1000*(angles-w*self.obs_offset)]

def guard_pose(p,measured=False):
    pad=.003 if measured else 0.
    require(np.shape(p)==(6,) and np.isfinite(p).all() and
            .156-pad<=p[0]<=.329+pad and -.091-pad<=p[1]<=.144+pad and
            .284-pad<=p[2]<=.526+pad, 'Dry workspace violation '+str(p))
    d=wrap(p[3:]-DOWN)
    require(-.026<=d[0]<=.83 and abs(d[1])<.17 and abs(d[2])<.12,'Outside dry angle envelope')
    require(np.linalg.norm(d)<.045+4.7*max(0.,p[2]-.296+pad),'Tilt outside high approach')
    tip=p[:3]+from_pose(p)[:3,:3]@TIP
    require(tip[2]>=.168,'Insufficient tool clearance')

def guard_raw(a):
    require(a.shape==(7,) and np.isfinite(a).all() and
            np.all(a>=[104.,-116.,881.5,-3.,-35.,-30.,6.95]) and
            np.all(a<=[318.,-22.,1106.,552.,140.,60.,8.45]),'Actor out of range '+str(a))

def precheck(transport,p,q,goal):
    guard_pose(p,True)
    guard_pose(goal)
    plan=_linear_plan(transport,p,q,goal,keep_vertical=False)
    for x in plan['tcp_path']:
        guard_pose(np.asarray(x),True)
    path=np.vstack((q,np.asarray(plan['joint_path'])))
    require(np.isfinite(path).all() and np.max(np.abs(np.diff(path,axis=0)))<.09 and
            plan['minimum_joint_limit_margin_rad']>.008,'Joint margin or continuity')
    return plan

@torch.inference_mode()
def policy_step(actor,mapping,k,p,q,width,last):
    tcp=mapping.measured(p)
    # V4 settles each command before resampling. The physical dry jaw remains stationary.
    x=inputs(k,mapping.view,q,np.zeros(6),float(np.clip(width*1000,7.,8.4)),tcp,last)
    a=actor(torch.from_numpy(x[None]))[0].numpy()
    guard_raw(a)
    goal=mapping.target(a)
    guard_pose(goal)
    return x,a,goal

def distance(p,t):
    return np.linalg.norm(p[:3]-t[:3]),rotation_error_rad(p[3:],t[3:])

def segment_speed(k,start,end):
    level=(min(start[2],end[2])>=.299 and abs(start[2]-end[2])<.0025
           and max(np.linalg.norm(wrap(p[3:]-DOWN)) for p in (start,end))<.02)
    return speed(TRANSFER_SPEED,transfer=True) if 170<=k<=375 and level else speed(LOCAL_SPEED)

def preview(cfg,actor,mapping,p,q,width,out):
    verify_start(cfg,p,q,width)
    engine=Transport(PiperModel(cfg),cfg)
    last=np.r_[SURVEY,8.4]
    commands=[]
    actions=[]
    goals=[]
    with (out/'actions.jsonl').open('x') as log:
        for k in range(H):
            x,a,goal=policy_step(actor,mapping,k,p,q,width,last)
            require(np.max(np.abs(mapping.measured(goal)-a[:6]))<1e-5,'Dry mapping inverse failed')
            actions.append(a)
            goals.append(goal)
            last=a
            d,r=distance(p,goal)
            emit=d>=.012 or r>=.055 or (k in (89,180,375,458,496) and d>.003)
            if emit:
                require(d<=.025 and r<.11,'Dry step too large')
                plan=precheck(engine,p,q,goal)
                q=np.asarray(plan['joint_path'][-1])
                pct=segment_speed(k,p,goal)
                p=goal.copy()
                commands.append(dict(k=k,pose=p,q=q,margin=plan['minimum_joint_limit_margin_rad'],pct=pct))
            log.write(encode(dict(k=k,obs=x,action=a,goal=goal,emit=bool(emit)))+'\n')
    a=np.stack(actions)
    g=np.stack(goals)
    for at,i in ((89,0),(458,1)):
        require(np.linalg.norm(g[at,:2]-mapping.real[i])<.001 and .284<g[at,2]<.287,'Missed dry center')
    require(a[0,6]>8.3 and a[90,6]<7.1 and a[465,6]>8.3 and
            np.max(a[95:456,6])<7.1 and g[-1,2]>.291 and
            np.min(g[175:350,2])>.300 and np.max(np.linalg.norm(np.diff(g[:,:3],axis=0),axis=1))<.014,
            'Dry transfer sequence incomplete')
    require(len(commands)>=24 and len(commands)<100,'Wrong number of dry segments')
    info=dict(commands=commands,min_z=g[:,2].min(),max_z=g[:,2].max(),steps=H,
              anchor=mapping.real,min_joint_margin=min(c['margin'] for c in commands))
    save(out/'path.json',info)
    return info
