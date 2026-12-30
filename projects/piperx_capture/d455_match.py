"""Align the recorded arm in the fixed D455 view. All indices refer to native RGB frames."""
import json

import cv2
import numpy as np

from .episode import aligned_views
from .mask import Mask, base_flange
from .recorded_mask import paired_joints, source_id
from .robot_core import centers
from .signals import SERIALS, TOP
from .synchronization import VERSION

WEIGHTS = np.array([.30,.30,.10,.10,.10,.05,.05])
WINDOW_NS = 300_000_000


def check_geometry(original, reference):
    if (original["camera"] != reference["camera"] or original["camera"]["serial"] != SERIALS[TOP]
            or not np.allclose(original["T_camera_base"],reference["T_camera_base"],atol=1e-7,rtol=0)):
        raise ValueError("参考片与示教的 D455 相机或外参不同")


def background_drift(rgb, ref, exclude):
    """Look for a coherent shift of fixed landmarks, independent of robot calibration."""
    a,b = [cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in (rgb,ref)]
    pts = cv2.goodFeaturesToTrack(a,150,.012,10,mask=(exclude==0).astype("u1"))
    if pts is None or len(pts)<12:
        return None
    p,ok,err = cv2.calcOpticalFlowPyrLK(a,b,pts,None)
    back,visible,_ = cv2.calcOpticalFlowPyrLK(b,a,p,None)
    keep = (ok & visible).ravel().astype(bool) & (err.ravel()<15)
    keep &= np.linalg.norm((back-pts).reshape(-1,2),axis=1)<.8
    flow = (p-pts).reshape(-1,2)[keep]
    if len(flow)<12:
        return None
    median = np.median(flow,axis=0)
    if np.count_nonzero(np.linalg.norm(flow-median,axis=1)<1.5)<max(10,.6*len(flow)):
        return None
    return float(np.linalg.norm(median))


def landmarks(geometry, joints):
    # Flange and rotated offsets distinguish a wrist roll at the same TCP.
    result = []
    for q in joints:
        m = base_flange(q)
        p = m[:3,3]
        pts = np.vstack((p+.065*m[:3,0],p,p+.06*m[:3,2],p+.05*m[:3,1],
                         centers(q)[[8,5,2]]))
        result.append(geometry.project(np.zeros(3),pts))
    return np.asarray(result)


def error(delta):
    return np.sqrt((np.sum(delta**2,axis=-1)*WEIGHTS).sum(axis=-1))


def dtw(src, ref, t, progress):
    """Banded DTW with free pre/post-roll. Keep the best match per source frame on the path."""
    if (not len(t) or not len(progress) or np.any(np.diff(t)<0) or np.any(np.diff(progress)<0)
            or not np.isfinite(src).all() or not np.isfinite(ref).all()):
        raise ValueError("匹配时间回跳或投影无效")
    left = np.searchsorted(progress, t-WINDOW_NS)
    right = np.searchsorted(progress,t+WINDOW_NS,side="right")
    past = np.zeros(len(ref)+1)
    back, costs = [], []
    va = np.gradient(src[:,1],axis=0) if len(t)>1 else np.zeros((1,2))
    vb = np.gradient(ref[:,1],axis=0) if len(progress)>1 else np.zeros((1,2))
    for i,(lo,hi) in enumerate(zip(left,right)):
        if lo >= hi:
            raise ValueError(f"第 {i} 帧附近没有回放进度")
        diff = error(ref[lo:hi]-src[i])
        opposite = (vb[lo:hi]@va[i]) < -.5
        cost = diff + abs(progress[lo:hi]-t[i])/WINDOW_NS + opposite*2.
        current = np.full_like(past,np.inf)
        path = np.empty(hi-lo,np.int8)
        for k,score in enumerate(cost):
            j = lo+k+1
            choices = (past[j-1],past[j]+.25,current[j-1]+.05)
            branch = min(range(3),key=choices.__getitem__)
            current[j] = choices[branch]+score
            path[k] = branch
        costs.append(cost)
        back.append(path)
        past = current
    j = int(np.argmin(past))-1
    if j<0 or not np.isfinite(past[j+1]):
        raise ValueError("时间对应关系中断，无法连续匹配")
    matches = np.empty(len(t), np.int64)
    for i in reversed(range(len(t))):
        hi = j
        while back[i][j-left[i]] == 2:
            j -= 1
        matches[i] = j + np.argmin(costs[i][j-left[i]:hi-left[i]+1])
        if back[i][j-left[i]] == 0:
            j -= 1
    return matches


def match(raw, reference, lo, hi, still=None):
    sim = bool(raw.attrs["sim"])
    calibration = json.loads(raw.attrs["calibration"])
    g = Mask(calibration,simulated=sim)
    src = landmarks(g,paired_joints(raw,slice(lo,hi)))
    if still is not None:
        if not 0 <= still < len(raw[TOP]["time_ns"]):
            raise ValueError("无手参考帧越界")
        idx = np.full(len(src),still,np.int64)
        dst = np.repeat(landmarks(g,paired_joints(raw,slice(still,still+1))),len(src),axis=0)
    else:
        if (raw.attrs.get("sync_version") != VERSION or raw.attrs.get("outcome") != "success"
                or "capture_kind" in raw.attrs or reference.attrs.get("sync_version") != VERSION
                or reference.attrs.get("capture_kind") != "d455_reference"
                or reference.attrs.get("outcome") != "replay_complete"
                or json.loads(reference.attrs["serials"]) != {TOP:SERIALS[TOP]}
                or bool(reference.attrs["sim"]) != sim
                or reference["replay"].attrs["recording_id"] != source_id(raw)):
            raise ValueError("参考片未完成、模拟标志或示教来源不匹配")
        check_geometry(calibration,json.loads(reference.attrs["calibration"]))
        for f in (raw,reference):
            dict(aligned_views(f,f["time_ns"][:]))
        r = reference["replay"]
        log = r["ticks"][:]
        if (log["grip_begin_ns"]>=0).any() or (log["grip_end_ns"]>=0).any():
            raise ValueError("参考回放包含夹爪指令")
        sent = np.flatnonzero(log["joint_end_ns"]>=0)
        if (not len(sent) or np.any(np.diff(log["joint_end_ns"][sent])<0)
                or np.any(np.diff(log["source_ns"][sent])<0)):
            raise ValueError("参考片指令时间异常")
        rx = reference[TOP]["timing"]["rx_mono_ns"]
        last = np.searchsorted(log["joint_end_ns"][sent],rx,side="right")-1
        if not np.array_equal(np.where(last>=0,sent[last],-1),r[TOP][:,0]):
            raise ValueError("参考片关节指令索引不一致")
        progress = np.where(last>=0,log["source_ns"][sent[last]],0)
        t = raw[TOP]["timing"]["rx_mono_ns"][lo:hi]-int(r.attrs["source_origin_mono_ns"])
        ref = landmarks(g,paired_joints(reference))
        idx = dtw(src,ref,t,progress)
        dst = ref[idx]
    return idx,src,dst,error(src-dst)


def register(rgb, ref, src, dst, exclude):
    """Local translation around visible wrist. Fixed background stays in camera coordinates."""
    h,w = exclude.shape
    initial = np.average(dst[:4]-src[:4],axis=0,weights=WEIGHTS[:4])
    x,y = np.rint(src[1]).astype(int)
    roi = np.zeros((h,w),np.uint8)
    cv2.circle(roi,(x,y),100,255,-1)
    roi[exclude!=0] = 0
    shift = initial.astype("f4")
    a,b = [cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in (rgb,ref)]
    pts = cv2.goodFeaturesToTrack(a,80,.012,5,mask=roi)
    support = 0
    if pts is not None and len(pts)>=5:
        guess = (pts+shift).copy()
        p,ok,err = cv2.calcOpticalFlowPyrLK(a,b,pts,guess,winSize=(15,15),maxLevel=2,
                                            flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        valid = (ok.ravel()!=0) & (err.ravel()<14)
        flow = (p-pts).reshape(-1,2)
        good = flow[valid & (np.linalg.norm(flow-shift,axis=1)<4)]
        support = len(good)
        if support >= 5:
            shift = np.median(good,axis=0)
            init = np.eye(2,3,dtype="f4")
            init[:,2] = shift
            try:
                corr,m = cv2.findTransformECC(a,b,init,cv2.MOTION_TRANSLATION,
                         (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,12,.001),roi)
                if corr > .85 and np.linalg.norm(m[:,2]-shift) <= 1.5:
                    shift = m[:,2].copy()
            except cv2.error:
                pass  # Low texture or a non-convergent fit. Keep the flow estimate.
    if np.linalg.norm(shift)<.15:
        return ref,np.zeros(2),support
    # Pull only pixels around moving links, not the entire camera image.
    near = np.zeros((h,w),np.uint8)
    cv2.polylines(near,[np.rint(dst[[6,5,4,1,0]]).astype("i4")],False,255,58)
    cv2.circle(near,(x,y),90,255,-1)
    weight = cv2.GaussianBlur(near,(31,31),9).astype("f4")/255.
    v,u = np.indices((h,w),dtype="f4")
    moved = cv2.remap(ref,u+shift[0]*weight,v+shift[1]*weight,cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    return moved, shift, support
