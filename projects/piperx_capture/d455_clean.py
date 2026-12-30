"""Local hand replacement. No writes to either input, no generated task pixels."""
from contextlib import ExitStack
import json
from pathlib import Path
import shutil

import cv2
import h5py
import numpy as np

from .d455_match import background_drift, match, register
from .d455_segment import SCHEMA
from .episode import read_rgb
from .mask import Mask, base_flange
from .recorded_mask import RecordedMasks, paired_joints, source_id
from .signals import FPS, HEIGHT, TOP, WIDTH

FORMAT = "piperx_d455_clean_v1"
SHAPE = (HEIGHT,WIDTH)
K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))


def protect_task(rgb, geometry, joints, extra=None):
    """Keep original finger tips, TCP vicinity and visible green box tops/labels."""
    pose = base_flange(joints)
    pts = np.array([[x,y,z] for x in (-.017,.017) for y in (-.056,.056) for z in (.092,.158)])
    uv = geometry.project(pose[:3,3],pts @ pose[:3,:3].T)
    protected = np.zeros(SHAPE,np.uint8)
    cv2.fillConvexPoly(protected,cv2.convexHull(np.rint(uv).astype("i4")),255)
    green = cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),(35,65,70),(90,255,255))
    for c in cv2.findContours(cv2.morphologyEx(green,cv2.MORPH_CLOSE,K5),
                              cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]:
        if cv2.contourArea(c)>180:
            cv2.drawContours(protected,[c],-1,255,-1)
    if extra is not None:
        protected[extra!=0] = 255
    return cv2.dilate(protected,K5)


def replace(rgb, ref, hand, prior, protected):
    """Feather within a small rim only. The original outside the support stays bit exact."""
    if not hand.any():
        return rgb.copy(),np.zeros(SHAPE,"u1"),0
    # Use the old calibrated polygon as a search prior, not as the area to paste.
    search = cv2.dilate(prior,np.ones((31,31),"u1"))
    mask = cv2.morphologyEx(hand,cv2.MORPH_CLOSE,K5)
    invalid = ((mask!=0) & ((protected!=0)|(search==0))).sum()/max(1,np.count_nonzero(mask))
    support = cv2.dilate(mask,K5,iterations=2)
    support[(protected!=0)|(search==0)] = 0
    alpha = cv2.GaussianBlur(cv2.dilate(mask,K5),(7,7),1.15)
    alpha[mask!=0] = 255
    alpha[support==0] = 0
    cleaned = rgb.copy()
    sel = alpha>0
    a = alpha[sel,None].astype("f4")/255.
    cleaned[sel] = np.rint(ref[sel]*a+rgb[sel]*(1-a)).astype("u1")
    return cleaned,alpha,float(invalid)


def overlay(rgb, hand, protected):
    mask = rgb.copy()
    region = hand!=0
    mask[region] = mask[region]*.35 + np.array([244,79,59])*.65
    contours = cv2.findContours(protected,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
    cv2.drawContours(mask,contours,-1,(33,246,211),1)
    return mask


def montage(rgb, registered, result, hand, protected, i, j, err, flag):
    mask = overlay(rgb,hand,protected)
    tiles = []
    for im,caption in ((rgb,f"TEACH  #{i}"), (registered,f"REFERENCE  #{j}  |  {err:.2f} px"),
                       (mask,"HAND (red)   /   PROTECTED (teal)"),
                       (result,"REVIEW  "+flag if flag else "COMPOSITE")):
        tile = cv2.copyMakeBorder(im,30,0,0,0,cv2.BORDER_CONSTANT,value=(16,31,43))
        cv2.putText(tile,caption,(10,21),0,.54,(226,238,247),1,cv2.LINE_AA)
        tiles.append(tile)
    return np.vstack((np.hstack(tiles[:2]),np.hstack(tiles[2:])))[:,:,::-1].copy()


def check_masks(m, raw):
    lo,hi = int(m.attrs["lo"]),int(m.attrs["hi"])
    if (m.attrs.get("format") != SCHEMA or not m.attrs.get("complete")
            or m.attrs.get("recording_id") != source_id(raw)
            or not 0 <= lo < hi <= len(raw[TOP]["time_ns"])
            or any(m[k].shape != (hi-lo,*SHAPE) or m[k].dtype != np.uint8
                   for k in ("hand","protect") if k in m)
            or "hand" not in m):
        raise ValueError("SAM 2 遮罩不完整或与原片不一致")
    return lo,hi


def review_masks(source, masks, dest):
    """Inspect the segmentation before recording a robot reference."""
    if Path(dest).suffix.lower() != ".mp4":
        raise ValueError("请指定新的 .mp4 文件")
    with h5py.File(source) as raw, h5py.File(masks) as seg:
        lo,hi = check_masks(seg,raw)
        q = paired_joints(raw,slice(lo,hi))
        geo = Mask(RecordedMasks(raw).config,simulated=bool(raw.attrs["sim"]))
        with Path(dest).open("xb"):
            pass
        video = cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*"mp4v"),FPS,(WIDTH*2,HEIGHT))
        count = 0
        try:
            if not video.isOpened():
                raise OSError("无法打开视频编码器")
            for k,i in enumerate(range(lo,hi)):
                rgb = read_rgb(raw[TOP],i)
                extra = seg["protect"][k] if "protect" in seg else None
                hand = seg["hand"][k]
                count += int(hand.any())
                view = overlay(rgb,hand,protect_task(rgb,geo,q[k],extra))
                cv2.putText(view,f"#{i}",(20,35),0,1.,(255,255,255),2,cv2.LINE_AA)
                video.write(np.hstack([rgb,view])[:,:,::-1].copy())
        finally:
            video.release()
        return count, hi-lo


def suspect_missing(rgb, ref, prior, protect):
    # An empty mask is normal before a hand enters. Look for a coherent new foreground
    # component. A chroma change helps ignore moving shadows and dark trousers at the edge.
    delta = cv2.absdiff(rgb,ref).mean(2)
    cr = [cv2.cvtColor(im,cv2.COLOR_RGB2YCrCb)[:,:,1] for im in (rgb,ref)]
    change = (delta>32) & (prior!=0) & (protect==0)
    warm = (cr[0]>135) & (cv2.subtract(cr[0],cr[1])>8)
    candidate = change & (warm | (delta>85))
    contours = cv2.findContours(candidate.astype("u1"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[-2]
    return any(cv2.contourArea(c)>300 for c in contours)


def clean(source, destination, *, reference=None, still=None, masks=None, fixture=False,
          movie=True, preview=None, background=None):
    if (reference is None) == (still is None) or (masks is None) != fixture:
        raise ValueError("选择回放参考片或静止参考帧，并提供 SAM 2 遮罩")
    dest = Path(destination)
    with ExitStack() as stack:
        def read(path):
            return stack.enter_context(h5py.File(path,"r"))
        raw = read(source)
        if "capture_kind" in raw.attrs or (fixture and not raw.attrs["sim"]):
            raise ValueError("只接受示教原片，模拟遮罩不能用于实拍")
        n = len(raw[TOP]["time_ns"])
        ref = raw if still is not None else read(reference)
        if fixture:
            from .replay_sim import scene
            lo,hi = 0,n
        else:
            seg = read(masks)
            lo,hi = check_masks(seg,raw)
        if preview is not None and not lo<=preview<hi:
            raise ValueError("预览帧越界")
        matte = RecordedMasks(raw)
        geo = Mask(matte.config,simulated=bool(raw.attrs["sim"]))
        q = paired_joints(raw,slice(lo,hi))
        ix,src,dst,errors = match(raw,ref,lo,hi,still)
        bg = None
        if background is not None:
            bg = cv2.imread(str(background),cv2.IMREAD_COLOR)
            if bg is None or bg.shape != (*SHAPE,3):
                raise ValueError("空场背景需要 640×480 彩色图")
            bg = cv2.cvtColor(bg,cv2.COLOR_BGR2RGB)
        dest.mkdir(parents=True,exist_ok=False)
        if shutil.disk_usage(dest).free < (hi-lo)*WIDTH*HEIGHT*5+128*1024**2:
            raise OSError("处理目录空间不足")
        out = stack.enter_context(h5py.File(dest/"cleaned.h5","x"))
        out.attrs.update(format=FORMAT,complete=False,recording_id=source_id(raw),
                         method="fixture" if fixture else "sam2.1",lo=lo,hi=hi,
                         sim=bool(raw.attrs["sim"]),static_test=still is not None,
                         calibration=json.dumps(matte.config),source=str(Path(source).resolve()),
                         reference=str(Path(reference).resolve()) if reference else f"static #{still}",
                         background=str(background or ""))
        if not fixture:
            out.attrs["prompts"] = seg.attrs["prompts"]
        out["reference_index"] = ix
        out["pose_error_px"] = errors
        out["time_ns"] = raw[TOP]["time_ns"][lo:hi]
        out["frame_number"] = raw[TOP]["frame_number"][lo:hi]
        for name,shape in (("rgb",(*SHAPE,3)),("alpha",SHAPE),("protected",SHAPE)):
            out.create_dataset(name,(hi-lo,*shape),dtype="u1",chunks=(1,*shape),compression="lzf")
        writer = None
        if movie:
            writer = cv2.VideoWriter(str(dest/"comparison.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),
                                     FPS,(WIDTH*2,(HEIGHT+30)*2))
            stack.callback(writer.release)
            if not writer.isOpened():
                raise OSError("对照视频编码器不可用")
        flags, shifts, support, conflicts, areas, drift = [], [], [], [], [], []
        best = -1
        for k,j in enumerate(ix):
            i = lo+k
            rgb = read_rgb(raw[TOP],i)
            candidate = read_rgb(ref[TOP],j)
            if fixture:
                _,hand = scene(q[k],geo,hand=True)
                extra = None
            else:
                hand = seg["hand"][k]
                extra = seg["protect"][k] if "protect" in seg else None
            protect = protect_task(rgb,geo,q[k],extra)
            area = int(np.count_nonzero(hand))
            prior = matte[i]
            if k%FPS == 0 or k==len(ix)-1:
                exclude = cv2.bitwise_or(prior,protect)
                cv2.polylines(exclude,[np.rint(src[k,[6,5,4,1,0]]).astype("i4")],False,255,100)
                shift_bg = background_drift(rgb,candidate,exclude)
                drift.append(dict(index=i,px=shift_bg))
                if shift_bg is not None and shift_bg>3:
                    raise ValueError(f"第 {i} 帧固定背景偏移 {shift_bg:.1f} px，请核对 D455 机位")
            flag = ""
            registered,shift,count = candidate,np.zeros(2),0
            if errors[k] > 8:
                flag = "pose"
            elif area and still is None:
                registered,shift,count = register(rgb,candidate,src[k],dst[k],cv2.bitwise_or(hand,protect))
                if np.linalg.norm(shift) > 8 or errors[k] > 4 or (errors[k]>2 and count<5):
                    flag = "registration"
            if bg is not None:
                near = np.zeros(SHAPE,np.uint8)
                cv2.polylines(near,[np.rint(src[k,[6,5,4,1,0]]).astype("i4")],False,255,105)
                cv2.circle(near,tuple(np.rint(src[k,1]).astype(int)),130,255,-1)
                registered = np.where((near==0)[:,:,None],bg,registered)
            if flag:
                result,alpha,conflict = rgb,np.zeros(SHAPE,"u1"),0.
            else:
                result,alpha,conflict = replace(rgb,registered,hand,prior,protect)
                if conflict > .03:
                    flag = "protection"
                if not area and suspect_missing(rgb,registered,prior,protect):
                    flag = "missing_mask"
            out["rgb"][k],out["alpha"][k],out["protected"][k] = result,alpha,protect
            flags.append(flag)
            shifts.append(shift)
            support.append(count)
            conflicts.append(conflict)
            areas.append(area)
            select = i==preview if preview is not None else area>best
            if writer is not None or select:
                image = montage(rgb,registered,result,hand,protect,i,j,errors[k],flag)
                if writer is not None:
                    writer.write(image)
                if select:
                    best = area
                    chosen,thumbnail = i,image
        # An isolated segmentation dropout merits review, including during a long static hold.
        for k in range(1,len(flags)-1):
            if not areas[k] and min(areas[k-1],areas[k+1])>100:
                flags[k] = flags[k] or "dropout"
        if not any(areas):
            flags[0] = flags[0] or "empty_track"
        out["shift_px"] = shifts
        out["flow_support"] = support
        out["conflict_fraction"] = conflicts
        out["hand_pixels"] = areas
        out["review_reason"] = np.asarray(flags,dtype="S32")
        if not cv2.imwrite(str(dest/"preview.png"),thumbnail):
            raise OSError("预览写入失败")
        report = dict(sim=bool(raw.attrs["sim"]),static_test=still is not None,lo=lo,hi=hi,
                      preview_frame=chosen,frames=hi-lo,with_hand=int(np.count_nonzero(areas)),
                      background_drift=drift,
                      projection_error_px_p50_p95_max=np.percentile(errors,[50,95,100]).tolist(),
                      review=[dict(index=lo+i,reason=s) for i,s in enumerate(flags) if s])
        with (dest/"matching_report.json").open("x") as f:
            json.dump(report,f,indent=2)
        out.attrs["complete"] = True
        return report


def validate_export(raw, cleaned, masks):
    a = cleaned.attrs
    n = len(raw[TOP]["time_ns"])
    if (a.get("format") != FORMAT or not a.get("complete") or a.get("static_test",True)
            or a["recording_id"] != source_id(raw) or a["sim"] != raw.attrs["sim"]
            or json.loads(a["calibration"]) != masks.config or (a["lo"],a["hi"]) != (0,n)
            or cleaned["rgb"].shape != (n,*SHAPE,3) or cleaned["rgb"].dtype != np.uint8
            or not np.array_equal(cleaned["time_ns"][:],raw[TOP]["time_ns"][:])
            or not np.array_equal(cleaned["frame_number"][:],raw[TOP]["frame_number"][:])):
        raise ValueError("融合文件与示教不一致、不完整或仅用于静止验证")
    if (cleaned["review_reason"].shape != (n,) or not np.any(cleaned["hand_pixels"][:])
            or np.any(cleaned["review_reason"][:] != b"")):
        raise ValueError("存在需要复核的帧，请检查匹配或修正分割后重新处理")
