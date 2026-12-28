"""Wrist observations. The nominal point is always a search seed, never a mark."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from .settings import GRID, HAND_EYE as HAND_EYE_PATH
from .close import _project, _spacing, red_support, refine_close_rack
from .inner_rim import measure
from .rgb import PICK, PLACE, ROWS, PITCH, RIM, CELL, InvalidMarks

ROOT = Path(__file__).parent
SETTINGS = json.loads((ROOT/"reference.json").read_text())["detector"]
WRIST = GRID["wrist"]
HAND_EYE = np.asarray(json.loads(HAND_EYE_PATH.read_text())["T_flange_camera"])
K = np.asarray(WRIST["K"], float)
# In the simulator arrays and OpenCV drawing routines the pixel origin
# is the centre of the upper-left texel. Real data uses its recorded K.
K[:2,2] -= .5
CAMERA = dict(matrix=K,distortion=np.zeros(5))
NAMES = [r + str(c) for r in ROWS for c in range(1,11)]
MOUTH_FACE = RIM + .000077
LATTICE = (np.stack(np.meshgrid(np.arange(10),-np.arange(10)),axis=-1).reshape(-1,2)
           - [4.5,-4.5])*PITCH


def find_mouth(bgr, hint, pitch, options=SETTINGS):
    """Re-estimate the inner lip, including at the low-resolution LK seed."""
    return measure(bgr,hint,pitch,options)


def centers(rgb, step):
    """Detect pale rings on the fixed nadir survey and refine the inner edge."""
    r,g,b = np.float32(rgb).transpose(2,0,1)
    mask = ((np.minimum(b,g)>=.25*r)&(g<.67*r)&(r>=100)&(b<.62*r)).astype("uint8")
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    initial = np.array([cv2.fitEllipse(c)[0] for c in contours
                        if len(c)>10 and .21*step**2<cv2.contourArea(c)<.48*step**2
                        and max(cv2.boundingRect(c)[2:])<.9*step])
    if len(initial)<6:
        raise InvalidMarks("Survey mouth detection failed")
    theta = np.arange(96)*np.pi/48
    direction = np.stack([np.cos(theta),np.sin(theta)],axis=1)
    radius = np.linspace(.15,.32,41)*step
    delta = (direction[:,None,:]*radius[None,:,None]).reshape(-1,2)
    # First angular harmonic of the positive radial derivative estimates
    # the center correction. The serrations have eightfold symmetry.
    pixels = initial.copy()
    for _ in range(3):
        img = cv2.remap(np.minimum(g,b),(pixels[:,None,:]+delta).astype("f"),None,
                        cv2.INTER_LINEAR).reshape(len(pixels),len(theta),-1)
        slope = np.maximum(np.diff(img),0)
        mean = (slope@radius[:-1])/np.maximum(slope.sum(2),1e-5)
        pixels += 2*mean@direction/len(theta)
    return pixels[np.linalg.norm(pixels-initial,axis=1)<.14*step]


@dataclass
class Survey:
    xy: dict
    states: dict
    pair: tuple

    @classmethod
    def read(cls,wrist,pair):
        from vial_rgb_eval_v2.grid import grids, content
        eye = np.array([.230,-.071,1.220])
        def project(xy,z):
            return K[:2,2] + (xy-eye[:2])*[K[0,0],-K[1,1]]/(eye[2]-z)
        step = PITCH*K[1,1]/(eye[2]-MOUTH_FACE)
        faces = centers(wrist,step)
        cloud = eye[:2] + (faces-K[:2,2])*[1/K[0,0],-1/K[1,1]]*(eye[2]-MOUTH_FACE)
        tables = grids(cloud*1000,0)
        if len(tables)!=2:
            raise InvalidMarks("Expected two distributed 10x10 lattices")
        xy, states = {},{}
        for rack,table in zip("AB",tables):
            pix = project(table*.001,MOUTH_FACE)
            found = content(cv2.cvtColor(wrist,cv2.COLOR_RGB2BGR),pix,project(table*.001,CELL),faces)
            for key,x,s in zip(NAMES,table,found):
                xy[rack+key] = x
                states[rack+key] = str(s)
        if states[pair[0]]!="occupied" or states[pair[1]]!="empty":
            raise InvalidMarks("Unconfirmed source or destination on wrist survey")
        return cls(xy,states,tuple(pair))

    def targets(self):
        return {k:self.xy[k].copy() for k in self.pair}

    def inputs(self,pick,flange):
        slot = self.pair[0 if pick else 1]
        keys = [slot[0]+k for k in NAMES]
        positions = np.array([[*(self.xy[k]*.001),CELL] for k in keys])
        present = np.array([self.states[k]=="occupied" and (pick or k!=self.pair[0]) for k in keys])
        seed = np.linalg.inv(flange@HAND_EYE)
        return positions,present,keys.index(slot),seed


def annotate(rgb, result, pick):
    if "pixel_uv" not in result:
        return rgb
    p = tuple(np.rint(result["pixel_uv"]).astype(int))
    out = rgb.copy()
    if pick:
        cv2.ellipse(out,p,tuple(np.rint(np.array(result["axes"])/2+3).astype(int)),
                    result["angle"],0,360,PICK,3,cv2.LINE_AA)
    else:
        cv2.drawMarker(out,p,PLACE,cv2.MARKER_DIAMOND,31,3,cv2.LINE_AA)
    cv2.circle(out,p,2,PICK if pick else PLACE,-1,cv2.LINE_AA)
    return out


def locate_close(rgb, inputs, pick):
    slots,occupied,index,seed = inputs
    bgr = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    mouths = slots+[0.,0.,RIM-CELL]
    predicted = _project(mouths if pick else slots,seed,CAMERA)
    hint = predicted[index]
    if pick:
        # Horizontal pitch controls scale even on oblique views.
        grid=predicted.reshape(10,10,2)
        row,col=divmod(index,10)
        steps=[np.diff(grid,axis=1)[row,min(col,8)],np.diff(grid,axis=0)[min(row,8),col]]
        result=find_mouth(bgr,hint,max(map(np.linalg.norm,steps)))
    else:
        result = refine_close_rack(bgr,CAMERA,slots,occupied,index,seed)
        result["method"] = "occupied_rims_and_grid"
        # This close-up follows an already registered survey. A jump by
        # half a slot here implies lost identity. Do not draw it.
        if np.linalg.norm(result["pixel_uv"]-hint)>=_spacing(predicted)[index]/2:
            raise ValueError("Wrist consistency gate")
    result["search_seed_uv"] = hint.tolist()
    return result


def mark_wrist(rgb, survey, flange, pick, k):
    """Only annotate measured keyframes. Never reuse a mark on a later image."""
    if k not in ((0,6,12,18,24,30,36) if pick else (0,9,18,27,36)):
        return rgb, None
    try:
        result = locate_close(rgb,survey.inputs(pick,flange),pick)
    except (ValueError,RuntimeError,cv2.error,np.linalg.LinAlgError) as err:
        return rgb, dict(k=k,omitted=str(err))
    return annotate(rgb,result,pick),dict(result,k=k)
