"""RGB policy boundary. No simulator imports or per-episode pose labels."""
from dataclasses import dataclass

import cv2
import numpy as np

from .settings import GRID

SIDE = GRID["side"]
K = np.array(SIDE["K"])
FROM_WORLD = np.linalg.inv(SIDE["world_from_cv_m"])
ROWS = "ABCDEFGHJK"
NAMES = tuple(r + a + str(c) for r in "AB" for a in ROWS for c in range(1,11))
INTERIOR=frozenset(r+row+str(col) for r in "AB" for row in "BCDEFGHJ" for col in range(2,10))
PITCH = GRID["slot_pitch_m"]
RIM, CELL = .890, .875
TAG = np.array([.230, -.0025, .8912])
PICK = (0,248,255)
PLACE = (255,75,228)


class InvalidMarks(ValueError):
    pass


def project(xyz):
    points = np.asarray(xyz) @ FROM_WORLD[:3,:3].T + FROM_WORLD[:3,3]
    uv = points @ K.T
    return uv[..., :2]/uv[..., 2:]


def tag_center(side):
    if side.shape != (480,640,3) or side.dtype != np.uint8:
        raise InvalidMarks("D415 expects uint8 640 x 480 RGB")
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_CONTOUR
    marker = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids, _ = cv2.aruco.ArucoDetector(marker,params).detectMarkers(
        cv2.cvtColor(side,cv2.COLOR_RGB2GRAY))
    if ids is None:
        raise InvalidMarks("D415 has no visible central tag")
    # A second ID 4 may be printed on the table. Use the commissioned ROI.
    xy = [q[0].mean(0) for q,i in zip(corners,ids.ravel()) if i==4 and
          np.linalg.norm(q[0].mean(0)-project(TAG)) < np.linalg.norm(q[0][0]-q[0][2])]
    if len(xy) != 1:
        raise InvalidMarks("D415 expected one central ID 4 in its calibrated region")
    return xy[0]


def lattice(z):
    # Metric dimensions relative to the printed central tag, not live stock.
    return np.array([[TAG[0]-.1575+.0060475+c*PITCH+.190*r,
                      TAG[1]+.015-.0060475-row*PITCH, z]
                     for r in range(2) for row in range(10) for c in range(10)])


def policy_xy_mm(pair: tuple[str, str]) -> np.ndarray:
    """Fixed model-space lattice, independent of the two physical rack poses."""
    return 1000 * lattice(CELL)[[NAMES.index(key) for key in pair], :2]


def side_registration(side, tag_offset):
    """Fit the two printed fields in an unoccluded D415 image.

    The tag identifies the neighborhood. We measure bright annuli against
    both the central bore and outer red wall. Nearest reliable rims determine
    the *empty* slot's local shift at its own projection height. The tag alone
    cannot produce an instruction. This is not an occupancy classifier.
    """
    cap=lattice(RIM)
    nominal=project(cap)
    angles=np.arange(24)*np.pi/12
    unit=np.c_[np.cos(angles),np.sin(angles),np.zeros(24)]
    radii=np.array([.0012,.0024,.0035,.0040,.00445,.0054,.00565])
    uv=project(cap[:,None,None,:]+unit[None,None,:,:]*radii[None,:,None,None])
    dx=np.arange(-4.,4.01,.5)
    offsets=np.stack(np.meshgrid(dx,dx),axis=-1).reshape(-1,2)
    # Do not inherit a small systematic tag-to-holder mounting error.
    offsets+=np.sign(tag_offset)*np.maximum(0.,np.round(abs(tag_offset))-2.)
    signal=np.minimum(side[:,:,1],side[:,:,2]).astype("f")
    scores=[]
    for block in np.split(uv,10):
        coords=block.reshape(len(block),1,-1,2)+offsets[None,:,None,:]
        pix=cv2.remap(signal,coords.reshape(-1,coords.shape[2],2).astype("f"),None,cv2.INTER_LINEAR)
        a=pix.reshape(len(block),len(offsets),len(radii),-1)
        contrast=a[:,:,2:5].mean(2)-.5*(a[:,:,:2].mean(2)+a[:,:,5:].mean(2))
        scores.append(contrast.mean(2))
    scores=np.concatenate(scores)
    peak=offsets[scores.argmax(1)]
    J=project(cap[:,None,:]+np.eye(3)[None,:2]*.001)-nominal[:,None]
    inv=np.linalg.inv(J)
    distance=np.linalg.norm(((peak-tag_offset)[:,None,:]@inv)[:,0],axis=1)
    good=(scores.max(1)>14.)&(distance<.48*PITCH*1000.)
    local=np.empty_like(peak)
    counts=[]
    for rack in range(2):
        ix=np.arange(100*rack,100*rack+100)
        chosen=ix[good[ix]]
        if len(chosen)<24 or np.ptp(cap[chosen,:2],axis=0).min()<5*PITCH:
            raise InvalidMarks("D415 insufficient distributed rim evidence")
        counts.append(len(chosen))
        delta=cap[ix,None,:2]-cap[None,chosen,:2]
        closest=chosen[np.argsort((delta**2).sum(2),axis=1)[:,:12]]
        local[ix]=np.median(peak[closest],axis=1)
    err=np.linalg.norm(((peak-local)[:,None,:]@inv)[:,0],axis=1)
    reliable=good&(err<.24*PITCH*1000.)
    observed=np.where(reliable[:,None],peak,local)
    return (observed,local),counts,reliable


def selected_pixel(point, grid, offset):
    """Decode a click against each slot's locally corrected metric plane."""
    if np.shape(point)!=(2,) or not np.isfinite(point).all():
        raise InvalidMarks("Expected a finite (u, v) pixel")
    H=K@np.column_stack((FROM_WORLD[:3,0],FROM_WORLD[:3,1],
                         FROM_WORLD[:3,2]*grid[0,2]+FROM_WORLD[:3,3]))
    loc=np.c_[point-offset,np.ones(len(grid))]@np.linalg.inv(H).T
    r=np.linalg.norm(loc[:,:2]/loc[:,2:]-grid[:,:2],axis=1)
    best=np.argsort(r)[:2]
    if r[best[0]]>=PITCH/2 or r[best[1]]-r[best[0]]<.06*PITCH:
        raise InvalidMarks("D415 click outside the locally registered cell or ambiguous")
    return NAMES[best[0]]


@dataclass(frozen=True)
class Instruction:
    pair: tuple
    uv: np.ndarray
    shift: np.ndarray
    tag_offset: np.ndarray
    place_offset: np.ndarray
    annulus_candidates: list
    direct_rim: bool
    pixel_input: bool

    @classmethod
    def read(cls, side, *, order=None, clicks=None):
        """One initial exposure. Freeze these physical pixels across occlusion."""
        if (order is None) == (clicks is None):
            raise InvalidMarks("Choose an order or two D415 pixels")
        tag_offset = tag_center(side)-project(TAG)
        offsets,counts,reliable=side_registration(side,tag_offset)
        grids=(lattice(RIM),lattice(CELL))
        manual=clicks is not None
        if not manual:
            order=tuple(n.upper().replace("/","") for n in order)
            if len(order)!=2 or any(n not in INTERIOR for n in order):
                raise InvalidMarks("Only centre 8x8 addresses are allowed on either rack")
            clicks=[project(grid[NAMES.index(name)])+field[NAMES.index(name)]
                    for name,grid,field in zip(order,grids,offsets,strict=True)]
        uv=np.asarray(clicks,float)
        if uv.shape!=(2,2):
            raise InvalidMarks("Pick then place pixels are required")
        pair=tuple(selected_pixel(p,grid,field)
                   for p,grid,field in zip(uv,grids,offsets,strict=True))
        if not all(n in INTERIOR for n in pair):
            raise InvalidMarks("Outside the centre 8x8: use BCDEFGHJ and columns 2 through 9")
        if pair[0]==pair[1] or (not manual and pair!=tuple(order)):
            raise InvalidMarks("D415 slot identity check")
        src,dst=map(NAMES.index,pair)
        return cls(pair,uv,offsets[0][src],tag_offset,offsets[1][dst],
                   counts,bool(reliable[src]),manual)

    def mark(self, side, legend=False):
        rgb = side.copy()
        for i,(point,color) in enumerate(zip(np.rint(self.uv).astype(int),(PICK,PLACE))):
            p = tuple(point)
            if i == 0:
                cv2.circle(rgb,p,10,color,3,cv2.LINE_AA)
            else:
                cv2.drawMarker(rgb,p,color,cv2.MARKER_DIAMOND,25,3,cv2.LINE_AA)
            cv2.circle(rgb,p,1,color,-1)
            if legend:
                loc = (14+320*i,451)
                cv2.rectangle(rgb,(loc[0]-6,423),(loc[0]+218,463),(22,29,37),-1)
                label = ("PICK " if i==0 else "PLACE ") + self.pair[i][0]+"/"+self.pair[i][1:]
                cv2.putText(rgb,label,loc,cv2.FONT_HERSHEY_SIMPLEX,.76,color,2,cv2.LINE_AA)
                cv2.line(rgb,tuple(point+[0,14]),(loc[0]+80,423),color,1,cv2.LINE_AA)
        return rgb

    def record(self):
        return dict(camera="side_d415", image_size=[640,480], source=self.pair[0],destination=self.pair[1],
                    pick_uv=self.uv[0].tolist(),place_uv=self.uv[1].tolist(),
                    marker_residual_px=self.tag_offset.tolist(),pick_plane="rim",place_plane="slot surface",
                    rim_correction_px=self.shift.tolist(),slot_correction_px=self.place_offset.tolist(),
                    annulus_candidates=self.annulus_candidates,source_rim_direct=self.direct_rim,
                    input_kind="pixels" if self.pixel_input else "slot order")


def observations(frames, uv, instruction, *, marked_wrist=None):
    """Full wrist, full marked side, unmarked local wrist. All are RGB."""
    wrist,side = frames
    full = wrist if marked_wrist is None else marked_wrist
    rgb = np.concatenate([cv2.resize(v,(96,96),interpolation=cv2.INTER_AREA)
                          for v in (full,instruction.mark(side))],axis=2)
    crop = cv2.getRectSubPix(wrist,(96,96),tuple(np.float32(uv)))
    return rgb,crop


def address_codes(pair):
    if len(pair)!=2 or any(n not in INTERIOR for n in pair):
        raise InvalidMarks("Actor accepts interior 8x8 orders only")
    return np.array([v for k in pair for v in ("AB".index(k[0]),ROWS.index(k[1]),int(k[2:])-1)],np.int64)


def main():
    import argparse
    p = argparse.ArgumentParser(description="Label and decode an unoccluded D415 survey frame.")
    p.add_argument("input",type=Path)
    p.add_argument("out",type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--order",nargs=2)
    group.add_argument("--clicks",type=float,nargs=4)
    a=p.parse_args()
    side=cv2.cvtColor(cv2.imread(str(a.input)),cv2.COLOR_BGR2RGB)
    marks=Instruction.read(side,order=a.order,clicks=None if a.clicks is None else np.reshape(a.clicks,(2,2)))
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"marks.json").write_text(json.dumps(marks.record(),indent=2)+"\n")
    cv2.imwrite(str(a.out/"side.png"),marks.mark(side,True)[:,:,::-1])
    print(marks.record())


if __name__ == "__main__":
    main()
