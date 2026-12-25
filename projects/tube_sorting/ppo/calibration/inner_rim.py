"""Inner-edge localization using the evidence in the recorded guided-v3 diagnostics.

This is an independent implementation. It reuses the real detector's edge masks,
fit and identity gates, and incorporates radial grouping and angular hypotheses.
No recorded centres, projected tags, depth or world poses are read here.
"""
import cv2
import numpy as np

from .close import red_support
from .rim_detection import _ellipse_arc_coverage_degrees, _ellipse_point_residuals


def inner_edges(patch, seed, o):
    b,g,r=np.float32(patch).transpose(2,0,1)
    kernel=np.ones((3,3),np.uint8)
    pale=np.uint8((r>=o["pale_minimum_value"]) &
                  (np.minimum(b,g)>=o["pale_neutral_ratio"]*r) &
                  (r>=.82*g) & (r>=.82*b))*255
    pale=cv2.morphologyEx(pale,cv2.MORPH_CLOSE,kernel)
    gray=cv2.GaussianBlur(cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY),(3,3),.8)
    edges=cv2.Canny(pale,40,120)|(cv2.Canny(gray,45,135)&cv2.dilate(pale,kernel))
    y,x=np.nonzero(edges)
    points=np.stack([x,y],axis=1).astype(np.float32)
    grad=np.stack([cv2.Sobel(gray,cv2.CV_32F,i,1-i,ksize=3)[y,x] for i in (1,0)],axis=1)
    delta=points-seed
    strength=np.linalg.norm(grad,axis=1)
    radius=np.linalg.norm(delta,axis=1)
    radial=np.sum(grad*delta,axis=1)/np.maximum(strength*radius,.001)
    # Positive derivative from the dark bore to the pale rim. At an
    # oblique angle the seed and the observed centre need not coincide.
    good=(radial>.30)&(strength>38.)
    return points[good],grad[good],radius[good],strength[good]*radial[good],gray


def hypotheses(points,seed,radius,weight,pitch):
    rng=np.random.default_rng(0)
    d=points-seed
    angle=np.arctan2(d[:,1],d[:,0])
    batches=[]
    # Overlapping radius intervals. Draw one edge per angular sector to
    # avoid ill-conditioned samples from a single short arc.
    for r in np.linspace(.16,.48,10)*pitch:
        for rot in np.arange(6)*np.pi/15:
            sector=(((angle+rot)/(2*np.pi))%1*5).astype(int)
            chosen=[]
            for s in range(5):
                idx=np.where((sector==s)&(abs(radius-r)<max(2.,.16*pitch)))[0]
                if not len(idx):
                    break
                w=weight[idx]*np.exp(-.5*((radius[idx]-r)/(.085*pitch))**2)
                chosen.append(rng.choice(idx,13,p=w/w.sum()))
            if len(chosen)==5:
                batches.extend(np.stack(chosen,axis=1))
    if not batches:
        raise ValueError("Insufficient angular support")
    guided=np.asarray(batches)[rng.choice(len(batches),750,replace=len(batches)<750)]
    uniform=np.array([rng.choice(len(points),5,replace=False) for _ in range(250)])
    for xy in points[np.vstack((guided,uniform))]:
        try:
            (u,v),(a,b),theta=cv2.fitEllipseDirect(xy)
        except cv2.error:
            continue
        yield (u,v,a*.5,b*.5,np.deg2rad(theta))


# The annulus modeled for this station has a scalloped
# 2.90 to 3.38 mm bore and a 4.34 mm outer radius (station.lip_mesh).
# Use the midpoint between the largest bore and the outer contour.
# The horizontal lattice pitch sets the scale without mapping a tag to a
# target. Keep the original ROI and check both proposals and AMS refits.
INNER_LIMIT = (3.38 + 4.34) / (2 * 12.545)


def valid(p,seed,pitch,o):
    u,v,a,b,_=p.T
    return (np.isfinite(p).all(1)&
            (np.hypot(u-seed[0],v-seed[1])<=pitch*o["identity_radius_pitch_fraction"])&
            (np.minimum(a,b)>=.65*max(2.,pitch*o["minimum_radius_pitch_fraction"]))&
            (np.maximum(a,b)<=pitch*min(INNER_LIMIT,o["maximum_radius_pitch_fraction"]))&
            (np.minimum(a,b)>=np.maximum(a,b)*o["minimum_axis_ratio"]))


def evidence(p,points,grad):
    u,v,a,b,theta=p.T[:,:,None]
    dx=points[None,:,0]-u
    dy=points[None,:,1]-v
    cs,sn=np.cos(theta),np.sin(theta)
    x=(cs*dx+sn*dy)/a
    y=(cs*dy-sn*dx)/b
    gx=cs*x/a-sn*y/b
    gy=sn*x/a+cs*y/b
    dot=(gx*grad[None,:,0]+gy*grad[None,:,1])
    outward=dot/(np.hypot(gx,gy)*np.linalg.norm(grad,axis=1)+1e-6)
    residual=np.abs(np.sqrt(x*x+y*y)-1.)*np.minimum(a,b)
    return residual,outward


def measure(bgr,hint,pitch,o):
    hint=np.asarray(hint,float)
    if (not np.isfinite(pitch) or pitch<4 or hint.shape!=(2,)
            or not np.isfinite(hint).all()):
        raise ValueError("Invalid inner rim scale or centre")
    half=int(np.ceil(max(o["roi_min_px"]/2,o["roi_pitch_fraction"]*pitch/2,
                    (o["maximum_radius_pitch_fraction"]+o["identity_radius_pitch_fraction"])*pitch+2)))
    if half>o["roi_max_px"]/2:
        raise ValueError("Complete inner rim exceeds detector ROI")
    height,width=bgr.shape[:2]
    lo=np.maximum(0,np.rint(hint).astype(int)-half)
    hi=np.minimum([width,height],np.rint(hint).astype(int)+half+1)
    if np.min(hi-lo)<18:
        raise ValueError("Inner rim outside image")
    seed=hint-lo
    patch=bgr[lo[1]:hi[1],lo[0]:hi[0]]
    points,grad,radius,weight,gray=inner_edges(patch,seed,o)
    if len(points)<o["minimum_inliers"]:
        raise ValueError("Too few inner edges")
    p=np.array(list(hypotheses(points,seed,radius,weight,pitch))).reshape(-1,5)
    p=p[valid(p,seed,pitch,o)]
    if not len(p):
        raise ValueError("No identity-preserving inner rim")
    residual,outward=evidence(p,points,grad)
    threshold=o["inlier_threshold_px"]
    inliers=(residual<=threshold)&(outward>.45)
    score=(inliers*(1.-.3*residual/threshold)*np.clip(outward,0,1)).sum(1)
    min_count=o["minimum_inliers"]
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    rays=np.arange(80)*2*np.pi/80
    unit=np.c_[np.cos(rays),np.sin(rays)]
    for idx in np.argsort(-score)[:18]:
        mask=inliers[idx]
        candidate=None
        for _ in range(5):
            if mask.sum()<min_count:
                break
            try:
                fitted=cv2.fitEllipseAMS(points[mask])
            except cv2.error:
                break
            xy,diameters,degrees=fitted
            a,b=np.array(diameters)*.5
            t=np.deg2rad(degrees)
            v=np.array([*xy,a,b,t])[None]
            if not valid(v,seed,pitch,o)[0]:
                break
            delta,align=evidence(v,points,grad)
            new=(delta[0]<=threshold)&(align[0]>.45)
            if np.array_equal(mask,new) or _==4:
                candidate=fitted
                break
            mask=new
        if candidate is None:
            continue
        center=np.asarray(xy)
        cs,sn=np.cos(t),np.sin(t)
        extent=np.hypot(a*np.array([cs,sn]),b*np.array([sn,cs]))
        if np.any(center-extent<1) or np.any(center+extent>hi-lo-2):
            continue
        _,angles=_ellipse_point_residuals(points[mask],candidate)
        arc=_ellipse_arc_coverage_degrees(angles)
        if arc<max(o["minimum_arc_coverage_deg"],180.):
            continue
        lip,weak=red_support(patch,center,np.array([a,b]),t,hsv=hsv)
        if lip<o["minimum_red_support"] or weak<o["minimum_red_quadrant_support"]:
            continue
        perimeter=unit*np.array([a,b])@np.array([[cs,sn],[-sn,cs]])
        curve=perimeter+center
        distance=np.linalg.norm(curve[:,None,:]-points[mask],axis=-1).min(1)
        support=float((distance<=threshold+0.4).mean())
        if support<.60:
            continue
        def pixels(x):
            position=center+perimeter*x
            return cv2.remap(gray,position[:,None,:].astype('f'),None,cv2.INTER_LINEAR).astype(float)
        change=min(.25,1.5/min(a,b))
        bright=float((pixels(1+change)-pixels(1-change)>5.).mean())
        confidence=min(support,bright)
        if confidence<max(.60,o["minimum_confidence"]):
            continue
        return dict(method="guided_inner_rim",pixel_uv=(center+lo).tolist(),axes=diameters,
                    angle=degrees,confidence=confidence,arc_deg=arc,lip_support=lip,
                    weakest_quadrant=weak,edge_support=support,bright_outside=bright,
                    inliers=int(mask.sum()),hypotheses=len(p),pitch_px=float(pitch),
                    major_radius_pitch_fraction=float(max(a,b)/pitch))
    raise ValueError("Inner edge fails angular, contrast or lip support")
