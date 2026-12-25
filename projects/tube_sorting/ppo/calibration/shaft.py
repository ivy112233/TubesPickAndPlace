"""D415 lift evidence at the 36 mm gate using the projected shaft silhouette.

The occupied field is red, the shaft can be white, dark, or specular.
Sampling starts above the neighbouring caps and ends below the fingertips.
All inputs are raw RGB. Never use overlays as evidence.
"""
import cv2
import numpy as np

from .rgb import FROM_WORLD, K, NAMES, RIM, lattice, project


def sampling_points(marks) -> tuple[np.ndarray, np.ndarray]:
    """Freeze the D415 sampling pixels when the initial tube is located."""
    cap=lattice(RIM)[NAMES.index(marks.pair[0])]
    line=cap+np.linspace(.0025,.0195,20)[:,None]*[0,0,1]
    uv=project(line)+marks.shift
    depth=(line@FROM_WORLD[:3,:3].T+FROM_WORLD[:3,3])[:,2]
    r=.0059*K[0,0]/depth
    direction=uv[-1]-uv[0]
    normal=direction[::-1]*[1,-1]/np.linalg.norm(direction)
    # Compare the centre and both flanks along the local image normal.
    x=np.array([-1.8,-1.55,-1.30,-.45,-.23,0.,.23,.45,1.30,1.55,1.8])
    points=uv[:,None,:]+r[:,None,None]*x[None,:,None]*normal
    # Green plastic behind a dark shaft can have very little luminance
    # contrast. Keep the individual flank colours as well.
    # The cap is 13.1 mm tall. At the 36-37 mm hold its lower edge
    # projects about 23 mm above the reference plane. Bracket the visible
    # seam, including the foreshortening of the near side of the cylinder.
    head=cap+np.linspace(.0215,.0265,20)[:,None]*[0,0,1]
    head_uv=project(head)+marks.shift
    head_pts=head_uv[:,None,:]+r[:,None,None]*x[None,:,None]*normal
    return points.astype("f"), head_pts.astype("f")


def sample(marks, side, *, points=None):
    body, head = sampling_points(marks) if points is None else points
    pixels = cv2.remap(side, body, None, cv2.INTER_LINEAR).astype(float)
    excess = np.maximum(0., pixels[:, :, 0] - pixels[:, :, 1:].mean(2))
    cap_rgb = cv2.remap(side, head, None, cv2.INTER_LINEAR).astype(float)
    cap_red=np.maximum(0.,cap_rgb[:,:,0]-cap_rgb[:,:,1:].mean(2))
    profile=np.dstack([excess,pixels.mean(2),pixels,cap_red])
    return np.stack([p.mean(1) for p in np.split(profile,[3,8],axis=1)],axis=1)


def summary(sample):
    red,brightness=sample[:,:,0],sample[:,:,1]
    def edges(profile):
        left,centre,right=profile.T
        return np.stack([left-centre,right-centre],axis=1)
    contrasts=edges(red)
    silhouette=np.maximum(contrasts,edges(brightness))
    rgb=sample[:,:,2:5]
    chromatic=np.max(rgb[:,[0,2]]-rgb[:,1:2],axis=2)
    seam=float(sample[:,1,5].mean()-red[-7:,1].mean())
    return dict(seam=seam,cap_red=float(sample[:,1,5].mean()),colour_edges=chromatic.mean(0),
                colour_fraction=float((chromatic.min(1)>20).mean()),
                red_excess=red.mean(0),contrast=contrasts.mean(0),
                bilateral_fraction=float((contrasts.min(1)>20).mean()),
                brightness=brightness.mean(0),silhouette=silhouette.mean(0),
                silhouette_fraction=float((silhouette.min(1)>20).mean()))


def confirm(before,after):
    """Require both flanks, vertical continuity and a new silhouette."""
    first,last=summary(before),summary(after)
    gain=last["contrast"].mean()-first["contrast"].mean()
    red=last["contrast"].min()>20 and last["bilateral_fraction"]>=.55 and gain>20
    change=last["silhouette"].mean()-first["silhouette"].mean()
    dark=(last["red_excess"][1]<20 and last["brightness"][1]<90 and
          last["silhouette"].min()>25 and last["silhouette_fraction"]>=.65 and change>30)
    # Spectral contrast uses the same bilateral, continuity, and change
    # criteria as the luminance silhouette, plus a new red cap above it.
    edge_gain=last["colour_edges"].mean()-first["colour_edges"].mean()
    cap_gain=last["cap_red"]-first["cap_red"]
    colour=(last["red_excess"][1]<20 and last["brightness"][1]<90 and
            last["colour_edges"].min()>25 and last["colour_fraction"]>=.65 and edge_gain>30
            and last["cap_red"]>20 and cap_gain>20)
    cap=last["seam"]>20
    return dict(before=first,after=last,contrast_gain=gain,silhouette_gain=change,
                colour_gain=edge_gain,cap_gain=cap_gain,red_pass=bool(red),dark_pass=bool(dark),
                colour_pass=bool(colour),cap_pass=bool(cap),detected=bool((red or dark or colour) and cap))
