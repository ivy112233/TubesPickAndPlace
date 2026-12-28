"""Motion-side logic for simulation and offline replay. No device I/O.
Lengths mm, joint angles rad. No neural module receives this telemetry.
"""
import numpy as np
from dataclasses import dataclass
def bound_xyz(x,bounds):
    x=np.array(x,dtype=float)
    if x.shape!=(3,) or not np.isfinite(x).all():raise ValueError('nonfinite correction or shape')
    d=max(np.linalg.norm(x[:2])/bounds[0],1.)
    return np.r_[x[:2]/d,np.clip(x[2],-bounds[1],bounds[1])]
def encoder(q,unit=np.pi/180000):
    return np.rint(np.asarray(q)/unit)*unit
def response(q,demand,dead,gain,smooth):
    # Empirical, once per rest-to-rest micro request. Does not apply to each tick
    # of a longer streaming trajectory, for which R3L measured effective lag.
    x=(encoder(demand)-q)*1e3
    f=1./(1.+np.exp(np.clip((dead-abs(x))/.14,-80.,80.))) if smooth else (abs(x)>=dead)
    return q+.001*x*gain*f
def cmd_start(q,goal,known,enabled=True):
    d,g=np.asarray(known)
    # Bounded feed-forward for large joint responses. Small blocked components
    # are re-read and carried by a fresh visual correction during streaming.
    u=(goal-q)*1000
    if enabled:
        u=u/g
        u=np.where((abs(u)>.84*d)&(abs(u)<d+.04),np.sign(u)*(d+.04),u)
    return encoder(q+np.clip(u,-6.,6.)*.001)
def rest_step(measured,demanded,moved):
    residual=demanded-moved
    return dict(q_measured=measured,requested=demanded,actual=moved,residual=residual,
                small_response=bool(np.linalg.norm(moved)<.6*np.linalg.norm(demanded)),
                needs_correction=bool(np.linalg.norm(residual)>.075))
STROKE=[(1.05,.46),(.48,.33),(.25,.21),(1.05,.46),(.52,.32),(.41,.26)]
def clip_step(k,x):return bound_xyz(x,STROKE[k])
def confirm_close(x,encoder_z):
    # Feedback is only used by the state machine and motion controller.
    return bool(-.32<=encoder_z<=.32 and np.linalg.norm(x[:2])<=.154 and abs(x[2])<=.30)
def confirm_insert(x,encoder_z):
    return bool(29.95<=encoder_z<=31.25 and np.linalg.norm(x[:2])<=.34 and abs(x[2])<=.40)
def stream_delta(x,from_z,to_z,estimated_z,cap):
    # Absolute height is constrained against the registered controller frame.
    # Encoder FK sets the datum for the next move. No simulated task pose required.
    zz=np.clip(estimated_z+x[2]-from_z,-cap,cap)
    return np.r_[x[:2],to_z+zz-estimated_z]

