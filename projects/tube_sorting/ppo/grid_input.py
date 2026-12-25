import numpy as np
H=497
DIM=42
CENTRE=np.array([230.,-60.,960.,0.,0.,0.,7.7])
def inputs(k,view,q,dq,width,tcp,last):
    """Only measurements available outside the simulator are used here."""
    xy=(view[:4]-[230,-60,230,-60])/[110,55,110,55]
    uv=(view[4:8]-[320,240,320,240])/[170,125,170,125]
    arm=(tcp-CENTRE[:6])/[120,75,150,500,300,1500]
    err=(last-np.r_[tcp,width])/[5,5,5,20,20,50,.7]
    rel=(np.c_[view[:4].reshape(2,2),[882,882]]-tcp[:3])/[180,90,140]
    x=np.r_[k/(H-1),xy,uv,view[8],q/2,dq/3,(width-7.7)/.7,arm,err,rel.ravel()]
    if x.shape!=(DIM,) or not np.isfinite(x).all():
        raise ValueError("invalid policy observation")
    return x
