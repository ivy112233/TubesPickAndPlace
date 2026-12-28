"""V5 adaptation of R3M-A. Per strategy: three 38-D wrist candidates & downsampled side RGB.
Camera Jacobians and lip windows are fixed once from a training fixture. At inference
only RGB pixels select a template and set the measurements. No simulator dependency."""
from pathlib import Path
from .template_order import template_order
import numpy as np
import cv2
cv2.setNumThreads(1)
ASSETS=Path(__file__).resolve().parent/'assets'
def pre(wrist,side):
    if wrist.shape==(480,640,3):wrist=wrist[144:464,180:500]
    assert wrist.shape==(320,320,3) and wrist.dtype==np.uint8
    assert side.ndim==3 and side.shape[2]==3 and side.dtype==np.uint8
    return wrist,cv2.resize(side,(24,18),interpolation=cv2.INTER_AREA)
def signal(a):
    r=a[:,:,0].astype('f');g=a[:,:,1].astype('f')
    # Bright lip and lattice, reduced dependence on illumination.
    return np.ascontiguousarray(np.clip((g-.105*r)/(r+21.),.025,.52))
def jaw(a):
    r=a[:,:,0].astype('f');b=a[:,:,2].astype('f')
    # Dark achromatic contour. The red caps serve as the background.
    return np.clip((r-b*1.48)/(r+b+6.)*2.1,0.,1.)
def refine(curve,i):
    if i==0 or i==len(curve)-1:return 0.
    a,b,c=curve[i-1:i+2]
    return float(.5*(c-a)/max(1.e-6,2*b-a-c))
def detect(win,a):
    x,y,u,v,ref=win
    rr=cv2.matchTemplate(a[y:v,x:u],ref,cv2.TM_CCOEFF_NORMED)
    _,score,_,(i,j)=cv2.minMaxLoc(rr)
    dx=i+refine(rr[j],i)-(rr.shape[1]-1)/2
    dy=j+refine(rr[:,i],j)-(rr.shape[0]-1)/2
    return dx,dy,score
def window(ref,x,y,sx,sy,k):
    return x-sx-k,y-sy-k,x+sx+k+1,y+sy+k+1,np.ascontiguousarray(ref[y-sy:y+sy+1,x-sx:x+sx+1])
def crest(A,lo,hi,sgn):
    # Interpolate the gradient extremum on each scan. Background amplitudes
    # are nuisance quantities and not passed through as positional estimates.
    z=sgn*(A[:,2:]-A[:,:-2]);y=z[:,lo-1:hi]
    i=y.argmax(1)+lo-1;row=np.arange(len(z))
    a,b,c=z[row,i-1],z[row,i],z[row,i+1]
    off=.5*(c-a)/np.maximum(.001,2*b-a-c)
    u=i+1+np.clip(off,-.5,.5)
    wt=(np.clip(b/36,0.,1.))**2
    # Smooth robust estimate of edge location over each local section.
    d=np.median(u);ww=wt/(1+((u-d)/.68)**2)
    return (ww@u+.002*d)/(ww.sum()+.002)

def contours(a,i):
    # Fixed V5 edge zones. Detect jaw tips, the two inner faces and outer edges.
    r=a[:,:,0].astype('f')
    x=[]
    for lo,hi in ((194,212),(216,233),(235,249),(266,288)):
        L=crest(r[lo:hi,:],136,155,1)
        R=crest(r[lo:hi,:],176,196,-1)
        x.extend([.5*(L+R),R-L])
    x.extend([crest(r[196:247],111,130,-1),crest(r[196:226],199,223,1)])
    v=r.T
    x.extend([crest(v[127+4*i:137+4*i],167,194,-1),crest(v[192-4*i:202-4*i],167,194,-1),crest(v[102:110],249,267,-1)])
    return np.array(x)
def lips(a):
    r=a[:,:,0].astype('f');g=a[:,:,1].astype('f');b=a[:,:,2].astype('f')
    return np.ascontiguousarray(np.clip((np.minimum(g,b)-.10*r)/(r+15.),0.,.39) * np.clip((r-g)/(r+1.)*3.0,0.,1.))
def register(J,z,score,jawshift):
    # Match displacements jointly; the third component is the scale gradient.
    w=np.clip((score-.60)/.39,0,1)**2
    ix=template_order(-w)[:min(7,len(w))]
    shift=np.median(z[ix],axis=0)
    residual=z-shift
    A=J.reshape(-1,3)
    for sigma in [1.1,.54,.27]:
        err=(residual**2).sum(1)
        v=w/(1+(err/sigma**2)**2)
        M=A.T*np.repeat(v,2)
        L=np.linalg.solve(M@A+np.diag([.0004,.0004,.002]),M)
        raw=L@z.ravel()
        residual=z-J@raw
    calib=L@(z-jawshift).ravel()
    sd=np.sqrt((residual**2*v[:,None]).sum(0)/(v.sum()+.001))
    quality=float(v.sum()**.65*np.sort(score)[-3:].mean())
    return np.r_[calib,raw,shift,np.clip(sd,0,2),quality,w.mean(),np.sort(score)[-3:].mean()]
class Front:
    def __init__(self,i):
        self.i=i
        with np.load(ASSETS/f'calib{i}.npz')as d:src,pos,jac=(d[k]for k in ('w','pos','jac'))
        self.bank=[];self.zero=np.stack([contours(a,i)for a in src])
        for k,a in enumerate(src):
            r=lips(a);j=jaw(a)
            rois=[];J=[]
            s=([22,24,26] if not i else [18,20,21])[k]
            for n,(fx,fy) in enumerate(pos[k]):
                x,y=round(fx),round(fy)
                sx=min(s,x-10,319-x-10);sy=min(s,y-10,319-y-10)
                if min(sx,sy)<12 or n==49:continue
                if abs(x-160)<43 and (i or y>154):continue
                if 70<x<260 and y>244:continue
                if i and 108<x<211 and y>50:continue
                rois.append(window(r,x,y,sx,sy,10));J.append(jac[k,n])
            x,y=np.rint(pos[k,49]).astype(int)
            target=window(r,x,y,s+1,s,10) if i==0 else window(r,160,240,19,18,10)
            jw=[window(j,x,y,sx,sy,5) for x,y,sx,sy in [(128,201,24,33),(198,201,24,33),(159,237,54,52)]]
            self.bank.append((rois,np.array(J),target,jw))
    def wrist(self,a):
        z=lips(a);j=jaw(a)
        diff=contours(a,self.i)-self.zero
        out=[]
        for k,(rois,J,target,jw) in enumerate(self.bank):
            m=np.asarray([detect(win,z)for win in rois])
            fi=np.asarray([detect(win,j)for win in jw])
            u=diff[k]
            shift=np.array([np.median(u[[0,2,4]]),np.median(u[10:])])
            reg=register(J,m[:,:2],m[:,2],shift)
            out.append(np.r_[reg,detect(target,z),fi.ravel(),u])
        return np.array(out,dtype='f')
    def __call__(self,a,b):
        w,side=pre(a,b)
        return self.wrist(w),side
if __name__=='__main__':
    import time
    for i in (0,1):
        f=Front(i);print('windows',i,[len(x[0])for x in f.bank])
        t=time.perf_counter()
        for w in np.load(ASSETS/f'calib{i}.npz')['w']:
            x=f.wrist(w)
            print(x.shape,x[:,10].round(2),x[np.argmax(x[:,10]),:3])
        print((time.perf_counter()-t)/3)
