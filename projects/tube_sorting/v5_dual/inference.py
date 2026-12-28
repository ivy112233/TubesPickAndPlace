"""CPU-only actor. Simulation-independent, immutable weights. No hardware adapter."""
from pathlib import Path
import numpy as np
def sigmoid(a):return 1./(1.+np.exp(-np.clip(a,-40.,40.)))
def silu(a):return a*sigmoid(a)
class NumpyPolicy:
    def __init__(self,path):
        with np.load(path,allow_pickle=False)as f:self.params={k:f[k]for k in f}
        assert set(x.split('.')[0] for x in self.params)=={'center','scale','prior','wrist','side','fuse','gru','xyz'}
        self.noise(0.,0);self.start()
    def start(self):self.hidden=np.zeros(96,dtype=np.float32)
    def noise(self,sigma,seed):
        self.sigma=np.array(sigma,dtype=np.float32)
        self.rng=np.random.default_rng(seed)
    def predict(self,w,side):
        assert w.shape==(3,38) and side.shape==(18,24,3)
        p=self.params
        def fc(key,a):return p[key+'.weight']@a+p[key+'.bias']
        def branch(key,a):return np.tanh(fc(key+'.2',silu(fc(key+'.0',a))))
        j=w[:,10].argmax()
        a=np.clip((w[j]-p['center'][j])/p['scale'][j],-5.,5.)
        code=np.zeros(3,dtype='f');code[j]=1.
        pos=a@p['prior'][j,:-1]+p['prior'][j,-1]
        wrist=branch('wrist',np.concatenate([a,code]))
        b=branch('side',(side.ravel().astype('f')-96.)/128.)
        fused=silu(fc('fuse.0',np.concatenate([wrist,b,code])))
        ih=p['gru.weight_ih_l0']@np.concatenate([pos,fused])+p['gru.bias_ih_l0']
        hh=p['gru.weight_hh_l0']@self.hidden+p['gru.bias_hh_l0']
        reset=sigmoid(ih[:96]+hh[:96]);update=sigmoid(ih[96:192]+hh[96:192])
        n=np.tanh(ih[192:]+reset*hh[192:])
        self.hidden=(1.-update)*n+update*self.hidden
        mean=fc('xyz',self.hidden)
        return mean if not np.any(self.sigma) else mean+self.sigma*self.rng.standard_normal(3).astype('f')
