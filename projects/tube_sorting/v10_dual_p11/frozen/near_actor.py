"""Independent V10 pick and place actors. Image encoder pretraining and GRU supervision.
No environment state, world XY labels, occupancy labels, or external marker results at inference.
"""
import torch,numpy as np
from torch import nn
from pathlib import Path
def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,2,1,bias=False),nn.BatchNorm2d(b),nn.SiLU(),
        nn.Conv2d(b,b,3,1,1,bias=False),nn.BatchNorm2d(b),nn.SiLU())
class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.w=nn.Sequential(block(3,16),block(16,32),block(32,48),block(48,64),
            nn.Conv2d(64,12,1),nn.Flatten(),nn.Linear(1200,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU())
        self.b=nn.Sequential(block(3,12),block(12,16),block(16,24),block(24,32),
            nn.Conv2d(32,8,1),nn.Flatten(),nn.Linear(160,16),nn.SiLU())
        self.aux=nn.Sequential(nn.Linear(80,64),nn.SiLU(),nn.Linear(64,3))
    def forward(self,w,b):
        # Same RGB intensity convention at collection and execution.
        def src(x):return (x.permute(0,3,1,2).float()-96.)/128.
        f=torch.cat([self.w(src(w)),self.b(src(b))],1)
        x=self.aux(f)
        return torch.cat([x,f],1).float()
class NearActor(nn.Module):
    def __init__(self,context=True):
        super().__init__()
        self.context=context
        self.sensor=Vision()
        self.gru=nn.GRU(83+(18 if context else 0),96,batch_first=True)
        self.xyz=nn.Linear(96,3)
    def step(self,code,goal,h=None):
        obs=torch.cat((code,goal),-1)if self.context else code
        v,hn=self.gru(obs,h)
        return code[:,:,:3]+self.xyz(v),hn
    def forward(self,w,b,goal,h=None):
        code=self.sensor(w.flatten(0,1),b.flatten(0,1)).view(len(w),w.shape[1],83)
        return self.step(code,goal,h)
def load_net(name,device='cpu'):
    ck=torch.load(name,map_location='cpu',weights_only=True)
    model=NearActor(ck['context'])
    model.load_state_dict(ck['state'])
    return model.eval().to(device),ck['part']
