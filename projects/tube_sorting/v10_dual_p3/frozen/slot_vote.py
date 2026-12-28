"""Learn local registration from visual evidence at each well on both depth planes.
The input order is resolved by the existing query(). The previous cell scores are not reused.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .survey_net import PITCH, Survey, conv, relative, warp
class SlotVote(nn.Module):
    def __init__(self,frozen):
        super().__init__()
        self.survey=frozen.requires_grad_(False)
        # Five sample points per axis cover the projected 12.545 mm pitch.
        g=torch.linspace(-.5,.5,5)*PITCH
        self.register_buffer('patch',torch.cartesian_prod(g,g))
        self.encoder=nn.Sequential(conv(3,16,s=2),conv(16,24),conv(24,12))
        self.cell=nn.Sequential(nn.Linear(2*25*12,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU())
        self.motion=nn.Linear(32,2)
        self.classify=nn.Linear(32,1)
    def encode(self,img):
        return self.encoder(img.reshape(-1,3,160,160).contiguous(memory_format=torch.channels_last))
    def read(self,f,p):
        base=self.survey
        anchor=base.base.repeat(len(p),1)[:,None,:]
        xy=anchor+relative(p.flatten(0,1),base.offset)
        u=torch.cat([xy,torch.ones_like(xy[:,:,:1])],2)
        def plane(h):
            v=u@h.T
            return v[...,:2]/v[...,2:]-anchor
        # Cell features on cap and opening planes. Geometric transforms are nominal.
        grid=torch.stack([plane(base.cap_map),plane(base.hole_map)],2)
        grid=(grid.unsqueeze(-2)+self.patch).flatten(2,3)*base.signs
        z=F.grid_sample(f.float(),grid,mode='bilinear',align_corners=False)
        h=self.cell(z.transpose(1,2).flatten(2))
        out=self.motion(h).float()
        prob=self.classify(h).float()
        return out.view(-1,2,100,2),prob.view(-1,2,100)
    def adjust(self,f,p):
        u,l=self.read(f,p)
        # Least-squares translation and small-angle rotation of the known 10x10 pattern.
        # Offsets sum to zero. No binary weights, confidence cut-offs or external registration.
        x=relative(p,self.survey.offset)-p[...,:2].unsqueeze(-2)
        xy=u.mean(-2)
        phi=(x[...,0]*u[...,1]-x[...,1]*u[...,0]).sum(-1)/self.survey.offset.square().sum()
        q=p+torch.cat((xy,phi[...,None]*(180./math.pi)),-1)
        return q,l,u
    def refine(self,img,p):
        f=self.encode(img)
        q,a,u=self.adjust(f,p)
        _,score=self.read(f,q.detach())
        return q,score,a,u
    def forward(self,w,b):
        pose=self.survey(w,b)[0]
        img=warp(w,self.survey.grid_w)
        q,l,_,_=self.refine(img,pose)
        return q,l,pose
    def coordinates(self,p):return self.survey.coordinates(p)
    def query(self,p,l,ids):return self.survey.query(p,l,ids)
def load_vote(path,device='cpu'):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    net=SlotVote(Survey(True))
    net.load_state_dict(ck['state'])
    return net.eval().to(device)
