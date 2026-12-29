"""Goal-conditioned V10 survey policy. Standalone torch + fixed camera calibration.
Dual RGB -> two metric poses, 200 cell locations and occupancy, selected target identities.
There is no per-scene camera or rack pose input. No tag detector. No inventory input.
"""
from pathlib import Path
import json, math
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).parent
CAL=json.loads((ROOT/'calib.json').read_bytes())
LABELS=[row+str(j) for row in 'ABCDEFGHJK' for j in range(1,11)]
PITCH=12.545

def conv(i,o,k=3,s=1):
    return nn.Sequential(nn.Conv2d(i,o,k,s,k//2,bias=False),nn.BatchNorm2d(o),nn.SiLU())
def arm(i,o):
    return nn.Sequential(conv(i,o,s=2),conv(o,o))
def patch_grid(P,base,n,z):
    # Fixed projection of the entire two workspaces at a reference height.
    x=(torch.arange(n)-(n-1)/2)*(160./n)
    yy,xx=torch.meshgrid(-x,x,indexing='ij')
    xy=base[:,None,None,:]+torch.stack((xx,yy),-1)
    point=torch.cat([xy,torch.ones_like(xy)*torch.tensor([z,1.])],-1)
    uv=point@P.T
    return (uv[...,:2]/uv[...,2:]+.5)/torch.tensor([320.,240.])-1.
def warp(image,grid):
    n=grid.size(1)
    g=grid.flatten(0,1)[None].expand(len(image),-1,-1,-1)
    src=(image.permute(0,3,1,2).float()-96.)/128.
    v=F.grid_sample(src,g,mode='bilinear',padding_mode='zeros',align_corners=False)
    return v.view(len(image),3,2,n,n).transpose(1,2).reshape(-1,3,n,n)
def relative(pose,offset):
    # XY in millimetres, rotation in degrees.
    a=pose[...,2:3]*math.pi/180
    c,s=torch.cos(a),torch.sin(a)
    x,y=offset.unbind(-1)
    return pose[...,:2].unsqueeze(-2)+torch.stack((x*c-y*s,y*c+x*s),-1)
class Survey(nn.Module):
    def __init__(self,dual=True):
        super().__init__()
        self.dual=dual
        bases=torch.tensor([[135.,-50.],[325.,-50.]])
        offset=torch.tensor([[(j-4.5)*PITCH,(4.5-i)*PITCH]for i in range(10)for j in range(10)])
        self.register_buffer('base',bases)
        self.register_buffer('offset',offset)
        P=torch.tensor(CAL['wrist'])
        self.register_buffer('grid_w',patch_grid(P,bases,160,883.))
        self.register_buffer('grid_b',patch_grid(torch.tensor(CAL['SideD415']),bases,80,883.))
        # Reference-plane homographies for the cap and grid (different depths).
        def H(z):return torch.stack((P[:,0],P[:,1],P[:,3]+z*P[:,2]),1)
        self.register_buffer('cap_map',torch.linalg.inv(H(883.).double()).float()@H(890.018))
        self.register_buffer('hole_map',torch.linalg.inv(H(883.).double()).float()@H(875.))
        self.w1=arm(3,16)
        self.w2=arm(16,32)
        self.w3=nn.Sequential(arm(32,48),conv(48,24,1))
        if dual:self.side=nn.Sequential(arm(3,16),arm(16,24),conv(24,8,1))
        self.pose=nn.Sequential(conv(32 if dual else 24,32),conv(32,8,1),
            nn.Flatten(),nn.Linear(8*20*20,192),nn.SiLU(),nn.Linear(192,3))
        self.cells=nn.Sequential(nn.Linear(2*(16+32)+2,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU())
        self.occ=nn.Linear(32,1)
        self.refine=nn.Sequential(nn.Linear(32*4+3,96),nn.SiLU(),nn.Linear(96,3))
        self.register_buffer('signs',torch.tensor([1/80.,-1/80.]))
        self.register_buffer('moments',torch.cat((torch.ones_like(offset[:,:1]),offset/40.,offset.prod(-1,keepdim=True)/1200.),-1))
    def forward(self,w,b):
        w0=warp(w,self.grid_w).contiguous(memory_format=torch.channels_last)
        w1=self.w1(w0)
        w2=self.w2(w1)
        f=self.w3(w2)
        if self.dual:
            b0=warp(b,self.grid_b).contiguous(memory_format=torch.channels_last)
            f=torch.cat((f,self.side(b0)),1)
        p=self.pose(f).float()
        with torch.autocast(device_type=w.device.type,enabled=False):
            anchor=self.base.repeat(len(w),1)[:,None,:]
            xy=anchor+relative(p.detach(),self.offset)
            a=torch.cat((xy,torch.ones_like(xy[...,:1])),2)
            def plane(H):
                v=a@H.T
                return (v[...,:2]/v[...,2:]-anchor)*self.signs
            grid=torch.stack((plane(self.cap_map),plane(self.hole_map)),2)
            def read(z):
                v=F.grid_sample(z.float(),grid,align_corners=False)
                return v.permute(0,2,3,1).flatten(2)
            u=torch.cat((read(w1),read(w2),self.offset[None].expand(len(p),-1,-1)/60.),2)
        h=self.cells(u)
        bins=h.transpose(1,2)@self.moments/100.
        step=self.refine(torch.cat([bins.flatten(1),p.detach()/8.],1)).float()
        return (p+step).view(-1,2,3),self.occ(h).float().view(-1,2,100),p.view(-1,2,3)
    def coordinates(self,pose):
        return self.base[None,:,None,:]+relative(pose,self.offset)
    def query(self,pose,logits,index):
        # Same encoded scene may be queried by arbitrarily many new orders.
        m=F.one_hot(index,100).float()
        xy=(self.coordinates(pose)*m.unsqueeze(-1)).sum(-2)
        status=(logits*m).sum(-1)
        return xy,status
def load_survey(path,device='cpu'):
    data=torch.load(path,weights_only=True,map_location='cpu')
    net=Survey(data['dual'])
    net.load_state_dict(data['net'])
    return net.eval().to(device)
