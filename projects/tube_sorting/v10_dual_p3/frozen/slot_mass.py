"""V10 aggregation ablation. Use learned occupancy as translation weight.
One camera exposure, one rigid fit. Rotation gets support from every grid cell.
"""
import math
import torch
from torch.nn import functional as F
from .slot_vote import SlotVote
from .survey_net import Survey, relative
class Evidence(SlotVote):
    def adjust(self,f,p):
        u,l=self.read(f,p)
        x=relative(p,self.survey.offset)-p[...,:2].unsqueeze(-2)
        phi=(x[...,0]*u[...,1]-x[...,1]*u[...,0]).sum(-1)/self.survey.offset.square().sum()
        off=torch.stack((-x[...,1],x[...,0]),-1)*phi[...,None,None]
        mass=F.softmax(F.logsigmoid(l),-1)
        xy=((u-off)*mass.unsqueeze(-1)).sum(-2)
        return p+torch.cat((xy,phi[...,None]*(180./math.pi)),-1),l,u
def load_evidence(path,device='cpu'):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    net=Evidence(Survey(True))
    net.load_state_dict(ck['state'])
    return net.eval().to(device)
