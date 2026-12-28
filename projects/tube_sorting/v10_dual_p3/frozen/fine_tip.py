"""Local V10.2 wrist readout. Coarse registration, dual RGB GRU and Z stay frozen."""
import torch
from torch import nn

class Tip(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        a=3
        for c in (16,24,32,48):
            layers += [nn.Conv2d(a,c,3,2,1,bias=False), nn.BatchNorm2d(c), nn.SiLU(),
                       nn.Conv2d(c,c,3,1,1,bias=False), nn.BatchNorm2d(c), nn.SiLU()]
            a=c
        self.image=nn.Sequential(*layers,nn.Conv2d(48,8,1),nn.Flatten())
        self.xy=nn.Sequential(nn.Linear(802,128),nn.SiLU(),nn.Linear(128,2))
    def forward(self,rgb,aux):
        # Same RGB intensity reference as the existing dual camera encoder.
        x=(rgb.permute(0,3,1,2).float()-96.)/128.
        v=self.image(x)
        return self.xy(torch.cat((v.float(),aux),dim=1))

def tip_net(file):
    state=torch.load(file,weights_only=True,map_location='cpu')
    net=Tip()
    net.load_state_dict(state['state'])
    return net.eval()
