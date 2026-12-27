"""Edge-conditioned messages from two-hop successors, then candidate Q and delay heads."""
import torch
from torch import nn


class GraphQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.msg=nn.Sequential(nn.Linear(9,24),nn.SiLU(),nn.Linear(24,16))
        self.body=nn.Sequential(nn.Linear(15+32,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.head=nn.Linear(32,3)

    def forward(self,x,z,adj):
        messages=self.msg(z)
        avg=(messages*adj.unsqueeze(-1)).sum(-2)/adj.sum(-1,keepdim=True).clamp_min(1)
        high=messages.masked_fill(~adj.unsqueeze(-1),-1e4).amax(-2)
        high=high.masked_fill(~adj.any(-1,keepdim=True),0)
        return self.head(self.body(torch.cat((x,avg,high),-1)))


def double_target(online,target,obs,mask):
    with torch.no_grad():
        choice=online(*obs)[...,0].masked_fill(~mask,-1e6).argmax(1,keepdim=True)
        return target(*obs)[...,0].gather(1,choice).flatten()
