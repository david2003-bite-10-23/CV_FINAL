import torch
from torch import nn
from torch.nn import functional as F


DIM=768
HIDDEN=128
PARAMETERS=395008


class ResidualMapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=nn.Linear(DIM,HIDDEN)
        self.fc2=nn.Linear(HIDDEN,DIM)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self,g):
        return g+self.fc2(F.gelu(self.fc1(g))).to(g.dtype)


class DualResidualMapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.aerial=ResidualMapper()
        self.ground=ResidualMapper()

    def forward(self,g,is_aerial):
        if g.ndim!=2 or g.shape[1]!=DIM or is_aerial.dtype!=torch.bool or is_aerial.shape!=(len(g),):
            raise ValueError("Expected native [B,768] G and one boolean domain per image")
        f=g
        for mask,mapper in ((is_aerial,self.aerial),(~is_aerial,self.ground)):
            idx=mask.nonzero(as_tuple=True)[0]
            if idx.numel():
                f=f.index_copy(0,idx,mapper(g.index_select(0,idx)))
        return f
