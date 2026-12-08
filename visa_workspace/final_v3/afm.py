import torch
from torch import nn
from torch.nn import functional as F


def mask_stage(x,y,module):
    xf,yf=x.float(),y.float()
    rms=((xf.square().mean(-1,keepdim=True)+yf.square().mean(-1,keepdim=True))/2+1e-6).sqrt()
    mask=module.mask(torch.cat((xf/rms,yf/rms),dim=-1))
    draft=xf*(1-.2*(1-mask))
    initial,updated=(z.norm(dim=-1,keepdim=True) for z in (xf,draft))
    result=torch.where((initial>1e-6)&(updated>1e-6),draft*(initial/updated.clamp_min(1e-6)),xf)
    return result.to(x.dtype)


class AFM(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.first = nn.Linear(2 * dim, 64)
        self.last = nn.Linear(64, dim)
        nn.init.xavier_uniform_(self.first.weight)
        nn.init.zeros_(self.first.bias)
        nn.init.normal_(self.last.weight, std=.001)
        nn.init.zeros_(self.last.bias)

    def mask(self, x):
        return self.last(F.gelu(self.first(x.to(self.first.weight.dtype)))).float().sigmoid()
