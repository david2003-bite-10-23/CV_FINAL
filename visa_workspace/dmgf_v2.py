"""Masked pixel-depth encoding, learnable FC depth graph and branch gates."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

def rms(x):
    return x.float().square().mean(dim=-1, keepdim=True).sqrt()


def cap(x, ref):
    with torch.no_grad():
        scale = (rms(ref) / (rms(x) + 1e-6)).clamp_max(1)
    return x.float() * scale, scale

def windows(x, stride):
    return x.unfold(2,16,stride[0]).unfold(3,16,stride[1]).flatten(2,3).transpose(1,2).contiguous()


@torch.no_grad()
def normalize_depth(depth, mask):
    valid = mask.bool() & depth.isfinite()
    depth = depth.float()
    low, high = torch.nanquantile(torch.where(valid,depth,torch.nan).flatten(1),
                                  depth.new_tensor([.05,.95]),dim=1)
    width = high-low
    count = valid.flatten(1).sum(1)
    good = (count >= .75*256*128) & (width>1e-6)
    low = low.nan_to_num()[:,None,None,None]
    width = width.nan_to_num()[:,None,None,None]
    clean = torch.where(valid,depth,0)
    image = torch.where(valid,((clean-low)/width.clamp_min(1e-6)).clamp(0,1),0)
    return image,valid,good,count,width.flatten()


class DepthGraph(nn.Module):
    def __init__(self, grid):
        super().__init__()
        self.height, self.width = grid
        self.norm = nn.LayerNorm(128)
        self.q = nn.Linear(128,128)
        self.k = nn.Linear(128,128)
        self.v = nn.Linear(128,128)
        self.out = nn.Linear(128,128)
        self.rpb = nn.Parameter(torch.zeros(4, 2*self.height-1, 2*self.width-1))

    def forward(self,h,valid,indices):
        z = self.norm(h)
        batch,nodes,_ = z.shape
        q,k,v = [op(z).reshape(batch,nodes,4,32).transpose(1,2) for op in (self.q,self.k,self.v)]
        exists = valid[:,None,:,None]
        y,x = indices//self.width,indices%self.width
        dy,dx = y[:,:,None]-y[:,None,:]+self.height-1, x[:,:,None]-x[:,None,:]+self.width-1
        with torch.autocast(h.device.type,enabled=False):
            bias = self.rpb[:,dy,dx].permute(1,0,2,3).float()
            logits = (q.float()@k.float().transpose(-1,-2))/math.sqrt(32)+bias
            keys = exists.transpose(-1,-2)
            logits = torch.where(keys,logits,torch.finfo(logits.dtype).min)
            attention = torch.where(exists & keys,logits.softmax(-1),0)
            values = torch.where(exists,v.float(),0)
            aggregate = (attention@values).transpose(1,2).reshape(batch,nodes,128)
        message = torch.where(valid[...,None],self.out(aggregate.to(h.dtype)),0)
        return torch.where(valid[...,None],h+message,0),attention,message


class ChannelGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb_norm = nn.LayerNorm(768)
        self.depth_norm = nn.LayerNorm(768)
        self.fc1 = nn.Linear(1536,768)
        self.fc2 = nn.Linear(768,768)
        nn.init.normal_(self.fc2.weight,std=.001)
        nn.init.constant_(self.fc2.bias,math.log(.1/.9))

    def forward(self,r,d):
        return self.fc2(F.gelu(self.fc1(torch.cat((self.rgb_norm(r),self.depth_norm(d)),dim=-1)))).float().sigmoid()


class DMGFV2(nn.Module):
    def __init__(self, stride, grid, chunk=256):
        super().__init__()
        self.stride = tuple(stride)
        self.chunk = chunk
        self.rgb_down = nn.Linear(768,64)
        self.rgb_up = nn.Linear(64,768)
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(2,32,3,padding=1),nn.GroupNorm(8,32),nn.GELU(),
            nn.Conv2d(32,64,3,stride=2,padding=1),nn.GroupNorm(8,64),nn.GELU(),
            nn.Conv2d(64,128,3,stride=2,padding=1),nn.GroupNorm(8,128),nn.GELU(),
            nn.Flatten(),nn.Linear(2048,128))
        self.depth_graph = DepthGraph(grid)
        self.depth_to_rgb = nn.Linear(128,768)
        self.gates = nn.ModuleDict({branch:ChannelGate() for branch in ("INV","SPE")})

    @staticmethod
    @torch.no_grad()
    def rgb_adjacency(rgb):
        with torch.autocast(rgb.device.type,enabled=False):
            normal = F.normalize(rgb.float(),dim=-1)
            affinity = (normal@normal.transpose(1,2)).clamp_min(0)
            affinity.diagonal(dim1=1,dim2=2).fill_(1)
            return affinity/affinity.sum(-1,keepdim=True)

    def encode(self,depth,mask,indices,observe):
        source = depth
        depth,valid,good,count,width = normalize_depth(source,mask[:,3:4])
        values,pixels = windows(depth, self.stride),windows(valid, self.stride)
        coverage = pixels.flatten(2).sum(-1)
        accepted = good[:,None] & (coverage>=192)
        union = torch.zeros_like(accepted)
        for ids in indices:
            union.scatter_(1,ids,True)
        pick = (accepted & union).nonzero()
        if len(pick):
            b,p = pick.unbind(1)
            pair = torch.cat((values[b,p],pixels[b,p].float()),dim=1)
            blocks = pair.split(self.chunk)
            if self.training and torch.is_grad_enabled():
                encoded = torch.cat([checkpoint(self.depth_encoder,x,use_reentrant=False) for x in blocks])
            else:
                encoded = torch.cat([self.depth_encoder(x) for x in blocks])
            table = encoded.new_zeros((*accepted.shape,128)).index_put((b,p),encoded)
        else:
            table = depth.new_zeros((*accepted.shape,128))
        info = dict(coverage=coverage,good=good,count=count,width=width,finite=source.isfinite().flatten(1).sum(1))
        if observe:
            # The caller sends the aligned pre-erase samples in the original depth tensor.
            info["stages"] = mask
            _,before,pre_good,_,_ = normalize_depth(source,mask[:,2:3])
            info["pre_good"] = pre_good
            info["pre_count"] = windows(before, self.stride).flatten(2).sum(-1)
            info["base_count"] = windows(mask[:,0:1], self.stride).flatten(2).sum(-1)
        return table,accepted,info

    def fuse(self,rgb,table,accepted,info,indices,branch,observe=None,depth_only_off=False):
        rgb = rgb.detach()
        valid = accepted.gather(1,indices)
        h = table.gather(1,indices[...,None].expand(-1,-1,128))
        prime_h,adjacency,message = self.depth_graph(h,valid,indices)
        depth = torch.where(valid[...,None],self.depth_to_rgb(prime_h),0)
        a_rgb = self.rgb_adjacency(rgb)
        rgb_message = self.rgb_up(F.gelu(a_rgb@self.rgb_down(rgb)))
        rgb_delta,_ = cap(rgb_message,rgb)
        rgb_delta = .1*rgb_delta
        prime = rgb.float()+rgb_delta
        branch_gate = self.gates[branch]
        gate = (checkpoint(branch_gate,prime,depth,use_reentrant=False) if self.training and torch.is_grad_enabled()
                else branch_gate(prime,depth))
        depth_cap,scale = cap(depth,prime)
        soft = info["coverage"].gather(1,indices).float()/256
        residual = torch.where(valid[...,None],soft[...,None]*gate*depth_cap,0)
        if depth_only_off:
            residual = torch.zeros_like(residual)
        fused = torch.where(valid.any(1)[:,None,None],prime+residual,rgb.float()).to(rgb.dtype)
        torch._assert_async(torch.isfinite(fused).all() & torch.isfinite(gate).all() & torch.isfinite(adjacency).all(),
                            "Non-finite DMGF V2 output")
        if observe is not None:
            with torch.no_grad():
                observe(indices,valid,info,adjacency,h,prime_h,message,rgb,prime,fused,depth,depth_cap,residual,gate,scale)
        return fused
