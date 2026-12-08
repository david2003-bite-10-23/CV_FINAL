import torch
from torch.nn import functional as F
from .alignment_losses import _reduce
from .memory_bank import MIN_NORM


def intra(h,pid,views,keys,bank):
    with torch.autocast(device_type=h.device.type,enabled=False):
        x,d,inv,_,count,mean,_,_,_,labels=_reduce(h,pid,views,keys)
        mean=mean.reshape(len(labels),2,h.shape[-1])
        saved=bank.snapshot(labels)
        target=saved["mean"][inv,d]
        valid=saved["valid"][inv,d]&(target.norm(dim=-1)>=MIN_NORM)
        distance=1-(x*F.normalize(target,dim=1,eps=1e-12)).sum(1).clamp(-1,1)
        hits=x.new_zeros(2).index_add(0,d,valid.float())
        sums=x.new_zeros(2).index_add(0,d,distance*valid)
        active=hits>0
        loss=(sums/hits.clamp_min(1)).sum()/active.sum().clamp_min(1)+x.sum()*0
        supported=(count>0)&(mean.norm(dim=-1)>=MIN_NORM)
        proposal=(labels.detach(),mean.detach(),None,count.detach(),supported.detach())
        return loss,hits,proposal
