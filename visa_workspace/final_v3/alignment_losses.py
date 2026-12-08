"""Same-identity A/G alignment on native B12 G, independent of the sampler."""
import torch
from torch.nn import functional as F
from .memory_bank import VIEW,MIX,SHAPE_HISTORY,SHAPE_MIN_PID,MIN_NORM,normalized,variance


def _reduce(g,pid,views,keys):
    if len(keys)!=len(g) or len(views)!=len(g) or len(pid)!=len(g):
        raise ValueError("Alignment metadata differs from feature order")
    seen=set()
    indices=[]
    for i,key in enumerate(keys):
        if key and key not in seen:
            indices.append(i)
            seen.add(key)
    # Ignore padding labels while validating actual Aerial/Ground metadata.
    positions=torch.tensor(indices,device=g.device,dtype=torch.long)
    valid=pid[positions]>=0
    chosen=positions[valid]
    labels_view=[VIEW.get(views[i],-1) for i in indices]
    d=torch.tensor(labels_view,device=g.device,dtype=torch.long)[valid]
    if bool((d<0).any()):
        raise ValueError("Unexpected view label in valid alignment samples")
    x,usable=normalized(g[chosen])
    x,chosen,d=x[usable],chosen[usable],d[usable]
    labels,inverse=pid[chosen].unique(sorted=True,return_inverse=True)
    flat=2*inverse+d
    count=x.new_zeros(len(labels)*2).index_add(0,flat,torch.ones_like(flat,dtype=x.dtype))
    means=x.new_zeros((len(labels)*2,g.shape[-1])).index_add(0,flat,x)/count.clamp_min(1)[:,None]
    norm=means.norm(dim=1)
    both=(count.reshape(-1,2)>0).all(1)
    valid_pid=both&(norm.reshape(-1,2)>=1e-6).all(1)
    return x,d,inverse,flat,count.reshape(-1,2),means,F.normalize(means,dim=1,eps=1e-12).reshape(-1,2,g.shape[-1]),valid_pid,both,labels


def components(g,pid,views,keys,grouped=None):
    with torch.autocast(device_type=g.device.type,enabled=False):
        x,d,inv,flat,count,means,proto,keep,both,_=grouped if grouped is not None else _reduce(g,pid,views,keys)
        zero=x.sum()*0.
        n=keep.sum()
        pt=(1-(proto[:,0]*proto[:,1]).sum(1).clamp(-1,1))
        centers=(pt*keep).sum()/n.clamp_min(1)+zero
        each=1-(x*proto[inv,1-d]).sum(1).clamp(-1,1)
        side=(x.new_zeros(2*len(count)).index_add(0,flat,each)/count.flatten().clamp_min(1)).reshape(-1,2)
        sample=(side.mean(1)*keep).sum()/n.clamp_min(1)+zero
        shape_pid=keep&(count>=2).all(1)
        j=shape_pid.sum()
        residual=(x-means[flat]).square()
        diagonal=x.new_zeros((2*len(count),g.shape[-1])).index_add(0,flat,residual)
        diagonal=(diagonal/(count.flatten()-1).clamp_min(1)[:,None]).reshape(-1,2,g.shape[-1])
        pooled=(diagonal*shape_pid[:,None,None]).sum(0)/j.clamp_min(1)
        shape=((pooled[0].clamp_min(0)+1e-6).sqrt()-(pooled[1].clamp_min(0)+1e-6).sqrt()).square().sum()
        shape=shape*(j>=2)+zero
        multi=(keep&(count>1).any(1)).sum()
        image_keys=[key for key in keys if key]
        duplicates=len(image_keys)-len(set(image_keys))
        metadata=dict(valid_pids=n,eligible_pids=x.new_tensor(len(count)),multi_pids=multi,
                      valid_pid_ratio=n/max(len(count),1),multisample_valid_pid_ratio=multi/n.clamp_min(1),
                      shape_pids=j,shape_active=(j>=2),zero_prototypes=(both&~keep).sum(),
                      duplicates=x.new_tensor(duplicates),invalid=x.new_tensor(len(keys)-len(x)-duplicates),
                      aerial=(d==0).sum(),ground=(d==1).sum(),batch_directions=2*n)
        return centers,sample,shape,metadata,(pt,side,proto,keep,x,d,inv)


def alignment(g,pid,views,keys,variant):
    center,sample,shape,meta,_=components(g,pid,views,keys)
    value={"A":center,"B":sample,"C":center+.25*shape}[variant]
    notes=dict(meta,raw_alignment=value.detach(),weighted_alignment=.1*value.detach(),
               g_norm=g.detach().float().norm(dim=1).mean())
    if variant=="C":
        notes.update(center_raw=center.detach(),shape_raw=shape.detach(),
                     center_weighted=.1*center.detach(),shape_weighted=.025*shape.detach())
    return value,shape,notes


def _mix(batch,memory,batch_valid,memory_valid):
    valid=batch_valid&memory_valid
    wb=torch.where(valid,MIX,batch_valid.float())
    wm=torch.where(valid,1-MIX,memory_valid.float())
    return wb*batch+wm*memory,wb,wm


def _by_pid(cost,active):
    directions=active.sum(1)
    return ((cost*active).sum(1)/directions.clamp_min(1)).sum()/(directions>0).sum().clamp_min(1)


def with_memory(g,pid,views,keys,variant,bank):
    with torch.autocast(device_type=g.device.type,enabled=False):
        grouped=_reduce(g,pid,views,keys)
        x,d,inv,flat,count,mean,proto,_,_,labels=grouped
        center,sample,bshape,notes,_=components(g,pid,views,keys,grouped)
        mean=mean.reshape_as(proto)
        supported=(count>0)&(mean.norm(dim=-1)>=MIN_NORM)
        old=bank.snapshot(labels)
        raw=old["mean"]
        historical=F.normalize(raw,dim=-1,eps=1e-12)
        valid=old["valid"]&(raw.norm(dim=-1)>=MIN_NORM)
        present=count>0
        pairs=(present if variant=="B" else supported)&valid.flip(1)
        bidir=pairs.any(1)
        if variant=="B":
            distance=1-(x*historical[inv,1-d]).sum(1).clamp(-1,1)
            cost=(x.new_zeros(count.numel()).index_add(0,flat,distance)/count.flatten().clamp_min(1)).reshape_as(count)
            current=sample
        else:
            cost=1-(proto*historical.flip(1)).sum(-1).clamp(-1,1)
            current=center
        memory=_by_pid(cost,pairs)
        combined,wb,wm=_mix(current,memory,notes["valid_pids"]>0,bidir.any())
        both_steps=(wb>0)&(wm>0)
        only_pid=bidir&~supported.all(1)
        own=supported&valid
        drift=1-(proto*historical).sum(-1).clamp(-1,1)
        notes.update(batch_raw=current,memory_raw=memory,batch_weight=wb,memory_weight=wm,
                     batch_weighted=.1*wb*current,memory_weighted=.1*wm*memory,
                     batch_active=wb>0,memory_active=wm>0,both_active=both_steps,
                     memory_only=(wm>0)&(wb==0),memory_pids=bidir.sum(),memory_only_pids=only_pid.sum(),
                     memory_only_pid_ratio=only_pid.sum()/bidir.sum().clamp_min(1),
                     memory_directions=pairs.sum(),memory_a_to_g=pairs[:,0].sum(),memory_g_to_a=pairs[:,1].sum(),
                     own_history_matches=own.sum(),prototype_drift=(drift*own).sum()/own.sum().clamp_min(1))
        second=None
        branches=dict(batch=current,memory=memory)
        if variant=="C":
            second=(x.new_zeros((count.numel(),g.shape[-1]))
                    .index_add(0,flat,x.square())/count.flatten().clamp_min(1)[:,None]).reshape_as(mean)
            shape_ok=old["shape_valid"]&valid
            shape_pairs=present&shape_ok.all(1,keepdim=True)
            mixed_mean=SHAPE_HISTORY*raw+(1-SHAPE_HISTORY)*mean
            mixed_second=SHAPE_HISTORY*old["second"]+(1-SHAPE_HISTORY)*second
            mixed,clamp_current,max_current=variance(mixed_mean,mixed_second)
            prior,clamp_history,max_history=variance(raw,old["second"])
            j=shape_pairs.sum(0)
            usable=j>=SHAPE_MIN_PID
            weights=shape_pairs[:,:,None]/j.clamp_min(1)[None,:,None]
            a=(mixed*weights).sum(0)
            b=(prior.flip(1)*weights).sum(0)
            ds=((a+1e-6).sqrt()-(b+1e-6).sqrt()).square().sum(-1)
            mshape=(ds*usable).sum()/usable.sum().clamp_min(1)
            shape,sb,sm=_mix(bshape,mshape,notes["shape_active"],usable.any())
            notes.update(center_raw=combined,center_weighted=.1*combined,shape_raw=shape,shape_weighted=.025*shape,
                         batch_shape_raw=bshape,memory_shape_raw=mshape,batch_shape_weight=sb,memory_shape_weight=sm,
                         batch_shape_weighted=.025*sb*bshape,memory_shape_weighted=.025*sm*mshape,
                         combined_shape_active=(sb+sm)>0,memory_shape_active=usable.any(),
                         memory_shape_a_to_g_j=j[0],memory_shape_g_to_a_j=j[1],
                         memory_shape_single_sample=(shape_pairs&(count==1)).sum()/j.sum().clamp_min(1),
                         variance_clamp_count=clamp_current+clamp_history,
                         variance_clamp_max=torch.maximum(max_current,max_history))
            branches.update(batch_shape=bshape,memory_shape=mshape,shape=shape)
            combined=combined+.25*shape
        raw_norm=g.detach().float().norm(dim=1)
        finite=raw_norm.isfinite()
        notes.update(raw_alignment=combined,weighted_alignment=.1*combined,
                     g_norm=torch.where(finite,raw_norm,0.).sum()/finite.sum().clamp_min(1))
        proposal=(labels.detach(),mean.detach(),None if second is None else second.detach(),count.detach(),supported.detach())
        return combined,branches,{k:v.detach() for k,v in notes.items()},proposal
