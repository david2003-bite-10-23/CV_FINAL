"""Exact dispatch thresholds and fixed-rank PID-block coverage."""
import numpy as np

from numerics import Blocks


THRESHOLDS=(80,90,95,99)


def hit_order(ids,e=8):
    n=np.bincount(ids.ravel(),minlength=e)
    order=np.argsort(-n,kind="stable")
    ties=[np.flatnonzero(n==a).tolist() for a in np.unique(n) if (n==a).sum()>1]
    return order,ties


def minimum_slots(hits,n,k,threshold):
    """All threshold comparisons use integer counts before presentation rounding."""
    return next((m for m,s in enumerate(hits,1) if m>=k and int(s)*100>=threshold*k*n),None)


def curve(ids,weights,order,pids=None):
    n,k=ids.shape
    if not n or k!=2:
        raise ValueError("A nonempty native Top-2 population is required")
    ranking=np.argsort(order)
    blocks=Blocks(pids,42) if pids is not None else None
    rows=[]
    previous=dict(slot=0.,pair=0.,weight=0.)
    for m in range(1,len(order)+1):
        used=ranking[ids]<m
        slot=int(used.sum())
        pair=int(used.all(1).sum())
        mass=(weights*used).sum(1)
        values=dict(slot=slot/(2*n),pair=pair/n,weight=float(mass.mean()))
        row=dict(m=m,slot_count=slot,pair_count=pair,**values,
                 marginal_pp={x:100*(values[x]-previous[x]) for x in values},
                 remaining_slot=1-values["slot"],remaining_weight=1-values["weight"])
        if blocks:
            row["ci95"]={key:blocks.ci(x) for key,x in
                         (("slot",used.mean(1)),("pair",used.all(1)),("weight",mass))}
        rows.append(row)
        previous=values
    if rows[-1]["slot_count"]!=2*n or rows[-1]["pair_count"]!=n or not np.isclose(rows[-1]["weight"],1.):
        raise ValueError("Full-prefix coverage does not conserve slots / pairs / normalized mass")
    threshold={str(t):dict(slot=minimum_slots([r["slot_count"] for r in rows],n,2,t),
                      pair=next((r["m"] for r in rows if r["m"]>=2 and 100*r["pair_count"]>=t*n),None),
                      weight=next((r["m"] for r in rows if r["m"]>=2 and r["weight"]>=t/100),None))
               for t in THRESHOLDS}
    return dict(order=np.asarray(order).tolist(),rows=rows,threshold=threshold)


def profiles(ids,weights,parts,pids,e=8):
    masks=dict(fit=parts=="fit",held=parts=="held",full=np.ones(len(ids),dtype=bool))
    summary={}
    for split,mask in masks.items():
        order,ties=hit_order(ids[mask],e)
        summary[split]=dict(curve(ids[mask],weights[mask],order),ties=ties)
    fixed=summary["fit"]["threshold"]["90"]["slot"]
    held=masks["held"]
    locked=curve(ids[held],weights[held],summary["fit"]["order"],pids[held])
    picked=locked["rows"][fixed-1]
    main=summary["held"]["threshold"]["90"]["slot"]
    positive=[summary[split]["threshold"]["90"]["slot"] for split in masks]
    positive.append(locked["threshold"]["90"]["slot"])
    return dict(summary,fit_locked_held=locked,main=main,fixed_fit_m=fixed,fixed_fit_held=picked,
                sensitive=len(set(positive))>1 or 100*picked["slot_count"]<90*2*int(held.sum()),
                candidate_range=[min(positive),max(positive)],
                near_threshold=any(abs(row["slot"]-.90)<=.01 for row in summary["held"]["rows"]
                                   if row["m"] in (main-1,main,main+1) and row["m"]>=2))
