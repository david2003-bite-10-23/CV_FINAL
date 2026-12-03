"""A/B/C/D investigation of the completed CARGO VAB Only E20."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import random
import sys
import time
from zipfile import BadZipFile

from run import (BASE, SOURCE, SPLIT, SPLIT_SHA, WORKSPACE, OUT, PILOT, INIT_SHA, TEACHER_SHA,
                 candidate_split, digest, git, native_cfg, read, require, sha)

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(SOURCE), str(WORKSPACE/"research/sgps_offline"), str(WORKSPACE)]

import numpy as np
import torch
import torch.nn.functional as F

from abcd_model import KINDS, LAYERS, INTERVENTIONS, blocks, extract, intervention
from fastreid.data.data_utils import read_image
from fastreid.data.transforms import build_transforms
from fastreid.evaluation.rank import evaluate_rank
from fastreid.modeling import build_model
from model import VABOnly, inputs
from report import atomic_text
from sgps_ablation_storage import durable_json, save_shard, writer

EXPECTED = ("ALL","AG","GG","AA")
FEATURES = [f"{kind}{layer:02}" for kind in KINDS for layer in LAYERS]
PRIMARY = FEATURES[:48]
GROUPS = ("ALL","Aerial","Ground")
ATTN = ("cls_entropy","view_entropy","cls_view_cosine","top10_overlap","top30_overlap")
B_PLAN = [(f"Pmean{i:02}",.2) for i in LAYERS]+[(f"G{i:02}",.2) for i in LAYERS[:-1]]+[("v12",.2)]+[
    (f"{kind}{i:02}",.2) for kind in ("Pmax","Patt") for i in LAYERS]
UNIT = 128
TAG = "CANDIDATE_SPLIT_COMPARISON"


def progress(label, done, total, width=20):
    if total<=0 or not 0<=done<=total:
        raise ValueError("Invalid progress counters")
    filled=done*width//total
    return f"{label} [{'#'*filled}{'-'*(width-filled)}] {done:,}/{total:,} ({done/total:.0%})"


def csv_file(path, rows, fields):
    with atomic_text(path,encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def setup(args):
    import yaml
    pilot=OUT/"pv4-vab20"
    proof=read(pilot/"E020-model.json")
    lock=read(pilot/"run_lock.json")
    previous=read(pilot/"summary.json")
    ckpt=args.checkpoint.resolve()
    require(proof["epoch"]==20 and proof["fingerprint"]==lock["fingerprint"] and sha(ckpt)==proof["sha256"],
            "Checkpoint differs from the completed VAB Only E20 export")
    p=lock["provenance"]
    require(lock["split"]==previous["split"]==TAG and p["split"]["semantic_sha"]==SPLIT_SHA
            and p["split"]["file_sha"]==sha(SPLIT),"Historical candidate split differs")
    require(p["initialization"]["converted_sha256"]==INIT_SHA and
            p["initialization"]["teacher_sha256"]==TEACHER_SHA,"Historical PersonViT origin differs")
    require(git("rev-parse","HEAD").decode().strip()==p["source"]["commit"]==BASE and
            sha(PILOT/"config.yaml")==p["config_sha"],"Historical source or config differs")
    file_hashes=read(HERE/"historical_files.json")
    evaluation_sources=("fastreid/evaluation/rank.py","fastreid/utils/compute_dist.py","fastreid/data/transforms/build.py")
    for rel, expected in file_hashes.items():
        require(sha(SOURCE/rel)==expected,f"Changed historical code: {rel}")
    local=yaml.safe_load((WORKSPACE/"local.yaml").read_text(encoding="utf-8"))
    root=Path(local["datasets"]["CARGO"]["root"]).resolve(strict=True)
    manifest,counts=candidate_split(root)
    rows=sorted(manifest["query"]+manifest["gallery"],key=lambda item:item[0])
    require(all((root/r[0]).resolve().is_relative_to(root/"train") for r in rows),
            "Validation image outside the CARGO training tree")
    cfg=native_cfg(None,False)
    require(cfg.TEST.IMS_PER_BATCH==128 and not cfg.TEST.FLIP.ENABLED,"Unexpected native evaluation configuration")
    historic={r["protocol"]:r for r in previous["vab"]["metrics"]}
    require(set(historic)==set(EXPECTED),"Missing historical VAB G02 metrics")
    contract=dict(checkpoint_sha256=proof["sha256"],checkpoint_epoch=20,source=p["source"],
        initialization=p["initialization"],config_sha256=p["config_sha"],split_sha256=SPLIT_SHA,
        split_file_sha256=sha(SPLIT),ordered_rows_sha256=digest(rows),images=len(rows),protocol_counts=counts,
        dataset=str(root),preset=TAG,readout="BN-pre FP32; native cosine and NumPy tie order",seed=args.seed,
        schema=2,attention="native attn_drop pre-hook, two post-softmax attention rows",
        torch=str(torch.__version__),device=args.device,query_chunk=args.query_chunk_size,
        code={f.name:sha(f) for f in (HERE/"abcd.py",HERE/"abcd_model.py",HERE/"model.py",HERE/"run.py",
                                      WORKSPACE/"research/sgps_offline"/"sgps_ablation_storage.py",
                                      WORKSPACE/"research/sgps_offline"/"report.py")},
        historical_files=file_hashes,evaluator_sources={rel:sha(SOURCE/rel) for rel in evaluation_sources},
        expected_baseline=historic)
    return root,manifest,counts,rows,cfg,historic,contract


def build(cfg, checkpoint, device):
    fresh=build_model(cfg)
    model=VABOnly(cfg,fresh)
    del fresh
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    require(state["epoch"]==20,"Wrong model export epoch")
    model.load_state_dict(state["model"],strict=True)
    model.eval().requires_grad_(False).to(device)
    base=model.backbone.base
    grid=base.patch_embed
    require((grid.num_y,grid.num_x,base.embed_dim)==(21,10,768),"Unexpected patch grid")
    require(tuple(grid.proj.kernel_size)==(16,16) and tuple(grid.proj.stride)==(12,12),"Unexpected patch kernel")
    require(all(b.attn.num_heads==12 for b in blocks(model)),"Unexpected attention head count")
    return model


def batch_inputs(root, transform, rows, device):
    return dict(images=torch.stack([transform(read_image(str(root/r[0]))) for r in rows]).to(device),
                camids=torch.tensor([r[2]-1 for r in rows],device=device),viewids=[r[3] for r in rows])


def provenance_arrays(rows):
    return dict(image_key=np.asarray([r[0] for r in rows]),pid=np.asarray([r[1] for r in rows]),
                camera=np.asarray([r[2] for r in rows]),view=np.asarray([r[3] for r in rows]))


def verify_unit(data, rows, keys):
    for name, value in provenance_arrays(rows).items():
        if not np.array_equal(data[name],value):
            raise ValueError(f"Shard order/metadata mismatch: {name}")
    for key in keys:
        v=data[key]
        if v.shape!=(len(rows),768) or v.dtype!=np.float32 or not np.isfinite(v).all():
            raise ValueError(f"Invalid {key} feature shard")
    if "attn" in data and (data["attn"].shape!=(3,12,12,5) or not np.isfinite(data["attn"]).all() or
                           data["heads"].shape!=(3,12,2,12,12) or not np.isfinite(data["heads"]).all()):
        raise ValueError("Invalid attention aggregation")


def aggregate_stats(stats, heads, batch_rows):
    a,h=torch.stack(stats,dim=1),torch.stack(heads,dim=1)
    selection=[list(range(len(batch_rows)))]+[[i for i,r in enumerate(batch_rows) if r[3]==view] for view in GROUPS[1:]]
    return (torch.stack([a[idx].sum(0) for idx in selection]).cpu().numpy(),
            torch.stack([h[idx].sum(0) for idx in selection]).cpu().numpy())


def forward_cache(folder, args, model, rows, transform, root, fingerprint, say, enabled=None):
    name="main" if enabled is None else next(k for k,v in INTERVENTIONS.items() if v==enabled)
    cache=folder/"cache"/name
    cache.mkdir(parents=True,exist_ok=True)
    main=enabled is None
    do_attention=main and not args.skip_attention
    keys=FEATURES if do_attention else [k for k in FEATURES if not k.startswith("Patt")] if main else [name]
    batch=args.eval_batch_size
    elapsed=0.
    paths=[]
    oom=[]
    sample_files={}
    for view in GROUPS[1:]:
        candidates=[r[0] for r in rows if r[3]==view]
        sample_files.update({key:view for key in random.Random(args.seed).sample(candidates,min(10,len(candidates)))})
    say(progress(f"{name} forward",0,len(rows)))
    for start in range(0,len(rows),UNIT):
        subset=rows[start:start+UNIT]
        path=cache/f"{start:05}.npz"
        meta=dict(fingerprint=fingerprint,mode=name,start=start,stop=start+len(subset))
        if path.is_file():
            try:
                # The previous write was sealed with a byte-level hash, so
                # resume avoids decompressing all feature arrays just to check them.
                receipt=read(path.with_suffix(".json"))
                require(receipt["meta"]==meta and sha(path)==receipt["sha256"],"Shard checksum differs")
                elapsed+=receipt["seconds"]
                paths.append(path)
                say(progress(f"{name} forward",start+len(subset),len(rows))+" | cache")
                continue
            except (ValueError,KeyError,OSError):
                say(f"{name}: recomputing corrupt shard {path.name}")
        pos=0
        pieces={key:[] for key in keys}
        attn_sums=np.zeros((3,12,12,5),dtype=np.float64)
        head_sums=np.zeros((3,12,2,12,12),dtype=np.float64)
        local_heat={}
        began=time.monotonic()
        while pos<len(subset):
            take=subset[pos:pos+batch]
            indices=tuple(i for i,r in enumerate(take) if r[0] in sample_files)
            try:
                with torch.inference_mode():
                    sample=batch_inputs(root,transform,take,args.device)
                    if main:
                        features,stats,heads,heat=extract(model,sample,attention=do_attention,
                                                          heat_indices=indices)
                        if do_attention:
                            current_a,current_h=aggregate_stats(stats,heads,take)
                    else:
                        with intervention(model,enabled):
                            g,v=model.backbone(*inputs(model,sample))
                        features={name:(g-v if 12 in enabled else g).flatten(1)}
                    arrays={key:value.cpu().numpy() for key,value in features.items()}
            except torch.cuda.OutOfMemoryError:
                if batch==1:
                    raise
                new=max(1,batch//2)
                oom.append([batch,new])
                batch=new
                sample=features=stats=heads=heat=None
                arrays=None
            if arrays is None:
                torch.cuda.empty_cache()
                say(f"{name}: CUDA OOM; reducing inference batch to {batch}")
                continue
            for key, value in arrays.items():
                pieces[key].append(value)
            if do_attention:
                attn_sums+=current_a
                head_sums+=current_h
                for layer, values in heat.items():
                    for j, i in enumerate(indices):
                        local_heat.setdefault(take[i][0],{})[f"L{layer:02}"]=values[j].cpu().numpy()
            pos+=len(take)
        payload={key:np.concatenate(chunks) for key,chunks in pieces.items()}
        payload.update(provenance_arrays(subset))
        if do_attention:
            payload.update(attn=attn_sums,heads=head_sums,examples=np.asarray(list(local_heat)),
                           heat=np.asarray([np.stack(list(v.values())) for v in local_heat.values()],dtype=np.float32))
        verify_unit(payload,subset,keys)
        save_shard(path,payload,meta)
        seconds=time.monotonic()-began
        durable_json(path.with_suffix(".json"),dict(meta=meta,sha256=sha(path),seconds=seconds,
                                                    actual_batch=batch,oom=oom))
        elapsed+=seconds
        paths.append(path)
        done=start+len(subset)
        say(progress(f"{name} forward",done,len(rows))+f" | batch {batch} | ETA {elapsed*(len(rows)-done)/done:.0f}s")
    return paths,elapsed


def vector(paths, key):
    arrays=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as shard:
            arrays.append(shard[key])
    return np.concatenate(arrays)


class Retrieval:
    def __init__(self, rows, manifest, device, size):
        indices={r[0]:i for i,r in enumerate(rows)}
        self.device,self.size=device,size
        self.protocols={}
        self.base={}
        for name in EXPECTED:
            parts=[manifest["protocols"][name][key] for key in ("query","gallery")]
            qi,gi=([indices[r[0]] for r in p] for p in parts)
            qp,gp=(np.asarray([r[1] for r in p]) for p in parts)
            qc,gc=(np.asarray([r[4] for r in p]) for p in parts)
            valid=((qp[:,None]==gp) & (qc[:,None]!=gc)).any(1)
            self.protocols[name]=(qi,gi,qp,gp,qc,gc,valid)

    def score(self, data, weight=None, baseline=False, verified=None, label=None):
        began=time.monotonic()
        norm=F.normalize(torch.from_numpy(data).to(self.device),dim=1)
        result=[]
        done=0
        total=sum(len(parts[0]) for parts in self.protocols.values())
        for name,(qi,gi,qp,gp,qc,gc,valid) in self.protocols.items():
            q,g=norm[qi],norm[gi]
            cached=[]
            rank,ap,n=0.,0.,0
            protocol_start=time.monotonic()
            for start in range(0,len(q),self.size):
                end=min(start+self.size,len(q))
                if label and sys.stdout.isatty():
                    print(progress(f"{label} {name}",done,total),end="\r",flush=True)
                done+=end-start
                # Preserve native FP32 distance direction and unmodified rank tie policy.
                distance=(1-q[start:end]@g.T).cpu().numpy()
                if baseline:
                    cached.append(distance)
                    if verified is not None:
                        continue
                if weight is not None:
                    distance=(1-weight)*self.base[name][start:end]+weight*distance
                mask=valid[start:end]
                if mask.any():
                    cmc,values,_=evaluate_rank(distance[mask],qp[start:end][mask],gp,qc[start:end][mask],
                                               gc,max_rank=1,use_cython=False)
                    n+=len(values)
                    rank+=float(cmc[0])*len(values)
                    ap+=float(sum(values))
            if baseline:
                self.base[name]=np.concatenate(cached)
                if verified is not None:
                    result.append(verified[name])
                    continue
            require(n==int(valid.sum()) and n>0,f"Unexpected valid query count in {name}")
            result.append(dict(protocol=name,rank1=100*rank/n,mAP=100*ap/n,valid_queries=n,
                               elapsed_sec=time.monotonic()-protocol_start,status="COMPLETE"))
        if label and sys.stdout.isatty():
            print(progress(label,total,total),flush=True)
        return result,time.monotonic()-began


def sample_pairs(rows, seed, maximum=20000):
    by_pid={}
    for i, row in enumerate(rows):
        by_pid.setdefault(row[1],{}).setdefault(row[3],[]).append(i)
    rng=random.Random(seed)
    pools=[]
    for sides in by_pid.values():
        pairs=[(a,g) for a in sides.get("Aerial",()) for g in sides.get("Ground",())]
        if pairs:
            rng.shuffle(pairs)
            pools.append(pairs)
    rng.shuffle(pools)
    from itertools import islice, zip_longest
    positive=list(islice((pair for row in zip_longest(*pools) for pair in row if pair is not None),maximum))
    av=[k for k,v in by_pid.items() if v.get("Aerial")]
    gv=[k for k,v in by_pid.items() if v.get("Ground")]
    negative=set()
    for _ in range(maximum*5 if len(set(av+gv))>1 and av and gv else 0):
        if len(negative)==maximum:
            break
        a,g=rng.choice(av),rng.choice(gv)
        if a!=g:
            negative.add((rng.choice(by_pid[a]["Aerial"]),rng.choice(by_pid[g]["Ground"])))
    return positive,sorted(negative)


def stats_row(layer, group, name, values):
    values=np.asarray(values)
    row=dict(layer=layer,group=group,statistic=name,n=len(values),status="COMPLETE" if len(values) else "SKIPPED")
    if len(values):
        row.update(mean=float(values.mean()),p05=float(np.quantile(values,.05)),median=float(np.median(values)),
                   p95=float(np.quantile(values,.95)))
    return row


def geometry(paths, rows, layer, pairs):
    g,v,G=(torch.from_numpy(vector(paths,f"{f}{layer:02}")) for f in ("g","v","G"))
    values=(F.cosine_similarity(g,v).numpy(),(v.norm(dim=1)/g.norm(dim=1).clamp_min(1e-12)).numpy())
    result=[]
    for group in GROUPS:
        mask=np.asarray([group=="ALL" or r[3]==group for r in rows])
        for name,x in zip(("cos_g_v","norm_v_over_g"),values):
            result.append(stats_row(layer,group,name,x[mask]))
    for name, indices in zip(("same_pid","different_pid"),pairs):
        for label, feat in (("g",g),("G",G)):
            normal=F.normalize(feat,dim=1)
            distances=[]
            for start in range(0,len(indices),1024):
                a,b=np.asarray(indices[start:start+1024]).T
                distances.extend((1-(normal[a]*normal[b]).sum(1)).tolist())
            result.append(stats_row(layer,"Aerial→Ground",f"{name}_{label}_distance",distances))
    return result


def d_stats(paths, rows):
    counts=[sum(group=="ALL" or r[3]==group for r in rows) for group in GROUPS]
    a=np.zeros((3,12,12,5)); h=np.zeros((3,12,2,12,12))
    for path in paths:
        with np.load(path,allow_pickle=False) as f:
            a+=f["attn"]
            h+=f["heads"]
    detailed=[]; pairs=[]
    for j,group in enumerate(GROUPS):
        if not counts[j]:
            continue
        for li in range(12):
            for head in range(12):
                detailed.append(dict(layer=li+1,group=group,head=head+1,n=counts[j],
                                     **dict(zip(ATTN,(a[j,li,head]/counts[j]).tolist()))))
            for t,token in enumerate(("CLS","View")):
                for u in range(12):
                    for v in range(u+1,12):
                        pairs.append(dict(layer=li+1,group=group,token=token,head_a=u+1,head_b=v+1,
                                          n=counts[j],mean_cosine=h[j,li,t,u,v]/counts[j]))
    return detailed,pairs


def flatten(record, **extra):
    return [dict(row,**extra) for row in record]


def deltas(records, base):
    reference={r["protocol"]:r for r in base}
    return [dict(r,delta_rank1_pp=r["rank1"]-reference[r["protocol"]]["rank1"],
                 delta_mAP_pp=r["mAP"]-reference[r["protocol"]]["mAP"]) for r in records]


def group_tables(jobs):
    for prefix in ("A","B","C1","C2","geometry","D","heads"):
        yield prefix,[r for k,v in jobs.items() if k.split("/")[0]==prefix for r in v]


def attention_examples(folder, paths, root):
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest=folder/"attention_examples"
    dest.mkdir(exist_ok=True)
    examples=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as z:
            for key,values in zip(z["examples"],z["heat"],strict=True):
                name=digest(str(key))[:12]
                examples.append(dict(image_key=str(key),file=f"{name}.png"))
                target=dest/f"{name}.png"
                if target.is_file():
                    continue
                with Image.open(root/str(key)) as src:
                    rgb=np.asarray(src.convert("RGB").resize((128,256),Image.Resampling.BICUBIC))
                fig,axes=plt.subplots(2,4,figsize=(8,7))
                try:
                    for i,layer in enumerate((3,6,9,12)):
                        for token in range(2):
                            ax=axes[token,i]
                            coverage=np.zeros((256,128),dtype=np.float32)
                            summed=np.zeros_like(coverage)
                            for offset,weight in enumerate(values[i,token]):
                                y,x=divmod(offset,10)
                                sl=(slice(y*12,y*12+16),slice(x*12,x*12+16))
                                coverage[sl]+=1
                                summed[sl]+=weight
                            overlay=np.divide(summed,coverage,out=np.zeros_like(summed),where=coverage>0)
                            ax.imshow(rgb)
                            ax.imshow(np.ma.masked_where(coverage==0,overlay),cmap="magma",alpha=.65)
                            ax.set_title(f"{('CLS','View')[token]} L{layer}")
                            ax.axis("off")
                    fig.tight_layout()
                    fig.savefig(target,dpi=95)
                finally:
                    plt.close(fig)
    durable_json(dest/"manifest.json",dict(overlay="Mean head weight, 16x16 patches at stride 12; average overlaps.",
                                          items=examples))


def figures(folder, tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest=folder/"figures"
    dest.mkdir(exist_ok=True)
    for metric in ("rank1","mAP"):
        fig, axes=plt.subplots(2,2,figsize=(11,7),sharex=True)
        for protocol,ax in zip(EXPECTED,axes.flat):
            for kind in KINDS:
                series={r["layer"]:r[metric] for r in tables["A"] if r["feature"]==kind and r["protocol"]==protocol}
                if series:
                    ax.plot(LAYERS,[series.get(i,np.nan) for i in LAYERS],marker=".",label=kind)
            ax.set_title(protocol); ax.set_ylabel(metric+" (%)")
        if tables["A"]:
            axes.flat[0].legend(ncol=3,fontsize=8)
            fig.tight_layout()
            fig.savefig(dest/f"A_{metric}.png",dpi=130)
        plt.close(fig)
    if tables["B"]:
        labels=list(dict.fromkeys(f"{r['aux_type']}{r['layer']:02}" for r in tables["B"] if r["weight"]==.2))
        values={(f"{r['aux_type']}{r['layer']:02}",r["protocol"]):r["delta_mAP_pp"] for r in tables["B"] if r["weight"]==.2}
        fig,ax=plt.subplots(figsize=(6,max(3,len(labels)*.19)))
        matrix=[[values.get((label,proto),np.nan) for proto in EXPECTED] for label in labels]
        image=ax.imshow(matrix,aspect="auto",cmap="coolwarm")
        ax.set_xticks(range(4),EXPECTED); ax.set_yticks(range(len(labels)),labels,fontsize=7)
        fig.colorbar(image,label="mAP gain (pp)"); fig.tight_layout(); fig.savefig(dest/"B_fusion.png",dpi=130)
        plt.close(fig)
    if tables["C1"]:
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax, metric in zip(axes,("rank1","mAP")):
            for label in EXPECTED:
                series={r["layer"]:r[f"delta_{metric}_pp"] for r in tables["C1"] if r["protocol"]==label}
                ax.plot(LAYERS,[series.get(i,np.nan) for i in LAYERS],label=label)
            ax.axhline(0,color="gray",lw=.7); ax.set_title(metric+" delta (pp)"); ax.legend()
        fig.tight_layout(); fig.savefig(dest/"C1_delta.png",dpi=130); plt.close(fig)
    if tables["D"]:
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,key in zip(axes,("cls_view_cosine","top10_overlap")):
            for group in GROUPS:
                ax.plot(LAYERS,[np.mean([r[key] for r in tables["D"] if r["group"]==group and r["layer"]==i])
                               for i in LAYERS],label=group)
            ax.set_title(key); ax.legend()
        fig.tight_layout(); fig.savefig(dest/"D_attention.png",dpi=130); plt.close(fig)


def markdown_table(lines, rows, fields):
    def cell(value):
        if value is None:
            return "—"
        if isinstance(value,(float,np.floating)):
            return f"{value:.6f}"
        return str(value).replace("|",r"\|").replace("\r"," ").replace("\n"," ")
    lines.append("| "+" | ".join(fields)+" |")
    lines.append("|"+"|".join("---" for _ in fields)+"|")
    lines.extend("| "+" | ".join(cell(row.get(field)) for field in fields)+" |" for row in rows)


def report(folder, state, runtime, contract):
    jobs=state["jobs"]
    tables=dict(group_tables(jobs))
    metric_fields=["protocol","rank1","mAP","valid_queries","elapsed_sec","status"]
    delta_fields=["delta_rank1_pp","delta_mAP_pp"]
    mappings={
        "baseline_metrics":(jobs.get("baseline",[]),metric_fields),
        "A_layer_metrics":(tables["A"],["layer","feature",*metric_fields]),
        "B_fusion_metrics":(tables["B"],["aux_type","layer","weight",*metric_fields,*delta_fields]),
        "C1_subtraction_metrics":(tables["C1"],["layer",*metric_fields,*delta_fields]),
        "C1_geometry_stats":(tables["geometry"],["layer","group","statistic","n","mean","median","p05","p95","status"]),
        "C2_intervention_metrics":(tables["C2"],["mode","enabled_layers",*metric_fields,*delta_fields]),
        "D_attention_stats":(tables["D"],["layer","group","head","n",*ATTN]),
        "D_head_similarity":(tables["heads"],["layer","group","token","head_a","head_b","n","mean_cosine"]),
    }
    for name,(rows,fields) in mappings.items():
        csv_file(folder/f"{name}.csv",rows,fields)
    lines=["# VAB Only E20｜CARGO A/B/C/D","",
           f"狀態 **{state['status']}**。{state.get('reason','')}",
           f"候選驗證 {contract['images']} 張。固定 FP32、BN 前輸出、原版 Plain cosine。","",
           "第 1–11 層從 Block 完成後讀 g、v 和 Patch，再依原模型扣除。第 12 層先走 b1 的最後 Block 與原生 LayerNorm，再取 g−v。中間層已受較早層的扣除影響。",
           "Attention 讀取原生 softmax，保留 CLS／View 對 Patch 的兩行，各行重新正規化。","",
           "## 基準","",
           "| 協議 | 原 Rank-1 / mAP | 本次 Rank-1 / mAP | 有效 Query |",
           "|---|---:|---:|---:|"]
    for row in jobs.get("baseline",[]):
        old=contract["expected_baseline"][row["protocol"]]
        lines.append(f"| {row['protocol']} | {old['rank1_pct']:.4f} / {old['map_pct']:.4f} | "
                     f"{row['rank1']:.4f} / {row['mAP']:.4f} | {row['valid_queries']} |")
    lines+=["","## A／B 逐層與融合","",
            "表中只使用已完成的比較。中間層讀出分數反映當前讀法的可用性。","",
            "| 協議 | G 最佳 Rank-1 層 | G 最佳 mAP 層 | G12 mAP | Patch 最佳 mAP 讀出 | View 最佳 mAP 層 |",
            "|---|---|---|---:|---|---|"]
    def best_label(rows,key="mAP"):
        if not rows:
            return "待完成"
        r=max(rows,key=lambda r:r[key])
        return f"{r['feature']}{r['layer']} ({r[key]:.2f})"
    for proto in EXPECTED:
        rows=[r for r in tables["A"] if r["protocol"]==proto]
        g=[r for r in rows if r["feature"]=="G"]
        level12=next((r for r in g if r["layer"]==12),None)
        value=f"{level12['mAP']:.2f}" if level12 else "待完成"
        lines.append(f"| {proto} | {best_label(g,'rank1')} | {best_label(g)} | {value} | "
                     f"{best_label([r for r in rows if r['feature'].startswith('P')])} | "
                     f"{best_label([r for r in rows if r['feature']=='v'])} |")
    for kind in ("Pmean","Pmax","Patt"):
        labels=[f"{p} {best_label([r for r in tables['A'] if r['feature']==kind and r['protocol']==p])}" for p in EXPECTED]
        lines.append(f"\n{kind} 各協議最佳 mAP。"+"、".join(labels)+"。")
    lines+=["","固定 20% 融合依 AG mAP 選出表內候選，保留其他協議的變化。",""]
    for is_patch,label in ((True,"Patch"),(False,"較早 Global")):
        rows=[r for r in tables["B"] if r["weight"]==.2 and r["protocol"]=="AG"
              and (r["aux_type"].startswith("P") if is_patch else r["aux_type"]=="G")]
        if rows:
            top=max(rows,key=lambda r:(r["delta_mAP_pp"],-r["layer"]))
            matching=[r for r in tables["B"] if r["weight"]==.2 and r["aux_type"]==top["aux_type"] and r["layer"]==top["layer"]]
            lines.append(f"- {label} {top['aux_type']}{top['layer']}，mAP 差值（pp） "+"、".join(
                         f"{r['protocol']} {r['delta_mAP_pp']:+.3f}" for r in matching)+"。")
        else:
            lines.append(f"- {label} 待完成。")
    lines+=["","## C／D 扣除與注意力",""]
    cs=[r for r in tables["C1"] if r["protocol"]=="AG"]
    if cs:
        lines.append("AG 各層扣除前後 mAP 差值（pp）。"+"、".join(
            f"{r['layer']} {r['delta_mAP_pp']:+.3f}" for r in cs)+"。")
    for label in ("same_pid","different_pid"):
        v={r["statistic"]:r.get("mean") for r in tables["geometry"] if r["layer"]==12}
        before,after=(v.get(f"{label}_{key}_distance") for key in ("g","G"))
        if before is not None and after is not None:
            lines.append(f"\n第 12 層跨視角 {label} 平均 cosine distance 為 {before:.4f} → {after:.4f}。")
    if tables["C2"]:
        lines.append("\nC2 AG mAP 相對原版差值（pp）。"+"、".join(
            f"{r['mode']} {r['delta_mAP_pp']:+.3f}" for r in tables["C2"] if r["protocol"]=="AG")
            +"。干預反映既有權重的推論敏感度。")
    if tables["D"]:
        for group in GROUPS:
            r=[r for r in tables["D"] if r["group"]==group and r["layer"]==12]
            if r:
                lines.append(f"\n{group} 共 {r[0]['n']} 張。第 12 層 CLS/View attention cosine 均值 "
                             f"{np.mean([x['cls_view_cosine'] for x in r]):.4f}。")
        for token in ("CLS","View"):
            r=[r for r in tables["heads"] if r["group"]=="ALL" and r["layer"]==12 and r["token"]==token]
            if r:
                lines.append(f"\n第 12 層 {token} 不同 head 的平均 cosine 為 {np.mean([x['mean_cosine'] for x in r]):.4f}。")
    lines+=["","Attention 差異只提供相關性線索。各協議、視角、層級與 head 的完整數據見本報告附表。","",
            "## 下一步",""]
    candidates=[r for r in tables["B"] if r["protocol"]=="AG" and r["weight"]==.2
                and r["aux_type"]!="v" and r["delta_mAP_pp"]>=.5]
    if candidates:
        top=max(candidates,key=lambda r:r["delta_mAP_pp"])
        subject="簡單 Patch pooling" if top["aux_type"].startswith("P") else "多層 Global 融合"
        lines.append(f"優先重現{subject}。候選 AG mAP 增益 {top['delta_mAP_pp']:+.3f} pp，屬同一驗證集探索。")
    elif len([k for k in jobs if k.startswith("B/") and k.endswith("/0.2")])>=48:
        lines.append("固定 20% 的 AG 掃描未達 0.5 pp。先保留純 VAB，依 C1/C2 再判斷視角解耦。")
    else:
        lines.append("現有結果尚不足以替純 VAB、多層融合、Multi-CLS 或 Hybrid CNN 排定優先順序。")
    lines+=["","## 執行狀態","",f"本次經過 {runtime['elapsed_sec']:.1f} 秒。未完成項目列於本報告附表。"]
    lines+=["","## 完整實測數據","",
            "Rank-1、mAP 以百分比呈現，delta 是百分點。展開下方表格查看各協議、各層和各 head 的原始統計。"]
    for name,(rows,fields) in mappings.items():
        lines+=["","<details>",f"<summary>{name}（{len(rows):,} 筆）</summary>",""]
        if rows:
            markdown_table(lines,rows,fields)
        else:
            lines.append("尚無完成數據。")
        lines+=["","</details>"]
    if state.get("skipped"):
        lines+=["","<details>",f"<summary>未完成或跳過（{len(state['skipped']):,} 項）</summary>",""]
        markdown_table(lines,[dict(item=k,reason=v) for k,v in sorted(state["skipped"].items())],["item","reason"])
        lines+=["","</details>"]
    fence=chr(96)*3
    lines+=["","<details>","<summary>耗時、設備與樣本統計</summary>","",fence+"json",
            json.dumps(runtime,ensure_ascii=False,indent=2),fence,"","</details>"]
    with atomic_text(folder/"REPORT.md",encoding="utf-8") as stream:
        stream.write("\n".join(lines)+"\n")
    try:
        figures(folder,tables)
    except ImportError:
        runtime["figures"]="matplotlib unavailable"


def smoke(args, root, rows, cfg):
    require(len(rows)>=4,"Expected both views")
    torch.set_num_threads(min(torch.get_num_threads(),4))
    model=build(cfg,args.checkpoint,args.device)
    transform=build_transforms(cfg,is_train=False)
    picked=[next(r for r in rows if r[3]==v) for v in GROUPS[1:]]
    start=time.monotonic()
    with torch.inference_mode():
        batch=batch_inputs(root,transform,picked,args.device)
        def clone(): return dict(batch,images=batch["images"].clone())
        features,*_=extract(model,clone(),attention=not args.skip_attention,audit=True)
        with intervention(model,LAYERS):
            g,v=model.backbone(*inputs(model,clone()))
        torch.testing.assert_close((g-v).flatten(1),features["G12"],rtol=0,atol=0)
        require(all(x.shape==(2,768) and bool(torch.isfinite(x).all()) for x in features.values()),
                "Smoke features are invalid")
        require(bool((features["G12"].norm(dim=1)>0).all()),"Smoke G12 is zero")
    print(f"SMOKE PASSED | {len(features)} readouts, G12 bit-identical, C00 parity | {time.monotonic()-start:.2f}s")
    return model


def run(args, folder, root, manifest, counts, rows, cfg, historic, contract, started):
    state_file=folder/"status.json"
    lockfile=folder/"run_manifest.json"
    fingerprint=digest(contract)
    if lockfile.is_file():
        require(args.resume,"Existing run requires --resume")
        require(read(lockfile)["fingerprint"]==fingerprint,"Run fingerprint mismatch; select a new --run-id")
    else:
        durable_json(lockfile,dict(fingerprint=fingerprint,**contract))
    state=read(state_file) if state_file.is_file() else {"jobs":{},"skipped":{}}
    state["status"]="RUNNING"
    state.pop("reason",None)
    jobs=state["jobs"]
    runtime={"retrieval_seconds":0.}
    def say(message):
        line=f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}"
        print(line,flush=True)
        with (folder/"run.log").open("a",encoding="utf-8") as logfile:
            logfile.write(line+"\n")
    def commit(key, value):
        jobs[key]=value
        durable_json(state_file,state)
    bound=[*PRIMARY,*[key for key in FEATURES if key not in PRIMARY]]
    targets={"A":[f"A/{k}" for k in FEATURES],"B":[f"B/{k}/{w}" for k,w in B_PLAN],
             "C1":[f"C1/{i}" for i in LAYERS],"geometry":[f"geometry/{i}" for i in LAYERS],
             "C2":[f"C2/{k}" for k in INTERVENTIONS],"D":["D/full","heads/full"]}
    try:
        model=smoke(args,root,rows,cfg)
        transform=build_transforms(cfg,is_train=False)
        if args.device=="cuda":
            torch.backends.cuda.matmul.allow_tf32=False
            torch.cuda.reset_peak_memory_stats()
        paths,elapsed=forward_cache(folder,args,model,rows,transform,root,fingerprint,say)
        runtime["main_forward_with_cache_write_sec"]=elapsed
        meta=[read(path.with_suffix(".json")) for path in paths]
        runtime["main_actual_batches"]=sorted({entry["actual_batch"] for entry in meta})
        runtime["main_oom_batch_reductions"]=sorted({tuple(change) for entry in meta for change in entry["oom"]})
        from hashlib import sha256
        g12=vector(paths,"G12")
        features_sha=sha256(g12.tobytes()).hexdigest()
        previous=state.get("baseline_proof",{})
        reusable=previous.get("feature_sha")==features_sha and len(jobs.get("baseline",[]))==4
        retrieval=Retrieval(rows,manifest,previous["device"] if reusable else args.device,
                            args.query_chunk_size)
        verified={r["protocol"]:r for r in jobs["baseline"]} if reusable else None
        def matches(r):
            old=historic[r["protocol"]]
            return (r["valid_queries"]==counts[r["protocol"]][2]==old["n_valid_query"] and
                    abs(r["rank1"]-old["rank1_pct"])<=.02 and abs(r["mAP"]-old["map_pct"])<=.02)
        baseline,secs=retrieval.score(g12,baseline=True,verified=verified,label="P0 G12")
        runtime["retrieval_seconds"]+=secs
        durable_json(folder/"baseline_attempt.json",baseline)
        if not all(map(matches,baseline)) and args.device=="cuda":
            say("GPU cosine parity differs; checking the historical CPU distance path")
            retrieval=Retrieval(rows,manifest,"cpu",args.query_chunk_size)
            baseline,secs=retrieval.score(g12,baseline=True,label="P0 CPU G12")
            runtime["retrieval_seconds"]+=secs
            durable_json(folder/"baseline_cpu_attempt.json",baseline)
        require(all(map(matches,baseline)),"G12 parity exceeds 0.02 pp; see baseline attempt JSON files")
        runtime["retrieval_device"]=retrieval.device
        state["baseline_proof"]=dict(feature_sha=features_sha,device=retrieval.device)
        commit("baseline",baseline)
        commit("A/G12",flatten(baseline,feature="G",layer=12))
        commit("C2/C00",flatten(deltas(baseline,baseline),mode="C00",enabled_layers="1–12"))
        say("P0 G12 baseline verified across four protocols")
        if not args.skip_attention and "D/full" not in jobs:
            attention,heads=d_stats(paths,rows)
            commit("heads/full",heads)
            commit("D/full",attention)
        if not args.skip_attention:
            say(progress("D Attention",12,12))
        pairs=sample_pairs(rows,args.seed)
        runtime["pair_policy"]=dict(seed=args.seed,positive=len(pairs[0]),negative=len(pairs[1]),
                                    types="Aerial-Ground, same PID or different PID")
        def a(key):
            ident=f"A/{key}"
            if ident not in jobs:
                values,secs=retrieval.score(vector(paths,key),label=ident)
                runtime["retrieval_seconds"]+=secs
                commit(ident,flatten(values,feature=key[:-2],layer=int(key[-2:])))
                say(progress("A / "+key,sum(k.startswith("A/") for k in jobs),60 if args.skip_attention else 72))
        for layer in LAYERS:
            for kind in KINDS[:4]:
                a(f"{kind}{layer:02}")
            if f"C1/{layer}" not in jobs:
                commit(f"C1/{layer}",flatten(deltas(jobs[f"A/G{layer:02}"],jobs[f"A/g{layer:02}"]),layer=layer))
            if f"geometry/{layer}" not in jobs:
                commit(f"geometry/{layer}",geometry(paths,rows,layer,pairs))
                say(progress("C1 geometry",sum(k.startswith("geometry/") for k in jobs),12))
        def b(key, weight):
            ident=f"B/{key}/{weight}"
            if ident not in jobs:
                values,secs=retrieval.score(vector(paths,key),weight=weight,label=ident)
                runtime["retrieval_seconds"]+=secs
                commit(ident,flatten(deltas(values,baseline),aux_type=key[:-2],layer=int(key[-2:]),weight=weight))
                if weight==.2:
                    say(progress("B / "+key,sum(k.startswith("B/") and k.endswith("/0.2") for k in jobs),
                                 36 if args.skip_attention else 48))
                else:
                    say(progress("B sweep / "+key,sum(k.startswith("B/") and not k.endswith("/0.2") for k in jobs),
                                 3*min(2,len(options))))
        for key,weight in B_PLAN[:24]:
            b(key,weight)
        for key in bound[48:]:
            if not(args.skip_attention and key.startswith("Patt")):
                a(key)
        for key,weight in B_PLAN[24:]:
            if not(args.skip_attention and key.startswith("Patt")):
                b(key,weight)
        if not args.skip_attention:
            try:
                attention_examples(folder,paths,root)
            except ImportError:
                state["skipped"]["D/examples"]="optional plotting dependency missing"
        else:
            state["skipped"]["D/examples"]="attention disabled by user"
        # Optional sweep follows already-completed fixed 20% evidence.
        options=[]
        for key,_ in B_PLAN:
            records=jobs.get(f"B/{key}/0.2",[])
            ag=next((x["delta_mAP_pp"] for x in records if x["protocol"]=="AG"),0.)
            overall=next((x["delta_mAP_pp"] for x in records if x["protocol"]=="ALL"),0.)
            if max(ag,overall)>=.5:
                options.append((ag,overall,key))
        for _,_,key in sorted(options,reverse=True)[:2]:
            for weight in (.1,.3,.5):
                b(key,weight)
        for mode,enabled in INTERVENTIONS.items():
            if f"C2/{mode}" in jobs:
                continue
            if args.skip_c2:
                state["skipped"][f"C2/{mode}"]="user skipped"
                continue
            pts,duration=forward_cache(folder,args,model,rows,transform,root,fingerprint,say,enabled)
            runtime[f"{mode}_forward_sec"]=duration
            with torch.inference_mode():
                sample=[rows[0]]
                batch=batch_inputs(root,transform,sample,args.device)
                clean=model(dict(batch,images=batch["images"].clone()))
                with intervention(model,LAYERS):
                    g,v=model.backbone(*inputs(model,batch))
                torch.testing.assert_close(clean,(g-v).flatten(1),rtol=0,atol=0)
            values,extra=retrieval.score(vector(pts,mode),label=f"C2/{mode}")
            runtime["retrieval_seconds"]+=extra
            commit(f"C2/{mode}",flatten(deltas(values,baseline),mode=mode,enabled_layers=",".join(map(str,enabled))))
            say(progress(f"C2 / {mode}",sum(f"C2/{k}" in jobs for k in INTERVENTIONS),len(INTERVENTIONS)))
        state["status"]="COMPLETE"
    except KeyboardInterrupt:
        state.update(status="PARTIAL",reason="Interrupted by user; use --resume")
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        state.update(status="FAILED",reason=str(exc))
        say(f"FAILED | {exc}")
    finally:
        for keys in targets.values():
            for key in keys:
                if key in jobs:
                    state["skipped"].pop(key,None)
                elif key not in state["skipped"]:
                    state["skipped"][key] = ("attention disabled by user" if args.skip_attention and
                                          ("Patt" in key or key in targets["D"]) else
                                          state.get("reason","not executed"))
        runtime["elapsed_sec"]=time.monotonic()-started
        runtime["peak_allocated_gib"]=torch.cuda.max_memory_allocated()/2**30 if args.device=="cuda" else None
        runtime["peak_reserved_gib"]=torch.cuda.max_memory_reserved()/2**30 if args.device=="cuda" else None
        durable_json(state_file,state)
        report(folder,state,runtime,contract)
        durable_json(folder/"runtime.json",runtime)
        say(f"{state['status']} | {folder/'REPORT.md'}")
    return 2 if state["status"]=="FAILED" else 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=OUT/"pv4-vab20/E020-model.pth")
    p.add_argument("--eval-batch-size",type=int,default=128)
    p.add_argument("--query-chunk-size",type=int,default=64)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--run-id",default="e020")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--skip-attention",action="store_true")
    p.add_argument("--skip-c2",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--status",action="store_true")
    args=p.parse_args()
    if not args.run_id or not all(c.isascii() and (c.isalnum() or c in "-_") for c in args.run_id):
        p.error("Invalid run ID")
    if not (1<=args.eval_batch_size<=128 and args.query_chunk_size>=1):
        p.error("Use a batch size from 1 to 128 and a positive query chunk size")
    folder=OUT/"abcd-investigation"/args.run_id
    if args.status:
        if (folder/"status.json").is_file():
            state=read(folder/"status.json")
            print(state["status"],len(state["jobs"]),"finished jobs",state.get("reason",""))
        else:
            print("PENDING")
        return 0
    started=time.monotonic()
    try:
        if args.device=="cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA unavailable")
        root,manifest,counts,rows,cfg,historic,contract=setup(args)
        contract["attention_enabled"]=not args.skip_attention
        contract["initial_eval_batch"]=args.eval_batch_size
        contract["device_name"]=torch.cuda.get_device_name() if args.device=="cuda" else "CPU"
        if args.smoke:
            smoke(args,root,rows,cfg)
            return 0
        folder.mkdir(parents=True,exist_ok=True)
        with writer(folder,print):
            return run(args,folder,root,manifest,counts,rows,cfg,historic,contract,started)
    except (RuntimeError,ValueError,KeyError,OSError) as exc:
        print(f"BLOCKED | {exc}",file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
