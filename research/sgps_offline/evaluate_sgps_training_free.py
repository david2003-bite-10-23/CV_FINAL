"""Training-free SGPS alpha sweep on the locked CARGO Pilot protocols."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch
import warnings

import numpy as np
import torch
import yaml

from analyze_sgps_e120 import (WORKSPACE, WEIGHTS, SPLIT_SHA, locked_rows, log, phase,
                              prove_training_overlap, read, sample_batch)
from models import (CLIP_SHA, UPSTREAM, NEGATIVE, POSITIVE, PV4_SHA, collect_selector, pv4)
from numerics import BRANCHES, K, minmax, take
from report import audit_raw, csv_write, dump
from visa_workspace import evaluation
from visa_workspace.spec import digest, sha

ALPHAS = (0.0, .1, .2, .3, .4, .5)
PROTOCOLS = ("ALL", "AG", "GG", "AA")
CACHE = WORKSPACE/".local/sgps-e120/analysis"
PILOT = WORKSPACE/".local/hf-pilot-baselines/056b23e9591158dbe3b7d727130b43efe5c36916/personvit_experts4"
PILOT_SHA = "1a658afe7cb2f7aae676b9d84a15c960e57b5ef9459e4ea677b38ae7e6708a35"
SCORE_ATOL = 2e-5


def load_pilot(weight, device):
    from fastreid.config import CfgNode, get_cfg
    from fastreid.data.transforms import build_transforms
    from fastreid.modeling import build_model
    from safetensors.torch import load_file

    path = PILOT/"config.yaml"
    manifest = read(PILOT/"manifest.json")
    config_sha = next(x["sha256"] for x in manifest["evidence"] if x["path"]=="config.yaml")
    if (manifest["completed_epochs"], manifest["completed_iterations"], manifest["safetensors"]["sha256"],
            sha(weight), sha(path)) != (20,3620,PILOT_SHA,PILOT_SHA,config_sha):
        raise ValueError("E020 checkpoint/config evidence differs")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = get_cfg()
    cfg.set_new_allowed(True)
    cfg.merge_from_other_cfg(CfgNode(raw, new_allowed=True))
    b = cfg.MODEL.BACKBONE
    if (cfg.DATASETS.NAMES, cfg.SEED, cfg.SOLVER.MAX_EPOCH, b.EXPERTS, b.TOP_K, b.GRAPH_TOP_K,
        b.GRAPH_PER_QUERY, b.EXPERT_KV, b.ROUTER_INPUT) != (("CARGO_VAL",),0,20,4,2,64,False,"global","view"):
        raise ValueError("Historical E020 config is not the native fixed PV4 pilot")
    if "teacher_e240" not in b.PRETRAIN_PATH.lower() or not b.PRETRAIN:
        raise ValueError("E020 PersonViT Teacher E240 evidence absent")
    init_ref = b.PRETRAIN_PATH
    b.PRETRAIN, b.PRETRAIN_PATH = False, ""
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.HEADS.NUM_CLASSES = 2250
    cfg.DATASETS.TESTS = ()
    cfg.freeze()
    net = build_model(cfg)
    net.load_state_dict(load_file(str(weight)), strict=True)
    net.eval().requires_grad_(False).to(device)
    embed = net.backbone.base.patch_embed
    conv = embed.proj
    if getattr(net.backbone,"workspace_e6",False) or conv.dilation != (1,1):
        raise ValueError("E020 has incompatible selector")
    grid = dict(size=list(embed.img_size),grid=[embed.num_y,embed.num_x],kernel=list(conv.kernel_size),
                stride=list(conv.stride),padding=list(conv.padding),patches=embed.num_patches,
                order="row-major",indices="zero-based")
    tf = build_transforms(cfg,is_train=False)
    meta = dict(config_sha=config_sha,preprocessing=str(tf),native_config=raw,
                checkpoint=PILOT_SHA,init_source=init_ref,manifest_sha=sha(PILOT/"manifest.json"),
                reference=manifest["final_eval_from_log"])
    return net, tf, grid, meta


def cache_for(directory, held, grid, tf, root, model_tag, model_meta):
    p = read(directory/"provenance.json")
    lock = read(directory/"run_lock.json")
    rows = read(directory/"rows.json")
    raw_path = directory/"raw_scores.npz"
    cache_sha = sha(raw_path)
    if (p["run_type"],p["n_images"],p["n_ids"],p["split_sha"],p["branch_order"],p["grid"],
            p["pv4"]["hf"]["sha256"],p["dense"]["commit"],p["dense"]["clip_sha"],p["raw_sha"]) != (
            "full",5084,250,SPLIT_SHA,list(BRANCHES),grid,PV4_SHA,UPSTREAM,CLIP_SHA,cache_sha):
        raise ValueError("SGPS cache provenance differs")
    if (p["concepts"]!=dict(positive=list(POSITIVE),negative=list(NEGATIVE)) or
            p["pv4"]["preprocessing"]!=str(tf) or p["fingerprint"]!=lock["fingerprint"]
            or digest(lock["details"])!=lock["fingerprint"] or digest(rows)!=lock["details"]["row_identity"]
            or Path(lock["details"]["dataset_root"]).resolve()!=root
            or sorted(rows)!=sorted(held)):
        raise ValueError("SGPS cache image metadata or transform differs")
    if model_tag=="E120" and p["pv4"]["config_sha"]!=model_meta["config_sha"]:
        raise ValueError("PV4 E120 cache configuration differs")
    with (directory/"image_manifest.csv").open(encoding="utf-8-sig",newline="") as f:
        seen = [[r["image_key"],int(r["pid"]),int(r["camera"]),r["view"]] for r in csv.DictReader(f)]
    if seen!=rows:
        raise ValueError("Cache CSV rows differ")
    with np.load(raw_path,allow_pickle=False) as source:
        raw = dict(source)
    audit_raw(rows,raw)
    for name in ("cosine_raw","cosine_norm","fused_scores","semantic_raw","semantic_norm"):
        if raw[name].dtype!=np.float32:
            raise ValueError(f"Invalid cache dtype: {name}")
    semantic, flat = minmax(raw["semantic_raw"])
    if not (np.array_equal(semantic,raw["semantic_norm"]) and np.array_equal(flat,raw["flat_semantic"])):
        raise ValueError("Semantic normalization or constant flags differ")
    return raw,{r[0]:i for i,r in enumerate(rows)},cache_sha,dir_proof(p)


def dir_proof(p):
    return {k:p[k] for k in ("dense","align","grid","concepts","split_sha","valid_image_coverage")}


def select(scores, native, semantic, flat, alpha):
    c, flat_cos = minmax(scores)
    if not alpha:
        return native, c, flat_cos
    remaining = scores.copy()
    np.put_along_axis(remaining,native,-np.inf,axis=-1)
    tail = np.argsort(-remaining,axis=-1,kind="stable")[...,:scores.shape[-1]-K]
    order = np.concatenate((native,tail),axis=-1)
    fused = (1-alpha)*c + alpha*semantic
    perm = np.argsort(-take(fused,order),axis=-1,kind="stable")[...,:K]
    choices = take(order,perm)
    choices[flat] = native[flat]
    return choices,fused,flat_cos


def compare_indices(actual, expected, ref_scores, tolerance):
    # Validate each ranked position. Permit changes only when the reference scores tie within numeric error.
    moved = actual!=expected
    if np.any(np.abs(take(ref_scores,actual)-take(ref_scores,expected))[moved]>tolerance):
        raise ValueError("Cached ranking differs beyond a floating-point tie")
    return result_counts(actual,expected)


def result_counts(a,b):
    return np.stack(((a!=b).any(-1),(np.sort(a,axis=-1)!=np.sort(b,axis=-1)).any(-1)),axis=-1)


def modified_forward(model, batch, grid, alpha, raw=None, ids=None, require_e120=False):
    topk = torch.Tensor.topk
    site = type(model.backbone).forward.__code__
    observed = []

    def interceptor(scores,*args,**kwargs):
        output = topk(scores,*args,**kwargs)
        if (sys._getframe(1).f_code is not site or scores.ndim!=2
                or scores.shape[-1]!=grid["patches"] or output.indices.shape[-1]!=K):
            return output
        branch=len(observed)
        if branch>=2:
            raise ValueError("Unexpected third native DLFM selector")
        s=scores.detach().cpu().float().numpy()
        native=output.indices.cpu().numpy()
        semantic = raw["semantic_norm"][ids] if raw is not None else None
        flat = raw["flat_semantic"][ids] if raw is not None else None
        choices, values, flat_cos = select(s,native,semantic,flat,alpha)
        if not np.isfinite(s).all() or np.any(np.diff(np.sort(choices,axis=-1),axis=-1)==0):
            raise ValueError("Invalid native scores or non-unique selected indices")
        proof = {}
        if require_e120:
            ref=raw["cosine_raw"][ids,branch]
            error=np.max(np.abs(s-ref),axis=-1)
            if np.any(error>SCORE_ATOL):
                raise ValueError(f"E120 native scores exceed tolerance (max={error.max():g})")
            proof["raw_max_error"]=error
            proof["native_ties"]=compare_indices(native,raw["native_top64_indices"][ids,branch],ref,2*SCORE_ATOL)
            if alpha==.1:
                ref=raw["fused_scores"][ids,branch]
                error=np.max(np.abs(values-ref),axis=-1)
                if np.any(error>SCORE_ATOL):
                    raise ValueError(f"E120 alpha=0.1 fused scores exceed tolerance (max={error.max():g})")
                proof["fused_max_error"]=error
                proof["fused_ties"]=compare_indices(choices,raw["fused_rank_indices"][ids,branch,:K],
                                                    ref,2*SCORE_ATOL)
        observed.append(dict(native=native,selected=choices,cosine=s,flat_cosine=flat_cos,**proof))
        if not alpha:
            return output
        indices=torch.as_tensor(choices,device=scores.device,dtype=torch.long)
        return type(output)((scores.gather(-1,indices), indices))

    with patch.object(torch.Tensor,"topk",interceptor):
        embedding=model(dict(batch,images=batch["images"].clone()))
    if len(observed)!=2 or embedding.shape!=(len(batch["images"]),1536) or not embedding.isfinite().all():
        raise ValueError("PV4 selector/embedding schema differs")
    result={key:np.stack([r[key] for r in observed],1) for key in observed[0]}
    result["embedding"]=embedding.cpu().float().numpy()
    return result


def protocol_rows(manifest, held):
    lookup={r[0]:r for r in held}
    protocols=manifest["protocols"]
    if set(protocols)!=set(PROTOCOLS):
        raise ValueError("Locked Pilot protocols missing")
    for name in PROTOCOLS:
        d=protocols[name]
        q,g=d["query"],d["gallery"]
        if (len(q),len(g))!=(d["query_count"],d["gallery_count"]) or any(lookup[r[0]]!=r[:4] for r in q+g):
            raise ValueError("Pilot protocol metadata differs")
        if len({r[0] for r in q+g})!=len(q)+len(g):
            raise ValueError("Duplicate query/gallery images")
        for role,expected in zip((q,g),{"AG":("Aerial","Ground"),"GG":("Ground","Ground"),
                            "AA":("Aerial","Aerial"),"ALL":(None,None)}[name],strict=True):
            if expected and {r[3] for r in role}!={expected}:
                raise ValueError("Unexpected protocol view")
    return protocols


def score_protocols(vectors, rows, protocols):
    lookup={r[0]:i for i,r in enumerate(rows)}
    results=[]
    for name in PROTOCOLS:
        d=protocols[name]
        q,g=d["query"],d["gallery"]
        records=q+g
        f=vectors[[lookup[r[0]] for r in records]]
        ids=np.asarray([r[1] for r in records])
        cams=np.asarray([r[4] for r in records])
        scores=evaluation.score(evaluation.distance(f,len(q),"plain"),ids,cams,len(q))
        if scores["n_valid_query"]!=d["valid_queries"]:
            raise ValueError(f"{name} valid-query count differs from locked Pilot")
        if any(not 0<=scores[k]<=100.00001 for k in ("rank1_pct","map_pct")):
            raise ValueError("Invalid Plain retrieval scores")
        results.append(dict(protocol=name,n_query=len(q),n_gallery=len(g),
                            n_no_valid_query=len(q)-scores["n_valid_query"],**scores))
    return results


def selection_summary(data, rows, semantic):
    selected,native,cosine = (data[k] for k in ("selected","native","cosine"))
    n,p=cosine.shape[0],cosine.shape[-1]
    def mask(indices):
        m=np.zeros((n,2,p),dtype=bool)
        np.put_along_axis(m,indices,True,axis=-1)
        return m
    a,b=mask(native),mask(selected)
    changed=K-(a&b).sum(-1)
    chosen_sem=np.broadcast_to(semantic[:,None],cosine.shape) if semantic is not None else None
    view=np.array([r[3] for r in rows])
    out=[]
    for name in ("ALL","Aerial","Ground"):
        group=np.ones(n,bool) if name=="ALL" else view==name
        if not group.any():
            continue
        common=(b[:,0]&b[:,1]).sum(-1)[group]
        base=(a[:,0]&a[:,1]).sum(-1)[group]
        for i,branch in enumerate(BRANCHES):
            c=changed[group,i]
            out.append(dict(view=name,branch=branch,n=int(group.sum()),replaced_mean=float(c.mean()),
                replaced_median=float(np.median(c)),replaced_p05=float(np.percentile(c,5)),replaced_p95=float(np.percentile(c,95)),
                replacement_rate=float(c.mean()/K),overlap_count=float(common.mean()),overlap_rate=float(common.mean()/K),
                original_overlap_rate=float(base.mean()/K),flat_cosine_count=int(data["flat_cosine"][group,i].sum()),
                cosine_loss=float((take(cosine,native)-take(cosine,selected))[group,i].mean()),
                semantic_gain=(float((take(chosen_sem,selected)-take(chosen_sem,native))[group,i].mean())
                               if chosen_sem is not None else None)))
    return out


def table_output(output, result):
    entries=result["runs"]
    if set(entries)!={str(a) for a in ALPHAS} or any(len(r["metrics"])!=4 for r in entries.values()):
        raise ValueError("Only complete six-by-four runs can render a sweep report")
    provenance=result["provenance"]
    model=provenance["model_tag"]
    base={r["protocol"]:r for r in entries["0.0"]["metrics"]}
    rows=[]; selected=[]
    for a in ALPHAS:
        info=entries[str(a)]
        for r in info["metrics"]:
            rows.append(dict(model=model,alpha=a,**r,delta_r1_pp=r["rank1_pct"]-base[r["protocol"]]["rank1_pct"],
                              delta_map_pp=r["map_pct"]-base[r["protocol"]]["map_pct"]))
        selected.extend(dict(model=model,alpha=a,**r) for r in info["selection"])
    csv_write(output/"metrics.csv",list(rows[0]),rows)
    csv_write(output/"selection_stats.csv",list(selected[0]),selected)
    lines=[f"# SGPS PV4 {model} Training-free Alpha Sweep","",
           f"- {provenance['evidence']['status']}。取自 CARGO train 的原 Pilot 5,084 張影像。",
           f"- Checkpoint SHA256 {provenance['checkpoint_sha']}。",
           "- Plain cosine、固定 64/64。各 α 僅替換 DLFM 第一階段原生索引。"
           "時間不含事先完成的 CLIP-DINOiser 推論，模型以 eval／inference 模式執行。",
           "", "## Rank-1 / mAP（%）",""]
    header="| α | "+" | ".join(PROTOCOLS)+" |"
    rule="|---:|"+"---:|"*4
    for name,keys in (("metrics",("rank1_pct","map_pct")),("delta",("delta_r1_pp","delta_map_pp"))):
        if name=="delta":
            lines.extend(["","## 相對 A00 的 R1 / mAP 差值（pp）",""])
        lines.extend([header,rule])
        for a in ALPHAS:
            vals=[f"{r[keys[0]]:.2f} / {r[keys[1]]:.2f}" for r in rows if r["alpha"]==a]
            lines.append(f"| {a:.1f} | "+" | ".join(vals)+" |")
    lines.extend(["","## 選取統計與前景耗時","",
        "| α | INV 替換均值 | SPE 替換均值 | INV/SPE 重疊率 | 秒 |","|---:|---:|---:|---:|---:|"])
    for a in ALPHAS:
        inv,spe=[r for r in selected if r["alpha"]==a and r["view"]=="ALL"]
        lines.append(f"| {a:.1f} | {inv['replaced_mean']:.3f} | {spe['replaced_mean']:.3f} | "
                     f"{inv['overlap_rate']:.2%} | {entries[str(a)]['phase']['seconds']:.2f} |")
    lines.extend(["","原生／融合快取回歸、指紋、GPU 峰值及資料重疊證據見 summary.json。"])
    if model=="E020":
        lines.extend(["","E020 的歷史設定與權重可核對。原訓練逐圖 manifest 缺失，獨立性標記為 UNKNOWN_TRAIN_OVERLAP。"])
    (output/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs=output/"figures"
    figs.mkdir(exist_ok=True)
    for key,title,filename in (("rank1_pct","Rank-1 (%)","rank1_vs_alpha"),("map_pct","mAP (%)","map_vs_alpha")):
        fig,ax=plt.subplots(figsize=(8,4.6))
        for p in PROTOCOLS:
            ax.plot(ALPHAS,[r[key] for r in rows if r["protocol"]==p],marker="o",label=p)
        ax.set(xlabel="SGPS alpha",ylabel=title,xticks=ALPHAS)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figs/(filename+".png"),dpi=150)
        plt.close(fig)


def state_sha(model):
    fingerprint = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        fingerprint.update(name.encode("utf-8"))
        fingerprint.update(memoryview(tensor.detach().cpu().contiguous().numpy()).cast("B"))
    return fingerprint.hexdigest()


def run(args):
    log(f"{args.model_tag} | Checking checkpoint, locked Pilot split, and SGPS cache")
    root=args.dataset_root.resolve(strict=True)
    held,keys,pids=locked_rows(args.split_manifest,root)
    manifest=read(args.split_manifest)
    protocols=protocol_rows(manifest,held)
    device=str(torch.device(args.device))
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    if args.model_tag=="E120":
        model,tf,grid,meta=pv4(WORKSPACE,args.checkpoint,WEIGHTS/"resolved.yaml",device)
        evidence=prove_training_overlap(root,meta,keys,pids)
        if evidence["status"]!="TRAIN_SEEN_IN_SAMPLE":
            raise ValueError("E120 train overlap proof differs")
    else:
        model,tf,grid,meta=load_pilot(args.checkpoint,device)
        fit,validation=manifest["train"],manifest["query"]+manifest["gallery"]
        assert not ({r[0] for r in fit}&{r[0] for r in validation} or {r[1] for r in fit}&{r[1] for r in validation})
        evidence=dict(status="UNKNOWN_TRAIN_OVERLAP",expected_split_sha=SPLIT_SHA,
                      reason="Historical E020 has a CARGO_VAL seed-0 config and matching epoch/steps, "
                             "but lacks an independently saved exact training image/PID manifest.")
    if grid["patches"]!=210 or getattr(model.backbone.base,"sie_embed",None) is not None:
        raise ValueError("Cannot share physical-camera embeddings across Pilot protocols")
    raw,lookup,cache_sha,cache_meta=cache_for(args.cache_dir,held,grid,tf,root,args.model_tag,meta)
    storage=args.output_dir
    storage.mkdir(parents=True,exist_ok=True)
    config=dict(model_tag=args.model_tag,checkpoint_sha=sha(args.checkpoint),model=meta,evidence=evidence,
                cache_sha=cache_sha,cache=cache_meta,dataset=str(root),split_sha=SPLIT_SHA,split_file_sha=sha(args.split_manifest),
                evaluator_sha=evaluation.evaluator_sha(),metric="cosine",filter="exclude same PID and evaluation camera; skip no valid matches",
                commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=WORKSPACE,text=True).strip(),
                source_sha={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name("analyze_sgps_e120.py"),
                            Path(__file__).with_name("models.py"),Path(__file__).with_name("numerics.py"))},
                alphas=ALPHAS,batch_size=args.batch_size,device=device,torch=str(torch.__version__),
                mode="full model forward, fixed selector wrapper",shape=[210,64,64],score_tolerance=SCORE_ATOL)
    config["rows_sha"]=digest(held)
    fingerprint=digest(config)
    lock=storage/"run_lock.json"
    if lock.exists() and (not args.resume or read(lock)["fingerprint"]!=fingerprint):
        raise ValueError("Output is occupied by another run; use --resume with identical settings or a new directory.")
    dump(lock,dict(fingerprint=fingerprint,provenance=config))
    dump(storage/"provenance.json",config)

    frozen_sha = state_sha(model) if args.smoke_test else None
    smoke_rows=[next(r for r in held if r[3]==v) for v in ("Aerial","Ground")]
    sample=sample_batch(root,smoke_rows,tf,device)
    plain=model(dict(sample,images=sample["images"].clone())).cpu().float().numpy()
    _,native=collect_selector(model,sample,grid,check=True)
    zero=modified_forward(model,sample,grid,0.)
    if not np.array_equal(plain,zero["embedding"]) or not np.array_equal(native,zero["selected"]):
        raise ValueError("Alpha=0 did not exactly reproduce native embeddings and indices")
    probe=[lookup[r[0]] for r in smoke_rows]
    for alpha in (.1,.2):
        modified_forward(model,sample,grid,alpha,raw,probe,args.model_tag=="E120")
    if any(p.requires_grad or p.grad is not None for p in model.parameters()) or model.training:
        raise ValueError("Train state detected in frozen inference")
    log(f"{args.model_tag} | PASS 2-image strict-load, native A00 parity, A01/A02 validation")
    if args.smoke_test:
        if state_sha(model) != frozen_sha:
            raise ValueError("Frozen model parameters or buffers changed in smoke")
        # Synthetic positives remain after excluding the same-camera identity.
        f=np.eye(2,dtype=np.float32)
        check=evaluation.score(evaluation.distance(np.concatenate((f,f)),2,"plain"),
             np.array([1,2,1,2]),np.array([0,0,1,1]),2)
        assert check==dict(rank1_pct=100.,map_pct=100.,n_valid_query=2)
        dump(storage/"smoke.json",dict(status="PASS",images=2,alpha0_max_abs=0,state_unchanged=True,mini_gallery=check))
        return

    result_file=storage/"summary.json"
    result=read(result_file) if result_file.exists() else dict(fingerprint=fingerprint,provenance=config,runs={})
    if result["fingerprint"]!=fingerprint:
        raise ValueError("Summary fingerprint mismatch")
    cached_sem=raw["semantic_norm"][[lookup[r[0]] for r in held]]
    for alpha in ALPHAS:
        key=str(alpha)
        label=f"{args.model_tag}-A{round(alpha*10):02d}"
        log(f"{label} | alpha={alpha:.1f}")
        def batch(sub,check):
            values=sample_batch(root,sub,tf,device)
            ids=[lookup[r[0]] for r in sub]
            return modified_forward(model,values,grid,alpha,raw,ids,args.model_tag=="E120")
        arrays, phase_meta=phase(storage,label,held,args.batch_size,digest([fingerprint,alpha]),batch,device)
        if arrays["image_key"].tolist()!=[r[0] for r in held] or arrays["embedding"].shape!=(5084,1536):
            raise ValueError("Run missing exact embedding coverage")
        regression={}
        for k in ("raw_max_error","fused_max_error","native_ties","fused_ties"):
            if k in arrays:
                regression[k] = (arrays[k].max(axis=0).tolist() if k.endswith("error")
                                 else dict(order_changes=arrays[k][...,0].sum(axis=0).tolist(),
                                           set_changes=arrays[k][...,1].sum(axis=0).tolist()))
        selected=selection_summary(arrays,held,cached_sem)
        if args.model_tag=="E120" and alpha==.1:
            ids=[lookup[r[0]] for r in held]
            cached=raw["fused_rank_indices"][ids,:,:K]
            reference=selection_summary(dict(selected=cached,native=raw["native_top64_indices"][ids],
                                              cosine=raw["cosine_raw"][ids],flat_cosine=raw["flat_cosine"][ids]),held,cached_sem)
            regression["historical_alpha_01"]=reference
            for actual,old in zip(selected,reference,strict=True):
                for field in ("replaced_mean","overlap_count"):
                    if abs(actual[field]-old[field])>.05:
                        raise ValueError(f"Alpha=0.1 aggregate {field} differs from historical cache")
        if key not in result["runs"]:
            timing=time.monotonic()
            metrics=score_protocols(arrays["embedding"],held,protocols)
            result["runs"][key]=dict(metrics=metrics,selection=selected,phase=phase_meta,
                                     evaluation_seconds=time.monotonic()-timing,regression=regression)
            dump(result_file,result)
    table_output(storage,result)
    log(f"Completed 6 x 4 | {storage/'REPORT.md'}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-tag",choices=("E120","E020"),default="E120")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--dataset-root",type=Path)
    p.add_argument("--split-manifest",type=Path,default=WORKSPACE/"history/local/C-P-E7/shared/split_manifest.json")
    p.add_argument("--cache-dir",type=Path,default=CACHE)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--resume",action="store_true")
    m=p.add_mutually_exclusive_group()
    m.add_argument("--smoke-test",action="store_true")
    m.add_argument("--summarize-only",action="store_true")
    args=p.parse_args()
    if not 1<=args.batch_size<=64:
        p.error("batch size must be 1–64")
    args.output_dir=(args.output_dir or WORKSPACE/".local/sgps-training-free"/
                    (args.model_tag+("-smoke" if args.smoke_test else ""))).resolve()
    try:
        if args.summarize_only:
            result=read(args.output_dir/"summary.json")
            if result["fingerprint"]!=read(args.output_dir/"run_lock.json")["fingerprint"]:
                raise ValueError("Saved summary and lock disagree")
            table_output(args.output_dir,result)
            log(f"Rebuilt {args.output_dir/'REPORT.md'}")
        else:
            warnings.filterwarnings("ignore",message=r"Cython rank evaluation .* is unavailable.*",
                                    category=UserWarning,module=r"fastreid\.evaluation\.rank")
            warnings.filterwarnings("ignore",message=r"TypedStorage is deprecated.*",
                                    category=UserWarning,module=r"fastreid\.data\.transforms\.functional")
            if args.dataset_root is None:
                cfg=yaml.safe_load((WORKSPACE/"local.yaml").read_text(encoding="utf-8"))
                args.dataset_root=Path(cfg["datasets"]["CARGO"]["root"])
            args.checkpoint=args.checkpoint or (WEIGHTS if args.model_tag=="E120" else PILOT)/"model.safetensors"
            with torch.inference_mode():
                run(args)
    except KeyboardInterrupt:
        log("Interrupted; repeat with --resume and identical settings.")
        return 130
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        log(f"BLOCKED | {exc}")
        return 2
    return 0


if __name__=="__main__":
    sys.exit(main())
