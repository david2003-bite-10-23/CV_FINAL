"""CARGO PV4 fixed-weight selection ablations and native VAB early exit."""
import argparse
from contextlib import ExitStack
import csv
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import time
import warnings
from unittest.mock import patch

import numpy as np
import torch
import yaml

from evaluate_sgps_training_free import (WORKSPACE, WEIGHTS, PILOT, CACHE, ALPHAS, PROTOCOLS, SPLIT_SHA,
    locked_rows, protocol_rows, sample_batch, selection_summary, cache_for, select, modified_forward, pv4,
    prove_training_overlap, evaluation, state_sha, read, sha, digest)
from numerics import K, minmax
from report import csv_write
from sgps_ablation_storage import writer, durable_json, units

HERE = Path(__file__).resolve().parent
DEFAULT = WORKSPACE/".local/sgps-selection-ablation"
LEGACY = WORKSPACE/".local/sgps-training-free/E120"
SWEEP = {f"A{round(a*10):02d}":a for a in ALPHAS}
RANDOM = ("RANDOM_S0","RANDOM_S1","RANDOM_S2")
FULL = (*SWEEP, "A10", *RANDOM, "BOTTOM")
LOCAL = ("A00","A02","A10",*RANDOM,"BOTTOM")
MODES = (*FULL,"GLOBAL","VAB_GLOBAL",*(f"LOCAL_{x}" for x in LOCAL))
VAB_PATH = "Vision_Transformer_ViSA.forward: self.b1(self.base(...))[:,0:1] before router; early exit at b1 hook"
SCHEMA = 1


class EarlyVAB(Exception):
    pass


def select_indices(mode, scores, native, keys, branch, semantic=None, flat=None):
    if mode in SWEEP or mode=="A10":
        return select(scores,native,semantic,flat,SWEEP.get(mode,1.))[0]
    if mode=="BOTTOM":
        return np.argsort(scores,axis=-1,kind="stable")[...,:K]
    seed=int(mode[-1])
    def random_for(key):
        payload=f"sgps-v1\0{seed}\0{branch}\0{key}".encode("utf-8")
        rng=np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(payload).digest(),"big")))
        return rng.choice(scores.shape[-1],K,replace=False)
    return np.stack([random_for(k) for k in keys])


def features(model, batch, keys, grid, mode, semantic=None, flat=None, inspect_gather=False):
    backbone=model.backbone
    site=type(backbone).forward.__code__
    captured={}
    def watch(name):
        return lambda _m,_a,out: captured.update({name:out})
    def vab(_m,_a,out):
        captured["vab"]=out[:,0:1].flatten(1)
        if mode=="VAB_GLOBAL":
            raise EarlyVAB
    selected=[]
    gathered=[]
    actual_topk=torch.Tensor.topk
    actual_gather=torch.gather
    def topk(t,*args,**kwargs):
        result=actual_topk(t,*args,**kwargs)
        if sys._getframe(1).f_code is not site or t.ndim!=2 or t.shape[1]!=grid["patches"] or result.indices.shape[-1]!=K:
            return result
        if len(selected)>=2 or not t.isfinite().all().item():
            raise ValueError("Unexpected selector call or nonfinite score")
        scores=t.detach().cpu().float().numpy()
        native=result.indices.cpu().numpy()
        chosen=select_indices(mode,scores,native,keys,len(selected),semantic,flat)
        if np.any(chosen<0) or np.any(chosen>=grid["patches"]) or np.any(np.diff(np.sort(chosen,axis=1),axis=1)==0):
            raise ValueError("Invalid selection")
        selected.append((scores,native,chosen,minmax(scores)[1]))
        if mode=="A00":
            return result
        idx=torch.as_tensor(chosen,device=t.device,dtype=torch.long)
        return type(result)((t.gather(-1,idx),idx))

    def gather(t,dim,index,*a,**kw):
        out=actual_gather(t,dim,index,*a,**kw)
        if sys._getframe(1).f_code is site and t.ndim==3 and t.shape[1]==grid["patches"] and index.shape[1]==K:
            gathered.append(index[:,:,0].cpu().numpy())
        return out

    with ExitStack() as stack:
        stack.callback(backbone.b1.register_forward_hook(vab).remove)
        if mode=="VAB_GLOBAL":
            def forbidden(*_args):
                raise ValueError("VAB early exit entered a downstream module")
            for m in (backbone.share_router,backbone.sky_router,backbone.ground_router,model.heads,model.local_heads):
                stack.callback(m.register_forward_pre_hook(forbidden).remove)
        else:
            for name,module in (("global",model.heads),("local",model.local_heads)):
                stack.callback(module.register_forward_hook(watch(name)).remove)
        stack.enter_context(patch.object(torch.Tensor,"topk",topk if mode!="VAB_GLOBAL" else actual_topk))
        if inspect_gather:
            stack.enter_context(patch.object(torch,"gather",gather))
        try:
            result=model(dict(batch,images=batch["images"].clone()))
        except EarlyVAB:
            if mode!="VAB_GLOBAL" or set(captured)!={"vab"} or selected:
                raise ValueError("Unexpected early-exit state")
            return {"vab":embedding(captured["vab"],len(keys))}
    if mode=="VAB_GLOBAL" or len(selected)!=2 or set(captured)!={"global","local","vab"}:
        raise ValueError("Native forward boundaries differ")
    if not torch.equal(torch.cat((captured["global"],captured["local"]),1),result):
        raise ValueError("Native full embedding does not recompose from head outputs")
    if inspect_gather and (len(gathered)!=2 or any(not np.array_equal(x,y[2]) for x,y in zip(gathered,selected,strict=True))):
        raise ValueError("Native gather did not use the selected indices")
    arrays={k:embedding(v,len(keys)) for k,v in captured.items() if k!="vab"}
    arrays["full"]=embedding(result,len(keys))
    for i,key in enumerate(("cosine","native","selected","flat_cosine")):
        arrays[key]=np.stack([r[i] for r in selected],axis=1)
    arrays["flat_semantic"]=np.zeros(len(keys),dtype=bool) if flat is None else flat
    return arrays


def embedding(tensor,n):
    if tensor.ndim!=2 or len(tensor)!=n or tensor.dtype!=torch.float32 or not tensor.isfinite().all().item():
        raise ValueError("Unexpected native embedding shape or precision")
    return tensor.cpu().numpy()


def dependencies(modes):
    return tuple(dict.fromkeys(m.removeprefix("LOCAL_") if m!="GLOBAL" else "A00" for m in modes))


def validate_batch(data, keys, mode, grid, dimensions):
    n=len(keys)
    if data["image_key"].tolist()!=keys or data["peak"].shape!=(2,) or data["peak"].dtype!=np.int64:
        raise ValueError("Shard rows or resource metadata malformed")
    if data["model_seconds"].shape!=() or not np.isfinite(data["model_seconds"]) or float(data["model_seconds"])<0:
        raise ValueError("Shard timing malformed")
    if mode=="VAB_GLOBAL":
        fields={"vab"}
    else:
        fields={"full","global","local"}
        for key in ("native","selected"):
            a=data[key]
            if (a.shape!=(n,2,K) or a.dtype.kind not in "iu" or np.any(a<0) or np.any(a>=grid["patches"])
                    or np.any(np.diff(np.sort(a,axis=-1),axis=-1)==0)):
                raise ValueError("Invalid selection shard")
        if data["cosine"].shape!=(n,2,grid["patches"]) or data["cosine"].dtype!=np.float32 or not np.isfinite(data["cosine"]).all():
            raise ValueError("Invalid cosine shard")
        for name,shape in (("flat_cosine",(n,2)),("flat_semantic",(n,))):
            if data[name].shape!=shape or data[name].dtype!=np.bool_:
                raise ValueError("Invalid constant-map flags")
    for key in fields:
        a=data[key]
        if a.shape!=(n,dimensions[key]) or a.dtype!=np.float32 or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key} embedding")


def legacy_lock(weight_sha, rows, evaluator_sha, cache_sha=None):
    summary=read(LEGACY/"summary.json")
    lock=read(LEGACY/"run_lock.json")
    p=lock["provenance"]
    if (digest(p)!=lock["fingerprint"] or summary["fingerprint"]!=lock["fingerprint"]
            or summary["provenance"]!=p or p["model_tag"]!="E120"
            or p["checkpoint_sha"]!=weight_sha or p["split_sha"]!=SPLIT_SHA
            or p["rows_sha"]!=digest(rows) or p["evaluator_sha"]!=evaluator_sha
            or p["metric"]!="cosine" or p["alphas"]!=list(ALPHAS)
            or (cache_sha is not None and p["cache_sha"]!=cache_sha)):
        raise ValueError("Legacy run provenance differs")
    for name,h in p["source_sha"].items():
        if sha(HERE/name)!=h:
            raise ValueError("Legacy sweep source differs: "+name)
    with (LEGACY/"metrics.csv").open(encoding="utf-8-sig",newline="") as f:
        csv_rows=list(csv.DictReader(f))
    if len(csv_rows)!=24:
        raise ValueError("Legacy metric rows incomplete")
    return lock,summary,csv_rows


def legacy_mode(mode, proof, rows, protocols):
    lock,summary,csv_rows=proof
    a=SWEEP[mode]
    old=summary["runs"][str(a)]
    n=lock["provenance"]["batch_size"]
    index=read(LEGACY/f"E120-{mode}_shards.json")
    if index["fingerprint"]!=digest([lock["fingerprint"],a]):
        raise ValueError("Legacy shard ledger provenance differs")
    checks={}
    for start in range(0,len(rows),n):
        name=f"{start:05d}.npz"
        path=LEGACY/"shards"/f"E120-{mode}"/name
        checks[name]=sha(path)
        if index["shards"].get(name)!=checks[name]:
            raise ValueError("Legacy shard checksum differs")
        with np.load(path,allow_pickle=False) as source:
            if (source["image_key"].tolist()!=[x[0] for x in rows[start:start+n]]
                    or source["embedding"].shape!=(len(rows[start:start+n]),1536)
                    or not np.isfinite(source["embedding"]).all()):
                raise ValueError("Legacy shard rows or embedding differ")
    if checks!=index["shards"] or len(old["metrics"])!=4 or {r["protocol"] for r in old["metrics"]}!=set(PROTOCOLS):
        raise ValueError("Legacy coverage differs")
    for r in old["metrics"]:
        d=protocols[r["protocol"]]
        row=next(x for x in csv_rows if float(x["alpha"])==a and x["protocol"]==r["protocol"])
        if ((r["n_query"],r["n_gallery"],r["n_valid_query"])!=(len(d["query"]),len(d["gallery"]),d["valid_queries"])
                or any(float(row[k])!=r[k] or not 0<=r[k]<=100 for k in ("rank1_pct","map_pct"))):
            raise ValueError("Legacy metric evidence differs")
    return dict(status="REUSED",metrics=old["metrics"],selection=old["selection"],dimensions=1536,
                regression=old["regression"],feature_artifact=digest(checks),timing=old["phase"],
                comparable_timing=False,source=str(LEGACY/"summary.json"),extraction="legacy native/full")


def get_protocol(vectors, rows, d):
    lookup={r[0]:i for i,r in enumerate(rows)}
    records=d["query"]+d["gallery"]
    nq=len(d["query"])
    f=vectors[[lookup[r[0]] for r in records]]
    ids=np.array([r[1] for r in records])
    cams=np.array([r[4] for r in records])
    result=evaluation.score(evaluation.distance(f,nq,"plain"),ids,cams,nq)
    if result["n_valid_query"]!=d["valid_queries"] or any(not 0<=result[k]<=100 for k in ("rank1_pct","map_pct")):
        raise ValueError("Evaluator disagrees with Pilot protocol")
    return dict(result,n_query=nq,n_gallery=len(d["gallery"]))


def metrics_for(out, mode, vectors, artifact, evaluator, rows, protocols):
    directory=out/"metrics"/mode
    directory.mkdir(parents=True,exist_ok=True)
    result=[]
    for name in PROTOCOLS:
        d=protocols[name]
        identity=dict(feature_artifact=artifact,evaluator=evaluator,protocol_sha=digest(d))
        path=directory/(name+".json")
        if path.exists():
            old=read(path)
            row=old.get("row",{})
            if (old.get("identity")==identity and digest(row)==old.get("row_sha") and row.get("protocol")==name
                    and (row.get("n_query"),row.get("n_gallery"),row.get("n_valid_query"))==
                        (len(d["query"]),len(d["gallery"]),d["valid_queries"])):
                result.append(row)
                continue
        start=time.monotonic()
        row=dict(protocol=name,**get_protocol(vectors,rows,d),seconds=time.monotonic()-start)
        durable_json(path,dict(identity=identity,row=row,row_sha=digest(row)))
        result.append(row)
    return result


def describe(v):
    return dict(mean=float(v.mean()),p05=float(np.percentile(v,5)),p50=float(np.median(v)),p95=float(np.percentile(v,95)))


def embedding_comparison(arrays, baseline):
    result={}
    if "global" not in arrays or "global" not in baseline:
        return result
    for k in ("full","global","local"):
        a,b=arrays[k],baseline[k]
        norms=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
        if np.any(norms<=0):
            raise ValueError("Zero feature norm")
        result[k]=dict(cosine=describe(np.clip((a*b).sum(axis=1)/norms,-1,1)),
                       l2=describe(np.linalg.norm(a-b,axis=1)),exact=bool(np.array_equal(a,b)))
    ratio=np.linalg.norm(arrays["global"],axis=1)/np.linalg.norm(arrays["local"],axis=1)
    result["global_local_norm_ratio"]=describe(ratio)
    return result



def smoke(model, batch, keys, grid, requested, raw, ids):
    original=state_sha(model)
    zero=features(model,batch,keys,grid,"A00",inspect_gather=True)
    plain=model(dict(batch,images=batch["images"].clone())).cpu().numpy()
    np.testing.assert_array_equal(plain,zero["full"])
    captured=[]
    hook=model.backbone.b1.register_forward_hook(lambda _m,_a,x: captured.append(x[:,0:1].flatten(1).cpu().numpy()))
    try:
        model(dict(batch,images=batch["images"].clone()))
    finally:
        hook.remove()
    vab=features(model,batch,keys,grid,"VAB_GLOBAL",inspect_gather=True)["vab"]
    np.testing.assert_array_equal(vab,captured[0])
    proof=dict(a00_exact=True,vab_exact=True,vab_dimension=vab.shape[1],
               vab_equals_final_global=bool(np.array_equal(vab,zero["global"])),modes={})
    for mode in dependencies(requested):
        if mode in ("A00","VAB_GLOBAL"):
            continue
        needs=mode=="A10" or (mode in SWEEP and SWEEP[mode]>0)
        actual=features(model,batch,keys,grid,mode,raw["semantic_norm"][ids] if needs else None,
                        raw["flat_semantic"][ids] if needs else None,inspect_gather=True)
        if mode=="A01":
            previous=modified_forward(model,batch,grid,.1,raw,ids,True)
            np.testing.assert_array_equal(actual["selected"],previous["selected"])
            np.testing.assert_array_equal(actual["full"],previous["embedding"])
        changed=not np.array_equal(actual["selected"],zero["selected"])
        if mode in (*RANDOM,"BOTTOM","A10") and not changed:
            raise ValueError(f"{mode} smoke did not alter selection")
        proof["modes"][mode]=dict(changed_indices=changed,
            changed_local=not np.array_equal(actual["local"],zero["local"]),
            changed_full=not np.array_equal(actual["full"],zero["full"]))
    if state_sha(model)!=original:
        raise ValueError("Frozen model state changed")
    return proof


def render(out, state):
    modes=state["modes"]
    groups=(FULL,("GLOBAL","VAB_GLOBAL",*(f"LOCAL_{x}" for x in LOCAL)))
    cells={m:{r["protocol"]:r for r in d.get("metrics",[])} for m,d in modes.items()}
    text=["# PV4 E120 選取消融","",
          "CARGO Pilot 5,084 張／250 PID，TRAIN_SEEN_IN_SAMPLE。固定權重、Plain cosine、64/64。"
          "時間排除既有語意模型推論。VAB_GLOBAL 擷取 b1 的原生 global token 並提前離開。",
          "",f"Run ID {state['run_id']}。語意快取查核 {state.get('cache_read_seconds','N/A')} 秒。",""]
    metrics=[]
    for title,group in zip(("完整 embedding","全域／局部 embedding"),groups,strict=True):
        text.extend([f"## {title}","","| 模式 | 狀態 | 維度 | ALL R1/mAP | AG | GG | AA |",
                     "|---|---|---:|---:|---:|---:|---:|"])
        for m in group:
            d=modes.get(m,{})
            values=[f"{cells[m][p]['rank1_pct']:.6f} / {cells[m][p]['map_pct']:.6f}" if p in cells.get(m,{}) else "—"
                    for p in PROTOCOLS]
            text.append(f"| {m} | {d.get('status','PENDING')} | {d.get('dimensions','—')} | "+" | ".join(values)+" |")
            for p,row in cells.get(m,{}).items():
                refs=("A00","GLOBAL") if m=="VAB_GLOBAL" else (("LOCAL_A00",) if m.startswith("LOCAL_") else ("A00",))
                entry=dict(mode=m,status=d["status"],**row)
                for ref in refs:
                    r=cells.get(ref,{}).get(p)
                    for k in ("rank1_pct","map_pct"):
                        entry[f"delta_{k}_vs_{ref}_pp"]=row[k]-r[k] if r else None
                metrics.append(entry)
        text.append("")
    text.extend(["## 差值（Rank-1 / mAP 百分點）","","| 模式 − 參照 | ALL | AG | GG | AA |","|---|---:|---:|---:|---:|"])
    for group in groups:
        for m in group:
            if m not in cells or not cells[m]:
                continue
            refs=("A00","GLOBAL") if m=="VAB_GLOBAL" else (("LOCAL_A00",) if m.startswith("LOCAL_") else ("A00",))
            for ref in refs:
                if m==ref:
                    continue
                vals=[]
                for p in PROTOCOLS:
                    a,b=cells.get(m,{}).get(p),cells.get(ref,{}).get(p)
                    vals.append(f"{a['rank1_pct']-b['rank1_pct']:+.6f} / {a['map_pct']-b['map_pct']:+.6f}" if a and b else "—")
                text.append(f"| {m} − {ref} | "+" | ".join(vals)+" |")
    text.extend(["","## 選取與耗時","","| 模式 | INV 變更 | SPE 變更 | 重疊率 | 前向秒數 | 檢索秒數 |",
                 "|---|---:|---:|---:|---:|---:|"])
    for m,d in modes.items():
        if not d.get("metrics"):
            continue
        sel=[x for x in d.get("selection",[]) if x["view"]=="ALL"]
        sel_vals=([f"{x['replaced_mean']:.4f}" for x in sel]+[f"{sel[0]['overlap_rate']:.2%}"]) if sel else ["N/A"]*3
        seconds=d.get("timing",{}).get("model_seconds")
        comparable=f"{seconds:.2f}" if seconds is not None and d.get("comparable_timing") else "N/A"
        retrieval=sum(r["seconds"] for r in d["metrics"]) if all("seconds" in r for r in d["metrics"]) else None
        text.append(f"| {m} | "+" | ".join(sel_vals)+f" | {comparable} | {retrieval if retrieval is not None else 'N/A'} |")
    text.extend(["", "前向以相同硬體、batch、精度和同步記錄，首批當作 warm-up 並排除於前向秒數。"
                 "原先 sweep 的時間口徑不同，表中列 N/A。VAB_GLOBAL 的吞吐、VRAM 峰值與路徑證據見 summary.json。"
                 "E120 指標只描述 train-seen 固定權重的反應。", ""])
    random_stats={}
    for label,names in (("full",RANDOM),("local",tuple(f"LOCAL_{m}" for m in RANDOM))):
        if all(cells.get(m) for m in names):
            random_stats[label]={p:{k:dict(mean=float(np.mean(vals)),std=float(np.std(vals))) for k,vals in
                    ((key,[cells[m][p][key] for m in names]) for key in ("rank1_pct","map_pct"))} for p in PROTOCOLS}
    if random_stats:
        text.extend(["## 隨機三個 seed 平均 ± 標準差","","| 組 | 協議 | Rank-1 | mAP |","|---|---|---:|---:|"])
        for lab, protocols in random_stats.items():
            for p,stats in protocols.items():
                text.append(f"| {lab} | {p} | "+" | ".join(f"{stats[k]['mean']:.6f} ± {stats[k]['std']:.6f}" for k in ("rank1_pct","map_pct"))+" |")
    state["random_summary"]=random_stats
    if metrics:
        fields=list(dict.fromkeys(k for r in metrics for k in r))
        csv_write(out/"metrics.csv",fields,metrics)
    durable_json(out/"summary.json",state)
    from report import atomic_text
    with atomic_text(out/"REPORT.md",encoding="utf-8") as stream:
        stream.write("\n".join(text)+"\n")


def paths(modes, legacy, component=True):
    requested=list(modes)
    # Native component comparisons need A00; legacy full rows can be reused independently.
    runtime=[m for m in dependencies(requested) if m not in legacy
             or (component and ((m=="A00" and "GLOBAL" in requested) or f"LOCAL_{m}" in requested))]
    if "A00" in runtime:
        runtime.remove("A00")
        runtime.insert(0,"A00")
    return runtime


def runner(args, log, state):
    if args.epoch==20:
        log("E020 UNVERIFIED: original exact train image/PID manifest is missing.")
        for m in args.modes:
            state["modes"][m]=dict(status="BLOCKED",reason="UNVERIFIED E020 split")
        return 2
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.dataset_root is None:
        local=yaml.safe_load((WORKSPACE/"local.yaml").read_text(encoding="utf-8"))
        args.dataset_root=Path(local["datasets"]["CARGO"]["root"])
    root=args.dataset_root.resolve(strict=True)
    held,keys,pids=locked_rows(args.manifest,root)
    protocols=protocol_rows(read(args.manifest),held)
    device=str(torch.device(args.device))
    log("Verifying native PV4 checkpoint, Pilot split and evaluator")
    model,tf,grid,meta=pv4(WORKSPACE,args.checkpoint,WEIGHTS/"resolved.yaml",device)
    evidence=prove_training_overlap(root,meta,keys,pids)
    if evidence["status"]!="TRAIN_SEEN_IN_SAMPLE" or grid["patches"]!=210 or getattr(model.backbone.base,"sie_embed",None) is not None:
        raise ValueError("PV4 data, grid or shared protocol embedding evidence differs")
    weight=sha(args.checkpoint)
    evaluator=evaluation.evaluator_sha()
    binding=dict(schema=SCHEMA,run_id=state["run_id"],epoch=120,checkpoint=weight,config=meta["config_sha"],
        split_sha=SPLIT_SHA,split_file_sha=sha(args.manifest),rows=held,grid=grid,preprocessing=str(tf),
        evaluator=evaluator,model_sources={p.name:sha(p) for p in (Path(__file__),HERE/"sgps_ablation_storage.py",
            HERE/"evaluate_sgps_training_free.py",HERE/"models.py",HERE/"numerics.py",HERE/"report.py")},
        batch_size=args.batch_size,device=device,dtype="float32",torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
        revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=WORKSPACE,text=True).strip(),
        dataset=str(root),evidence=evidence)
    out=args.output
    folder_lock=out/"provenance.json"
    if folder_lock.exists():
        prior=read(folder_lock)
        if not args.resume or digest(prior)!=digest(binding):
            raise ValueError("Run identity mismatch; use --resume with identical settings or a new --output.")
    else:
        durable_json(folder_lock,binding)
    state["fingerprint"]=digest(binding)
    state["evidence"]=evidence
    requested=args.modes
    raw=lookup=None
    cache_sha=None
    blocked=set()
    semantic=lambda m: m=="A10" or (m in SWEEP and SWEEP[m]>0)
    if any(semantic(m) for m in dependencies(requested)):
        if args.semantic_cache.name!="raw_scores.npz":
            raise ValueError("--semantic-cache must point to the verified raw_scores.npz")
        start=time.monotonic()
        try:
            raw,lookup,cache_sha,_=cache_for(args.semantic_cache.parent,held,grid,tf,root,"E120",meta)
        except (OSError,ValueError,KeyError) as exc:
            if args.smoke:
                raise
            for m in requested:
                if any(semantic(dep) for dep in dependencies([m])):
                    state["modes"][m]=dict(status="BLOCKED",reason=str(exc))
                    blocked.add(m)
            log(f"Semantic cache unavailable; blocked dependent modes: {exc}")
        state["cache_read_seconds"]=time.monotonic()-start
    active=[m for m in requested if m not in blocked]
    if args.smoke:
        probe=[next(r for r in held if r[3]==v) for v in ("Aerial","Ground")]
        batch=sample_batch(root,probe,tf,device)
        ids=[lookup[r[0]] for r in probe] if lookup is not None else None
        proof=smoke(model,batch,[r[0] for r in probe],grid,requested,raw,ids)
        durable_json(out/"smoke.json",proof)
        log(f"PASS: 2-image native parity, VAB early exit, concat, selector/gather and frozen model state | {out}")
        return 0

    legacy={}
    want=[m for m in SWEEP if m in active or m=="A00" and active]
    if want:
        try:
            proof=legacy_lock(weight,held,evaluator,cache_sha)
            if proof[0]["provenance"]["model"]["config_sha"]!=meta["config_sha"]:
                raise ValueError("Legacy model configuration differs")
            for m in want:
                try:
                    legacy[m]=legacy_mode(m,proof,held,protocols)
                    state["modes"][m]=legacy[m]
                    log(f"{m} | REUSED verified prior E120 sweep")
                except (OSError,ValueError,KeyError,StopIteration) as exc:
                    log(f"{m} | prior artifacts unavailable for reuse: {exc}")
        except (OSError,ValueError,KeyError) as exc:
            log(f"Legacy sweep unavailable for reuse: {exc}")
    runtime=paths(active,legacy)
    projected=sum((3000 if mode=="VAB_GLOBAL" else 19000) * min(args.batch_size,len(held)-start)
                  for mode in runtime for start in range(0,len(held),args.batch_size)
                  if not (out/"features"/mode/f"{start:05d}.npz").is_file())
    if shutil.disk_usage(out).free<projected+64*2**20:
        raise ValueError(f"Insufficient disk space; budget {projected/2**20:.1f} MiB plus 64 MiB headroom")
    log(f"Plan | modes {', '.join(active)} | extraction {', '.join(runtime) or 'none'} "
        f"| disk budget {projected/2**20:.1f} MiB")
    if not active:
        return 2
    width=int(model.backbone.in_planes)
    widths={"full":2*width,"global":width,"local":width,"vab":width}
    baseline=None
    view_sem=raw["semantic_norm"][[lookup[r[0]] for r in held]] if raw is not None else None
    for task in runtime:
        consumers=[m for m in active if task in dependencies([m])]
        if task in legacy:
            consumers=[m for m in consumers if m!=task]
        use_sem=semantic(task)
        mode_path=out/"features"/task
        mode_path.mkdir(parents=True,exist_ok=True)
        description=dict(mode=task,seed=int(task[-1]) if task in RANDOM else None,
                         embedding="vab" if task=="VAB_GLOBAL" else "native full/global/local",
                         dimensions={"vab":width} if task=="VAB_GLOBAL" else {k:widths[k] for k in ("full","global","local")},
                         path=VAB_PATH if task=="VAB_GLOBAL" else "native selector/gather; heads(global-view), local_heads(local), concat",
                         order="native score descending; original ties" if task in SWEEP or task=="A10" else
                               ("cosine ascending stable by patch index" if task=="BOTTOM" else "PCG64 draw order"),
                         cache_sha=cache_sha if use_sem else None,inputs="native RGB, physical camera, view",
                         alpha=SWEEP.get(task,1. if task=="A10" else None))
        fingerprint=digest([state["fingerprint"],description])
        manifest=mode_path/"manifest.json"
        if manifest.exists() and read(manifest).get("fingerprint")!=fingerprint:
            raise ValueError(f"{task} immutable mode fingerprint mismatch")
        if not manifest.exists():
            durable_json(manifest,dict(description=description,fingerprint=fingerprint))
        state["running"]=consumers
        for m in consumers:
            state["modes"][m]=dict(status="RUNNING",fingerprint=fingerprint)
        durable_json(out/"progress.json",state)
        warmed=False

        def execute(subset):
            nonlocal warmed
            batch=sample_batch(root,subset,tf,device)
            keys_here=[r[0] for r in subset]
            ids=[lookup[k] for k in keys_here] if use_sem else None
            def feature_call(debug=False):
                return features(model,batch,keys_here,grid,task,
                    raw["semantic_norm"][ids] if use_sem else None,
                    raw["flat_semantic"][ids] if use_sem else None,inspect_gather=debug)
            if not warmed:
                feature_call(debug=True)
                warmed=True
            cuda=device.startswith("cuda")
            if cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start=time.perf_counter()
            result=feature_call()
            if cuda:
                torch.cuda.synchronize(device)
            result["model_seconds"]=np.asarray(time.perf_counter()-start)
            result["peak"]=np.asarray([torch.cuda.max_memory_allocated(device),torch.cuda.max_memory_reserved(device)]
                                      if cuda else [0,0],dtype=np.int64)
            return result

        arrays,artifact,timing=units(mode_path,fingerprint,held,args.batch_size,execute,
            lambda a,k:validate_batch(a,k,task,grid,widths),log)
        if task=="A00":
            baseline=arrays
        comparison=embedding_comparison(arrays,baseline) if baseline is not None else {}
        timing["images_per_second"]=len(held)/timing["model_seconds"] if timing["model_seconds"] else None
        select_stats=selection_summary(arrays,held,view_sem if use_sem else None) if task!="VAB_GLOBAL" else []
        for m in consumers:
            part="vab" if m=="VAB_GLOBAL" else "global" if m=="GLOBAL" else "local" if m.startswith("LOCAL_") else "full"
            data=arrays[part]
            values=metrics_for(out,m,data,digest([artifact,part]),evaluator,held,protocols)
            state["modes"][m]=dict(status="COMPLETE",dimensions=data.shape[1],metrics=values,timing=timing,
                comparable_timing=True,feature_artifact=artifact,fingerprint=fingerprint,selection=select_stats,
                fallback=int(arrays["flat_semantic"].sum()) if use_sem else None,comparison=comparison,
                extraction="early-exit" if task=="VAB_GLOBAL" else description["embedding"],path=description["path"],
                alpha=description["alpha"],seed=description["seed"])
            durable_json(out/"progress.json",state)
        state["running"]=[]
    render(out,state)
    log(f"Report | {out/'REPORT.md'}")
    return 2 if blocked else 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epoch",type=int,choices=(120,20),default=120)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--manifest",type=Path,default=WORKSPACE/"history/local/C-P-E7/shared/split_manifest.json")
    p.add_argument("--semantic-cache",type=Path,default=CACHE/"raw_scores.npz")
    p.add_argument("--dataset-root",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--device",default="cuda")
    p.add_argument("--resume",action="store_true")
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--status",action="store_true")
    modes.add_argument("--smoke",action="store_true")
    modes.add_argument("--report-only",action="store_true")
    args=p.parse_args()
    args.modes=list(dict.fromkeys(args.modes))
    if not 1<=args.batch_size<=64:
        p.error("batch-size must be in 1..64")
    name=f"E{args.epoch:03d}"+("-smoke" if args.smoke else "")
    args.output=(args.output or DEFAULT/name).resolve()
    args.checkpoint=args.checkpoint or (WEIGHTS if args.epoch==120 else PILOT)/"model.safetensors"
    progress=args.output/"progress.json"
    if args.status:
        if not progress.exists():
            print("PENDING | no run at",args.output)
        else:
            state=read(progress)
            owner=args.output/"writer.json"
            print("Run:",state["run_id"],"| last writer:",read(owner) if owner.exists() else "N/A")
            for m,d in state["modes"].items():
                print(m,d["status"],d.get("reason",""))
            for folder in sorted((args.output/"features").glob("*")):
                if folder.is_dir():
                    print(folder.name, "shards on disk:", len(list(folder.glob("*.npz"))),
                          "| completion marker:", (folder/"complete.json").is_file())
        return 0
    args.output.mkdir(parents=True,exist_ok=True)
    from visa_workspace.console import timestamp
    def log(message):
        line=f"[{timestamp()}] {message}"
        print(line,flush=True)
        with (args.output/"run.log").open("a",encoding="utf-8") as f:
            f.write(line+"\n")
    try:
        with writer(args.output,log):
            state=read(progress) if progress.exists() else dict(run_id=args.output.name,modes={},running=[])
            if args.report_only:
                render(args.output,state)
                return 0
            if progress.exists() and not args.resume:
                raise ValueError("Existing run requires --resume")
            for m in state["running"]:
                if state["modes"][m]["status"]=="RUNNING":
                    state["modes"][m]["status"]="INTERRUPTED"
            state["running"]=[]
            for m in args.modes:
                state["modes"].setdefault(m,dict(status="PENDING"))
            durable_json(progress,state)
            try:
                warnings.filterwarnings("ignore",message=r"Cython rank evaluation .* is unavailable.*",category=UserWarning)
                warnings.filterwarnings("ignore",message=r"TypedStorage is deprecated.*",category=UserWarning)
                with torch.inference_mode():
                    code=runner(args,log,state)
            except KeyboardInterrupt:
                for m in state["running"]:
                    if state["modes"][m]["status"]=="RUNNING":
                        state["modes"][m]["status"]="INTERRUPTED"
                durable_json(progress,state)
                log("Interrupted; rerun the same command with --resume.")
                return 130
            except (ValueError,OSError,KeyError,RuntimeError) as exc:
                for m in state["running"]:
                    if state["modes"][m]["status"]=="RUNNING":
                        state["modes"][m]=dict(status="FAILED",reason=str(exc))
                durable_json(progress,state)
                log(f"BLOCKED | {exc}")
                if isinstance(exc,torch.cuda.OutOfMemoryError):
                    log("OOM: keep this output and use a new --output for a smaller --batch-size.")
                return 2
            durable_json(progress,state)
            return code
    except (ValueError,OSError) as exc:
        print(f"BLOCKED | {exc}",file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
