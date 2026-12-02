"""PV4 E120 G02/G03 at the native VAB boundary, with durable resume."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
import time
import warnings
from unittest.mock import patch
from zipfile import BadZipFile

import numpy as np
import torch
import yaml

from sgps_selection_ablation import (WORKSPACE, WEIGHTS, HERE, VAB_PATH, SPLIT_SHA, PROTOCOLS,
    locked_rows, protocol_rows, sample_batch, prove_training_overlap, pv4, evaluation, state_sha,
    digest, sha, read, describe, metrics_for, legacy_lock, legacy_mode)
from sgps_ablation_storage import writer, durable_json, checksum, load_shard, save_shard
from report import atomic_text, csv_write
from visa_workspace.console import timestamp

MODES=("G02","G03")
LABELS={"G01":"VAB_GLOBAL","G02":"g - v","G03":"BN_global(g)","G04":"GLOBAL","G05":"A00"}
DEFAULT=WORKSPACE/".local/sgps-global-token-ablation/E120"
REFERENCE=WORKSPACE/".local/sgps-selection-ablation/E120"
SCHEMA=1
PAIR_NAMES=("shared_vab","G02_subtract","G03_head")


class EarlyExit(Exception):
    pass


def get_neck(model, meta):
    head=model.heads
    cfg=meta["native_config"]["MODEL"]["HEADS"]
    # In evaluation the native head performs Identity pooling, then this one BN and flatten.
    if (cfg["POOL_LAYER"],cfg["WITH_BNNECK"],cfg["EMBEDDING_DIM"])!=("Identity",True,0):
        raise ValueError("Native global head has additional processing")
    if (head.pool_layer.__class__.__name__!="Identity" or len(head.bottleneck)!=1
            or not isinstance(head.bottleneck[0],torch.nn.BatchNorm2d)):
        raise ValueError("Native global head is not Identity + one BatchNorm2d")
    bn=head.bottleneck[0]
    if bn.training or model.training or bn.running_mean is None or bn.running_var is None or not bn.affine:
        raise ValueError("Native global BNNeck lacks frozen affine/running state")
    return bn


def extract_tokens(model,batch):
    b=model.backbone
    captured=[]
    def boundary(_m,_a,x):
        if x.ndim!=3 or x.shape[1]<2:
            raise ValueError("Unexpected native b1 shape")
        width=x.shape[-1]
        captured.extend(x[:,i:i+1].reshape(x.shape[0],width,1,1) for i in (0,1))
        raise EarlyExit
    def forbidden(*_a):
        raise ValueError("Early exit entered a downstream module")
    with ExitStack() as stack:
        stack.callback(b.b1.register_forward_hook(boundary).remove)
        for m in (b.share_router,b.sky_router,b.ground_router,model.heads,model.local_heads):
            stack.callback(m.register_forward_pre_hook(forbidden).remove)
        def invalid_site(original):
            def check(*a,**kw):
                if sys._getframe(1).f_code is type(b).forward.__code__:
                    raise ValueError("Early exit entered native backbone selection or gather")
                return original(*a,**kw)
            return check
        stack.enter_context(patch.object(torch.Tensor,"topk",invalid_site(torch.Tensor.topk)))
        stack.enter_context(patch.object(torch,"gather",invalid_site(torch.gather)))
        try:
            model(dict(batch,images=batch["images"].clone()))
        except EarlyExit:
            if len(captured)==2:
                return tuple(captured)
            raise ValueError("Early exit did not produce both native VAB tokens")
    raise ValueError("Native b1 boundary not reached")


def tensor_proof(a,b,exact=True):
    if a.dtype!=torch.float32 or a.shape!=b.shape or a.dtype!=b.dtype:
        raise ValueError("Unexpected vector shapes or precision")
    a,b=a.flatten(1),b.flatten(1)
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()) or min(a.norm(dim=1).min(),b.norm(dim=1).min())<=0:
        raise ValueError("Native token check has nonfinite or zero vectors")
    error=(a-b).abs()
    if exact and torch.count_nonzero(error):
        raise ValueError(f"Native parity mismatch: max abs={error.max().item()}")
    return dict(shape=list(a.shape),dtype=str(a.dtype),max_abs=float(error.max()),mean_abs=float(error.mean()),
                cosine=torch.nn.functional.cosine_similarity(a.double(),b.double()).tolist(),
                atol=0.,rtol=0.,finite=True,nonzero=True)


def parity(model,bn,batch):
    before=state_sha(model)
    full={}
    def remember(name):
        return lambda _m,_a,result: full.update({name:result})
    with ExitStack() as stack:
        stack.callback(model.backbone.register_forward_hook(remember("backbone")).remove)
        stack.callback(model.heads.register_forward_hook(remember("global")).remove)
        stack.callback(model.local_heads.register_forward_hook(remember("local")).remove)
        stack.callback(bn.register_forward_pre_hook(lambda _m,a:full.update(bn_input=a[0])).remove)
        result=model(dict(batch,images=batch["images"].clone()))
    g,v=extract_tokens(model,batch)
    g02=g-v
    g03=bn(g)
    g04=bn(g02).flatten(1)
    if not torch.equal(result,torch.cat((full["global"],full["local"]),dim=1)):
        raise ValueError("Native global is not the first concat component")
    proof=dict(g=tensor_proof(g,full["backbone"][0]),v=tensor_proof(v,full["backbone"][2]),
        G02=tensor_proof(g02,full["bn_input"]),G04=tensor_proof(g04,full["global"]),
        G03=tensor_proof(g03.flatten(1),model.heads(g)),g01_boundary=VAB_PATH)
    if state_sha(model)!=before:
        raise ValueError("Model weights or buffers changed during eval")
    proof.update(state_unchanged=True,downstream_guard_pass=True,bn_state_sha=state_sha(bn))
    return proof


def vectors_for(model,bn,batch,modes,device):
    cuda=device.startswith("cuda")
    def sync():
        if cuda:
            torch.cuda.synchronize(device)
    sync()
    now=time.perf_counter()
    g,v=extract_tokens(model,batch)
    sync()
    timing=[time.perf_counter()-now,0.,0.]
    out={}
    for index,(name,operation) in enumerate((("G02",lambda:g-v),("G03",lambda:bn(g))),1):
        if name in modes:
            start=time.perf_counter()
            out[name]=operation().flatten(1)
            sync()
            timing[index]=time.perf_counter()-start
    arrays={k:x.cpu().numpy() for k,x in out.items()}
    arrays["seconds"]=np.asarray(timing,dtype=np.float64)
    arrays["peak"]=np.asarray([torch.cuda.max_memory_allocated(device),torch.cuda.max_memory_reserved(device)]
                              if cuda else [0,0],dtype=np.int64)
    return arrays


def validate(data,keys,modes,width):
    if (set(data)!={*modes,"image_key","seconds","peak"} or data["image_key"].tolist()!=keys
            or data["seconds"].shape!=(3,) or not np.isfinite(data["seconds"]).all()
            or np.any(data["seconds"]<0) or data["peak"].shape!=(2,) or data["peak"].dtype!=np.int64):
        raise ValueError("Shard structure or row identity differs")
    for m in modes:
        a=data[m]
        if (a.shape!=(len(keys),width) or a.dtype!=np.float32 or not np.isfinite(a).all()
                or np.any(np.linalg.norm(a,axis=1)<=0)):
            raise ValueError(f"Invalid {m} vectors")


def extract_batches(out,rows,batch_size,modes,width,fingerprint,execute,log,progress):
    path=out/"features"
    path.mkdir(exist_ok=True)
    vectors={m:[] for m in modes}
    proofs={m:[] for m in modes}
    times=np.zeros(3)
    peak=np.zeros(2,np.int64)
    skipped=0
    writes=dict(progress.get("commit_seconds",{}))
    started=last=time.monotonic()
    n=(len(rows)+batch_size-1)//batch_size
    for start in range(0,len(rows),batch_size):
        sub=rows[start:start+batch_size]
        keys=[r[0] for r in sub]
        metadata=dict(fingerprint=fingerprint,start=start,stop=start+len(keys))
        shard=path/f"{start:05d}.npz"
        data=None
        if shard.exists():
            try:
                candidate,_=load_shard(shard,metadata)
                validate(candidate,keys,modes,width)
                data=candidate
                skipped+=1
            except (OSError,ValueError,EOFError,KeyError,BadZipFile) as exc:
                log(f"Repairing {shard.name}: {exc}")
        if data is None:
            data=execute(sub)
            data["image_key"]=np.asarray(keys)
            validate(data,keys,modes,width)
            tick=time.perf_counter()
            save_shard(shard,data,metadata)
            writes[shard.name]=time.perf_counter()-tick
            progress["commit_seconds"]=writes
            progress["last_committed"]=metadata
            durable_json(out/"progress.json",progress)
        times+=data["seconds"]
        peak=np.maximum(peak,data["peak"])
        for m in modes:
            vectors[m].append(data[m])
            proofs[m].append(checksum({m:data[m],"image_key":data["image_key"]}))
        now=time.monotonic()
        done=metadata["stop"]
        elapsed=now-started
        if start==0 or done==len(rows) or now-last>=15:
            eta=elapsed*(len(rows)-done)/done
            log(f"E120 {'/'.join(modes)} | batch {start//batch_size+1}/{n} | {done:,}/{len(rows):,} "
                f"({done/len(rows):.1%}) | resumed {skipped} | {elapsed:.0f}s | ETA {eta:.0f}s"
                f" | peak reserved {peak[1]/2**30:.2f} GiB")
            last=now
    timing=dict(zip(PAIR_NAMES,times.tolist(),strict=True),disk_commit_seconds=sum(writes.values()),
                timed_writes=len(writes),expected_shards=n,peak_allocated=int(peak[0]),peak_reserved=int(peak[1]),
                resumed_shards=skipped)
    hashes={k:digest(v) for k,v in proofs.items()}
    durable_json(path/"complete.json",dict(fingerprint=fingerprint,artifacts=hashes,timing=timing))
    return {k:np.concatenate(v) for k,v in vectors.items()},hashes,timing


def referenced_mode(directory,state,binding,modespec,rows,protocols):
    old_mode,extraction,field=modespec
    mode=state["modes"][old_mode]
    root=directory/"features"/extraction
    manifest,marker=read(root/"manifest.json"),read(root/"complete.json")
    old=read(directory/"provenance.json")
    fingerprint=digest([digest(old),manifest["description"]])
    if (mode["status"]!="COMPLETE" or mode["fingerprint"]!=fingerprint or manifest["fingerprint"]!=fingerprint
            or marker["fingerprint"]!=fingerprint or manifest["description"]["mode"]!=extraction
            or manifest["description"]["cache_sha"] is not None):
        raise ValueError("Reference mode or feature provenance differs")
    proofs,checks=[],[]
    step=old["batch_size"]
    for start in range(0,len(rows),step):
        sub=rows[start:start+step]
        a,proof=load_shard(root/f"{start:05d}.npz",dict(fingerprint=fingerprint,start=start,stop=start+len(sub)))
        if (a["image_key"].tolist()!=[r[0] for r in sub] or a[field].shape!=(len(sub),mode["dimensions"])
                or a[field].dtype!=np.float32 or not np.isfinite(a[field]).all()):
            raise ValueError("Reference shape/image keys differ")
        checks.append(proof)
        proofs.append(checksum({k:v for k,v in a.items() if k not in ("model_seconds","peak")}))
    artifact=digest(proofs)
    if artifact!=marker["feature_artifact"] or artifact!=mode["feature_artifact"] or checks!=marker["shard_checksums"]:
        raise ValueError("Reference shard ledger differs")
    scores=[]
    for name in PROTOCOLS:
        d=protocols[name]
        record=read(directory/"metrics"/old_mode/f"{name}.json")
        row=record["row"]
        identity=dict(feature_artifact=digest([artifact,field]),evaluator=binding["evaluator"],protocol_sha=digest(d))
        if (record["identity"]!=identity or digest(row)!=record["row_sha"] or row["protocol"]!=name
                or (row["n_query"],row["n_gallery"],row["n_valid_query"])!=(len(d["query"]),len(d["gallery"]),d["valid_queries"])
                or any(not 0<=row[k]<=100 for k in ("rank1_pct","map_pct"))):
            raise ValueError("Reference metric identity differs")
        scores.append(row)
    if scores!=mode["metrics"]:
        raise ValueError("Reference metrics differ from original summary")
    return dict(status="REUSED",metrics=scores,dimension=mode["dimensions"],source=str(directory),feature_artifact=artifact)


def get_references(directory,binding,rows,protocols,log):
    modes={}
    try:
        old=read(directory/"provenance.json")
        state=read(directory/"summary.json")
        mapping=dict(epoch="epoch",checkpoint="checkpoint",config="config",split_sha="split_sha",
                     split_file_sha="split_file_sha",evaluator="evaluator",grid="grid",dtype="dtype",
                     preprocessing="preprocessing",rows="rows",batch_size="batch_size")
        if any(old[k]!=binding[v] for k,v in mapping.items()) or state["fingerprint"]!=digest(old):
            raise ValueError("Reference bundle input provenance differs")
        for name,h in old["model_sources"].items():
            if sha(HERE/name)!=h:
                raise ValueError(f"Reference source hash differs: {name}")
    except (OSError,KeyError,ValueError) as exc:
        return {m:dict(status="UNVERIFIED_REFERENCE",reason=str(exc)) for m in ("G01","G04","G05")}
    for mode,spec in (("G01",("VAB_GLOBAL","VAB_GLOBAL","vab")),("G04",("GLOBAL","A00","global"))):
        try:
            modes[mode]=referenced_mode(directory,state,binding,spec,rows,protocols)
        except (OSError,KeyError,ValueError,EOFError,BadZipFile) as exc:
            modes[mode]=dict(status="UNVERIFIED_REFERENCE",reason=str(exc))
    try:
        ref=legacy_mode("A00",legacy_lock(binding["checkpoint"],rows,binding["evaluator"]),rows,protocols)
        stated=state["modes"]["A00"]
        if stated["status"]!="REUSED" or any(stated[k]!=ref[k] for k in ("metrics","feature_artifact")):
            raise ValueError("A00 reference disagrees with verified legacy sweep")
        modes["G05"]=dict(status="REUSED",metrics=ref["metrics"],dimension=ref["dimensions"],
                          source=ref["source"],feature_artifact=ref["feature_artifact"])
    except (OSError,KeyError,ValueError,StopIteration,BadZipFile) as exc:
        modes["G05"]=dict(status="UNVERIFIED_REFERENCE",reason=str(exc))
    for name,result in modes.items():
        log(f"{name} | {result['status']}")
    return modes



DELTAS={
    "G02-G01":{"G02":1,"G01":-1}, "G03-G01":{"G03":1,"G01":-1},
    "G04-G02":{"G04":1,"G02":-1}, "G04-G03":{"G04":1,"G03":-1},
    "(G04-G02)-(G03-G01)":{"G04":1,"G02":-1,"G03":-1,"G01":1},
    "G02-G05":{"G02":1,"G05":-1}, "G03-G05":{"G03":1,"G05":-1}, "G04-G05":{"G04":1,"G05":-1},
}


def render(out,state):
    modes=state["modes"]
    scores={m:{r["protocol"]:r for r in x.get("metrics",[])} for m,x in modes.items()}
    report=["# PV4 E120 全域 Token 2×2 消融","",
            "固定 CARGO Pilot 5,084 張／250 PID。TRAIN_SEEN_IN_SAMPLE。",
            "G03 沿用原先為 g-v 訓練的 BNNeck，直接套用到 g。所有差值皆基於固定權重推論。",
            "","| 模式 | 向量 | 狀態 | 維度 | ALL R1/mAP | AG | GG | AA |",
            "|---|---|---|---:|---:|---:|---:|---:|"]
    def fmt(r):
        return f"{r['rank1_pct']:.6f} / {r['map_pct']:.6f}" if r is not None else "N/A"
    records=[]
    for m,name in LABELS.items():
        entry=modes.get(m,{})
        rowset=scores.get(m,{})
        vals=[fmt(rowset.get(p)) for p in PROTOCOLS]
        report.append(f"| {m} | {name} | {entry.get('status','PENDING')} | {entry.get('dimension','N/A')} | "+" | ".join(vals)+" |")
        records.extend(dict(mode=m,status=entry["status"],**r) for r in rowset.values())
    report.extend(["","## 差值（Rank-1 / mAP 百分點）","",
                   "| 比較 | ALL | AG | GG | AA |","|---|---:|---:|---:|---:|"])
    deltas={}
    for name,weights in DELTAS.items():
        deltas[name]={p:({k:sum(scores[m][p][k]*v for m,v in weights.items())
                           for k in ("rank1_pct","map_pct")} if all(p in scores.get(m,{}) for m in weights) else None)
                       for p in PROTOCOLS}
        report.append(f"| {name} | "+" | ".join(fmt(deltas[name][p]) for p in PROTOCOLS)+" |")
    state["deltas_pp"]=deltas
    report.extend(["","## 檢索樣本數","","| 協議 | Query | Gallery | 有效 Query |","|---|---:|---:|---:|"])
    example=next((value for key,value in scores.items() if key in MODES and value),{})
    for p,r in example.items():
        report.append(f"| {p} | {r['n_query']} | {r['n_gallery']} | {r['n_valid_query']} |")
    report.extend(["","## 路徑及計時",""])
    t=state.get("timing",{})
    if t:
        report.append(f"- 共用 VAB 前向 {t['shared_vab']:.6f} s；G02 減法 {t['G02_subtract']:.6f} s；"
                      f"G03 BNNeck {t['G03_head']:.6f} s；已記錄寫盤 {t['disk_commit_seconds']:.6f} s"
                      f"（{t['timed_writes']}/{t['expected_shards']} shards）。")
        for m in MODES:
            if m in scores and scores[m]:
                elapsed=sum(r["seconds"] for r in scores[m].values())
                report.append(f"- {m} 檢索 {elapsed:.6f} s。")
    report.append("- 等價測試、各模式原始及正規化 norm 摘要見 summary.json。")
    for m,entry in modes.items():
        if entry.get("reason"):
            report.append(f"- {m} {entry['status']}。{entry['reason']}")
    if records:
        csv_write(out/"metrics.csv",list(dict.fromkeys(k for r in records for k in r)),records)
    durable_json(out/"summary.json",state)
    with atomic_text(out/"REPORT.md",encoding="utf-8") as f:
        f.write("\n".join(report)+"\n")


def run(args,out,state,log):
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    dataset=args.dataset_root
    if dataset is None:
        dataset=Path(yaml.safe_load((WORKSPACE/"local.yaml").read_text(encoding="utf-8"))["datasets"]["CARGO"]["root"])
    root=dataset.resolve(strict=True)
    log("Verifying E120 checkpoint, native VAB/BNNeck and the locked Pilot split")
    rows,keys,pids=locked_rows(args.manifest,root)
    protocols=protocol_rows(read(args.manifest),rows)
    device=str(torch.device(args.device))
    model,tf,grid,meta=pv4(WORKSPACE,args.checkpoint,WEIGHTS/"resolved.yaml",device)
    bn=get_neck(model,meta)
    width=bn.num_features
    evidence=prove_training_overlap(root,meta,keys,pids)
    if evidence["status"]!="TRAIN_SEEN_IN_SAMPLE" or getattr(model.backbone.base,"sie_embed",None) is not None:
        raise ValueError("E120 split or physical-camera embedding evidence differs")
    sources=(Path(__file__),HERE/"sgps_ablation_storage.py",HERE/"sgps_selection_ablation.py",HERE/"report.py",
             HERE/"models.py",HERE/"analyze_sgps_e120.py",
             WORKSPACE/"fastreid/modeling/heads/embedding_head.py")
    binding=dict(schema=SCHEMA,epoch=120,run_id=out.name,modes=args.modes,checkpoint=sha(args.checkpoint),
        config=meta["config_sha"],split_sha=SPLIT_SHA,split_file_sha=sha(args.manifest),rows=rows,grid=grid,
        evaluator=evaluation.evaluator_sha(),preprocessing=str(tf),dtype="float32",batch_size=args.batch_size,
        model_sources={p.name:sha(p) for p in sources},path=VAB_PATH,embedding_dimension=width,
        formulas={m:LABELS[m] for m in args.modes},bn_state_sha=state_sha(bn),bn_epsilon=bn.eps,
        device=device,torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name(device) if device.startswith("cuda") else "CPU",evidence=evidence)
    fingerprint=digest(binding)
    lock=out/"provenance.json"
    if lock.exists():
        if not args.resume or digest(read(lock))!=fingerprint:
            raise ValueError("Immutable run differs; resume with identical settings or use a new --output")
    else:
        durable_json(lock,binding)
    state["fingerprint"]=fingerprint
    state["evidence"]=evidence
    progress=out/"progress.json"
    proof_path=out/"parity.json"
    if proof_path.exists() and args.resume:
        check=read(proof_path)
        if check["fingerprint"]!=fingerprint or digest(check["proof"])!=check["proof_sha"]:
            raise ValueError("Existing native parity proof differs")
        proof=check["proof"]
    else:
        sample=[next(row for row in rows if row[3]==v) for v in ("Aerial","Ground")]
        proof=parity(model,bn,sample_batch(root,sample,tf,device))
        durable_json(proof_path,dict(fingerprint=fingerprint,proof=proof,proof_sha=digest(proof)))
    state["parity"]=proof
    log("PASS g/v, G02 vs native BN input, G04 vs original GLOBAL, G03 BN and unchanged model state")
    if args.smoke:
        durable_json(out/"smoke.json",dict(status="PASS",images=2,proof=proof))
        return
    for m in args.modes:
        state["modes"][m]=dict(status="RUNNING")
    durable_json(progress,state)
    cuda=device.startswith("cuda")
    def execute(sub):
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        return vectors_for(model,bn,sample_batch(root,sub,tf,device),args.modes,device)
    vectors,artifacts,timing=extract_batches(out,rows,args.batch_size,args.modes,width,fingerprint,execute,log,state)
    state["timing"]=timing
    for m in args.modes:
        log(f"{m} | validating and completing four Plain retrieval protocols")
        vector=vectors[m]
        scores=metrics_for(out,m,vector,artifacts[m],binding["evaluator"],rows,protocols)
        state["modes"][m]=dict(status="COMPLETE",metrics=scores,feature_artifact=artifacts[m],dimension=vector.shape[1],
                              raw_norm=describe(np.linalg.norm(vector,axis=1)),
                              normalized_norm=describe(np.linalg.norm(evaluation.l2(vector),axis=1)),
                              finite=True,early_exit=True)
        durable_json(progress,state)
    state["modes"].update(get_references(args.reference,binding,rows,protocols,log))
    render(out,state)
    log(f"Report | {out/'REPORT.md'}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch",type=int,choices=(120,),default=120)
    parser.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    parser.add_argument("--checkpoint",type=Path,default=WEIGHTS/"model.safetensors")
    parser.add_argument("--manifest",type=Path,default=WORKSPACE/"history/local/C-P-E7/shared/split_manifest.json")
    parser.add_argument("--reference",type=Path,default=REFERENCE)
    parser.add_argument("--dataset-root",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--resume",action="store_true")
    operations=parser.add_mutually_exclusive_group()
    operations.add_argument("--smoke",action="store_true")
    operations.add_argument("--status",action="store_true")
    args=parser.parse_args()
    args.modes=list(dict.fromkeys(args.modes))
    if not 1<=args.batch_size<=64:
        parser.error("batch size must be in 1..64")
    if args.smoke:
        default=DEFAULT.with_name("E120-smoke")
    elif len(args.modes)==1:
        default=DEFAULT.with_name(f"E120-{args.modes[0]}")
    else:
        default=DEFAULT
    out=(args.output or default).resolve()
    progress=out/"progress.json"
    if args.status:
        if not progress.exists():
            print(f"PENDING | {out}")
        else:
            d=read(progress)
            print(f"Run {d['run_id']} | shards on disk: {len(list((out/'features').glob('*.npz')))}")
            for key,entry in d["modes"].items():
                print(key,entry["status"],entry.get("reason",""))
        return 0
    out.mkdir(parents=True,exist_ok=True)
    def log(message):
        line=f"[{timestamp()}] {message}"
        print(line,flush=True)
        with (out/"run.log").open("a",encoding="utf-8") as f:
            f.write(line+"\n")
    try:
        with writer(out,log):
            if progress.exists() and not args.resume:
                raise ValueError("Existing run requires --resume")
            state=read(progress) if progress.exists() else dict(run_id=out.name,modes={})
            for m in args.modes:
                entry=state["modes"].setdefault(m,dict(status="PENDING"))
                if entry["status"]=="RUNNING":
                    entry["status"]="INTERRUPTED"
            durable_json(progress,state)
            try:
                warnings.filterwarnings("ignore",message=r"Cython rank evaluation .* is unavailable.*",category=UserWarning)
                warnings.filterwarnings("ignore",message=r"TypedStorage is deprecated.*",category=UserWarning)
                with torch.inference_mode():
                    run(args,out,state,log)
                durable_json(progress,state)
                return 0
            except KeyboardInterrupt:
                for m in args.modes:
                    if state["modes"][m]["status"]=="RUNNING":
                        state["modes"][m]["status"]="INTERRUPTED"
                durable_json(progress,state)
                log("Interrupted; rerun with the same command and --resume.")
                return 130
            except (RuntimeError,OSError,ValueError,KeyError) as exc:
                for m in args.modes:
                    if state["modes"][m]["status"] in ("RUNNING","PENDING"):
                        state["modes"][m]=dict(status="FAILED" if state["modes"][m]["status"]=="RUNNING" else "BLOCKED",
                                              reason=str(exc))
                durable_json(progress,state)
                log(f"BLOCKED | {exc}")
                if isinstance(exc,torch.cuda.OutOfMemoryError):
                    log("OOM: preserve this run and use a new output for a smaller batch.")
                return 2
    except (OSError,ValueError) as exc:
        print(f"BLOCKED | {exc}",file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
