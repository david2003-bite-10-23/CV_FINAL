"""Explicitly opt in to the fixed E120 G02/G04 official CARGO test."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import warnings

import numpy as np
import torch
import yaml

from sgps_global_token_ablation import (WORKSPACE, WEIGHTS, HERE, VAB_PATH, SPLIT_SHA, PROTOCOLS, get_neck,
    extract_tokens, parity, extract_batches, locked_rows, sample_batch, pv4, evaluation,
    state_sha, describe, writer, durable_json, atomic_text, csv_write, digest, sha, read, timestamp)
from visa_workspace import datasets, model as workspace_model
from visa_workspace.spec import SPECS

MODES=("G02","G04")
DEFAULT=WORKSPACE/".local/sgps-global-token-ablation/E120_OFFICIAL_TEST"
PILOT_SUMMARY=WORKSPACE/".local/sgps-global-token-ablation/E120"
RUN_ID="af3e142ecd1341419f38f4af3498354f"
A00_ARCHIVE="01cf2f0f6e8477f8780b0bf47fb59484798bf9d7"
A00_CODE="418b4268a5778e3fb8f133eb5f1a44500a1d8532"
A00_PATH=f"results/runs/C-F-PV4/{RUN_ID}"
EVAL_FILES=("visa_workspace/evaluation.py","fastreid/evaluation/rank.py","fastreid/utils/compute_dist.py",
            "visa_workspace/model.py","visa_workspace/srcps.py",
            "fastreid/modeling/backbones/vision_transformer_multiview_ViSA.py",
            "fastreid/modeling/meta_arch/baseline_multi_view_ViSA.py")
SCHEMA=1


def git_blob(ref,path):
    return subprocess.check_output(["git","cat-file","blob",f"{ref}:{path}"],cwd=WORKSPACE)


def bytes_sha(raw):
    return hashlib.sha256(raw).hexdigest()


def archive():
    files=("artifact_manifest.json","test_summary.json","evaluation_identity.json","hf.json")
    blobs={f:git_blob(A00_ARCHIVE,f"{A00_PATH}/{f}") for f in files}
    records={f:json.loads(raw) for f,raw in blobs.items()}
    evidence=records["artifact_manifest.json"]
    for f in files[1:]:
        if bytes_sha(blobs[f])!=evidence["sha256"][f]:
            raise ValueError(f"Formal archive checksum differs: {f}")
    try:
        plain=git_blob(A00_ARCHIVE,f"{A00_PATH}/plain.json")
        if bytes_sha(plain)!=evidence["sha256"]["plain.json"]:
            raise ValueError("Published G05 Plain result checksum differs")
        records["plain.json"]=json.loads(plain)
    except (subprocess.SubprocessError,ValueError,KeyError) as exc:
        records["reference_error"]=str(exc)
    return records


def evaluator_proof(expected):
    blobs=[git_blob(A00_CODE,p) for p in EVAL_FILES]
    if digest([bytes_sha(b) for b in blobs])!=expected:
        raise ValueError("Archived PV4 evaluator code does not match its declared hash")
    old=ast.parse(blobs[0])
    current=ast.parse((WORKSPACE/EVAL_FILES[0]).read_bytes())
    def functions(tree):
        return {n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.FunctionDef)}
    a,b=functions(old),functions(current)
    paths=[*EVAL_FILES[1:3],"visa_workspace/datasets.py","fastreid/data/datasets/cargo.py"]
    if any(a[k]!=b[k] for k in ("distance","score","physical_camera")) or any(
            sha(WORKSPACE/p)!=bytes_sha(git_blob(A00_CODE,p)) for p in paths):
        raise ValueError("Current official parser or Plain scoring differs from published A00")
    return dict(archive_git=A00_CODE,archived_sha=expected,current_sha=evaluation.evaluator_sha(),
                parity="identical Plain distance, score, physical_camera, rank, distance kernel and official parser")


def official_rows(test):
    if set(test["protocols"])!=set(PROTOCOLS):
        raise ValueError("Missing official protocols")
    unique={}
    maps={}
    for name,d in test["protocols"].items():
        if name=="AG" and ({r[3] for r in d["query"]}!={"Aerial"} or {r[3] for r in d["gallery"]}!={"Ground"}):
            raise ValueError("Official AG direction differs")
        maps[name]={}
        for role in ("query","gallery"):
            positions=[]
            for path,pid,cam,view in d[role]:
                physical=evaluation.physical_camera("CARGO",path)
                row=[path,pid,physical+1,view]  # sample_batch converts dataset camera to zero-based.
                previous=unique.setdefault(path,(len(unique),row))
                if previous[1]!=row:
                    raise ValueError("Official protocols disagree on a shared image's metadata")
                positions.append(previous[0])
            maps[name][role]=positions
    return [v[1] for v in unique.values()],maps


def count_record(d):
    return dict(n_query=len(d["query"]),n_gallery=len(d["gallery"]),n_valid_query=d["valid_queries"])


def verified_reference(bundle,test,weight,evaluator):
    lock=bundle["artifact_manifest.json"]["lock"]
    hf=bundle["hf.json"]
    identity=bundle["evaluation_identity.json"]
    if bundle.get("reference_error"):
        raise ValueError(bundle["reference_error"])
    metrics=bundle["plain.json"]
    expected=dict(epoch=120,experiment_id="C-F-PV4",run_id=RUN_ID,dataset="CARGO",
                  split="official_test",split_sha=test["sha256"],checkpoint_sha=lock["weight_sha"],
                  evaluator_sha=evaluator["archived_sha"],resolved_config_sha=lock["identity"]["resolved_config_sha"])
    if (hf["sha256"]!=weight or not hf["forward_equivalence_verified"] or not hf["strict_load_verified"]
            or hf["lock"]!=lock or hf["run_id"]!=RUN_ID or lock["test_split_sha"]!=test["sha256"]
            or identity["test_manifest_sha"]!=test["sha256"] or any(identity.get(k)!=v for k,v in expected.items())
            or {r["protocol"] for r in metrics}!=set(PROTOCOLS) or len(metrics)!=len(PROTOCOLS)):
        raise ValueError("Published G05 checkpoint, split, or evaluator evidence differs")
    for row in metrics:
        d=test["protocols"][row["protocol"]]
        if (row.get("postproc")!="plain" or any(row.get(k)!=v for k,v in expected.items())
                or any(row.get(k)!=v for k,v in count_record(d).items())
                or any(not 0<=row[k]<=100 for k in ("rank1_pct","map_pct"))):
            raise ValueError("Published G05 Plain metrics are inconsistent")
    return dict(status="REUSED",dimension=1536,metrics=metrics,archive=A00_ARCHIVE,
                weight_export_sha=weight,evaluator_equivalence=evaluator)


def global_vectors(model,bn,batch,modes,device):
    def sync():
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
    sync()
    tick=time.perf_counter()
    g,v=extract_tokens(model,batch)
    sync()
    shared=time.perf_counter()-tick
    tick=time.perf_counter()
    d=g-v
    sync()
    subtract=time.perf_counter()-tick
    outputs={}
    if "G02" in modes:
        outputs["G02"]=d.flatten(1)
    neck=0.
    if "G04" in modes:
        tick=time.perf_counter()
        outputs["G04"]=bn(d).flatten(1)
        sync()
        neck=time.perf_counter()-tick
    arrays={k:v.cpu().numpy() for k,v in outputs.items()}
    arrays["seconds"]=np.asarray([shared,subtract,neck],dtype=np.float64)
    arrays["peak"]=np.asarray([torch.cuda.max_memory_allocated(device),torch.cuda.max_memory_reserved(device)]
                              if device.startswith("cuda") else [0,0],dtype=np.int64)
    return arrays


def score_protocol(features,d,indices):
    q,g=d["query"],d["gallery"]
    records=q+g
    n=len(q)
    ordered=features[indices["query"]+indices["gallery"]]
    ids=np.asarray([r[1] for r in records])
    cameras=np.asarray([r[2] for r in records])
    # Each query is ranked against the complete gallery in original order.
    result=evaluation.score(evaluation.distance(ordered,n,"plain"),ids,cameras,n)
    if result["n_valid_query"]!=d["valid_queries"] or any(not 0<=result[k]<=100 for k in ("rank1_pct","map_pct")):
        raise ValueError("Official Plain evaluator returned an invalid result")
    return dict(result,**count_record(d))


def persist_metrics(out,mode,features,artifact,protocols,maps,split_sha,evaluator,log):
    target=out/"metrics"/mode
    target.mkdir(parents=True,exist_ok=True)
    output=[]
    for p in PROTOCOLS:
        d=protocols[p]
        path=target/f"{p}.json"
        identity=dict(mode=mode,artifact=artifact,evaluator_sha=evaluator,split_sha=split_sha,
                      protocol_sha=digest(d),index_sha=digest(maps[p]),method="plain")
        if path.exists():
            try:
                old=read(path)
                row=old["row"]
                if (old["identity"]==identity and digest(row)==old["row_sha"] and row["protocol"]==p
                        and all(row.get(k)==v for k,v in count_record(d).items())
                        and all(0<=row[k]<=100 for k in ("rank1_pct","map_pct"))):
                    output.append(row)
                    log(f"{mode}/{p} | reused metrics")
                    continue
            except (OSError,ValueError,KeyError):
                pass
        log(f"{mode}/{p} | official Plain")
        tick=time.monotonic()
        row=dict(protocol=p,**score_protocol(features,d,maps[p]),seconds=time.monotonic()-tick)
        durable_json(path,dict(identity=identity,row=row,row_sha=digest(row)))
        output.append(row)
    return output


def pilot_background(binding):
    verified={}
    try:
        p=read(PILOT_SUMMARY/"provenance.json")
        summary=read(PILOT_SUMMARY/"summary.json")
        if (summary["fingerprint"]!=digest(p) or p["checkpoint"]!=binding["checkpoint"] or p["epoch"]!=120
                or p["config"]!=binding["config"] or p["split_sha"]!=SPLIT_SHA or p["evaluator"]!=binding["evaluator"]["current_sha"]
                or p["evidence"]["status"]!="TRAIN_SEEN_IN_SAMPLE"):
            return verified
        for m in ("G02","G04","G05"):
            item=summary["modes"].get(m,{})
            if item.get("status") in ("COMPLETE","REUSED") and {r["protocol"] for r in item["metrics"]}==set(PROTOCOLS):
                verified[m]=item["metrics"]
    except (OSError,ValueError,KeyError):
        return {}
    return verified



def render(out,state):
    sources=state["modes"]
    by_mode={m:{r["protocol"]:r for r in entry.get("metrics",[])} for m,entry in sources.items()}
    def fmt(row):
        return f"{row['rank1_pct']:.6f} / {row['map_pct']:.6f}" if row else "N/A"
    report=["# CARGO PV4 E120 — Official Test","",
            "固定 E120 權重。Official test、Plain cosine、無訓練。G05 為既有正式 A00。",
            "","| 模式 | 狀態 | 維度 | ALL R1/mAP | AG | GG | AA |",
            "|---|---|---:|---:|---:|---:|---:|"]
    csv_rows=[]
    for mode in ("G05",*MODES):
        entry=sources.get(mode,{})
        scores=by_mode.get(mode,{})
        report.append(f"| {mode} | {entry.get('status','PENDING')} | {entry.get('dimension','N/A')} | "
                      +" | ".join(fmt(scores.get(p)) for p in PROTOCOLS)+" |")
        csv_rows.extend(dict(mode=mode,status=entry["status"],**r) for r in scores.values())
    report.extend(["","## 差值（Rank-1 / mAP 百分點）","",
                   "| 比較 | ALL | AG | GG | AA |","|---|---:|---:|---:|---:|"])
    deltas={}
    for a,b in (("G04","G02"),("G02","G05"),("G04","G05")):
        name=f"{a}-{b}"
        lines={}
        for p in PROTOCOLS:
            x,y=by_mode.get(a,{}).get(p),by_mode.get(b,{}).get(p)
            lines[p]={k:x[k]-y[k] for k in ("rank1_pct","map_pct")} if x and y else None
        deltas[name]=lines
        report.append(f"| {name} | "+" | ".join(fmt(lines[p]) for p in PROTOCOLS)+" |")
    state["deltas_pp"]=deltas
    report.extend(["","## 既有 train-seen 結果（背景）","",
                   "| 模式 | ALL | AG | GG | AA |","|---|---:|---:|---:|---:|"])
    for mode in (*MODES,"G05"):
        rows={r["protocol"]:r for r in state.get("pilot_background",{}).get(mode,[])}
        report.append(f"| {mode} | "+" | ".join(fmt(rows.get(p)) for p in PROTOCOLS)+" |")
    report.extend(["","## 協議樣本數","","| 協議 | Query | Gallery | 有效 Query |","|---|---:|---:|---:|"])
    for p,r in state["counts"].items():
        report.append(f"| {p} | {r['n_query']} | {r['n_gallery']} | {r['n_valid_query']} |")
    t=state["timing"]
    report.extend(["","## 資料與計時","",
        f"- Official train/test 交集影像 {state['isolation']['image_overlap']}，交集 PID {state['isolation']['pid_overlap']}。",
        f"- Checkpoint SHA256 {state['checkpoint_sha']}。",
        f"- 共用 VAB 前向 {t['shared_vab']:.6f} s、減法 {t['G02_subtract']:.6f} s、G04 BN {t['G04_batchnorm']:.6f} s、"
        f" 寫盤 {t['disk_commit_seconds']:.6f} s（{t['timed_writes']}/{t['expected_shards']} shards 有計時）。"
        f" GPU peak allocated/reserved {t['peak_allocated']/2**30:.2f}/{t['peak_reserved']/2**30:.2f} GiB。"])
    for m in MODES:
        if m in by_mode and by_mode[m]:
            report.append(f"- {m} 檢索 {sum(r['seconds'] for r in by_mode[m].values()):.6f} s。")
    report.append("- 原始精度、特徵 norm 與非測試影像等價核對見 summary.json。")
    if sources.get("G05",{}).get("reason"):
        report.append(f"- G05 未驗證。{sources['G05']['reason']}")
    if csv_rows:
        csv_write(out/"metrics.csv",list(dict.fromkeys(k for r in csv_rows for k in r)),csv_rows)
    durable_json(out/"summary.json",state)
    with atomic_text(out/"REPORT.md",encoding="utf-8") as stream:
        stream.write("\n".join(report)+"\n")


def run(args,out,state,log):
    from fastreid.data.transforms import build_transforms

    weight=args.checkpoint
    if not weight.is_file():
        raise FileNotFoundError(weight)
    root=args.dataset_root
    if root is None:
        document=yaml.safe_load((WORKSPACE/"local.yaml").read_text(encoding="utf-8"))
        root=Path(document["datasets"]["CARGO"]["root"])
    root=root.resolve(strict=True)
    device=str(torch.device(args.device))
    bundle=archive()
    archive_lock=bundle["artifact_manifest.json"]["lock"]
    evaluator=evaluator_proof(archive_lock["evaluator_sha"])
    log("Verifying native PV4 weight, frozen BNNeck and official evaluator code")
    model,transform,grid,metadata=pv4(WORKSPACE,weight,WEIGHTS/"resolved.yaml",device)
    bn=get_neck(model,metadata)
    checkpoint=sha(weight)
    spec=SPECS["C-F-PV4"]
    cfg=workspace_model.resolved(spec,classes=archive_lock["identity"]["num_classes"],device="cpu")
    native=metadata["native_config"]
    if (checkpoint!=bundle["hf.json"]["sha256"] or str(transform)!=str(build_transforms(cfg,is_train=False))
            or list(cfg.MODEL.PIXEL_MEAN)!=native["MODEL"]["PIXEL_MEAN"]
            or list(cfg.MODEL.PIXEL_STD)!=native["MODEL"]["PIXEL_STD"]
            or args.batch_size!=cfg.TEST.IMS_PER_BATCH or native["TEST"]["IMS_PER_BATCH"]!=args.batch_size
            or cfg.TEST.FLIP.ENABLED or native["TEST"]["FLIP"]["ENABLED"]):
        raise ValueError("Checkpoint, preprocessing or batch differs from formal A00 test settings")
    sources=[Path(__file__),HERE/"sgps_global_token_ablation.py",HERE/"sgps_ablation_storage.py",
             HERE/"models.py",HERE/"report.py",HERE/"analyze_sgps_e120.py",
             WORKSPACE/"fastreid/modeling/heads/embedding_head.py",
             WORKSPACE/"fastreid/data/transforms/build.py"]
    base=dict(schema=SCHEMA,epoch=120,run_id=out.name,split="official_test",checkpoint=checkpoint,
        config=metadata["config_sha"],archive_config=archive_lock["identity"]["resolved_config_sha"],modes=args.modes,
        formulas={m:{"G02":"g-v","G04":"native_global_BNNeck(g-v)"}[m] for m in args.modes},
        path=VAB_PATH,grid=grid,width=bn.num_features,bn_state=state_sha(bn),bn_epsilon=bn.eps,
        evaluator=evaluator,preprocessing=str(transform),pixel_mean=native["MODEL"]["PIXEL_MEAN"],
        pixel_std=native["MODEL"]["PIXEL_STD"],batch_size=args.batch_size,num_workers=0,dtype="float32",
        device=device,torch=str(torch.__version__),data_root=str(root),
        hardware=torch.cuda.get_device_name(device) if device.startswith("cuda") else "CPU",
        sources={p.relative_to(WORKSPACE).as_posix():sha(p) for p in sources})
    proof_path=out/"parity.json"
    probe_id=digest([base,sha(args.pilot_manifest)])
    if proof_path.exists() and args.resume:
        proof=read(proof_path)
        if probe_id!=proof["fingerprint"] or digest(proof["checks"])!=proof["proof_sha"]:
            raise ValueError("Saved Pilot parity proof differs")
    else:
        held,_,_=locked_rows(args.pilot_manifest,root)
        sample=[next(r for r in held if r[3]==v) for v in ("Aerial","Ground")]
        batch=sample_batch(root,sample,transform,device)
        checks=parity(model,bn,batch)
        data=global_vectors(model,bn,batch,args.modes,device)
        for m in args.modes:
            a=data[m]
            if a.shape!=(2,bn.num_features) or not np.isfinite(a).all():
                raise ValueError("Invalid official-runner smoke features")
        proof=dict(fingerprint=probe_id,proof_sha=digest(checks),checks=checks,split="Pilot (train-derived)",n=2)
        durable_json(proof_path,proof)
    log("PASS non-test parity, downstream guard and unchanged model state")
    if args.smoke:
        durable_json(out/"smoke.json",dict(status="PASS",official_test_accessed=False,checks=proof["checks"]))
        return

    # No official test enumeration happens before explicit opt-in and proof above.
    log("Building official locked manifests and verifying train/test separation")
    train=datasets.train_manifest(spec,root,archive_lock["step"]//archive_lock["epoch"])
    if train["sha256"]!=archive_lock["identity"]["manifest_sha"]:
        raise ValueError("Official train manifest differs from the E120 archive")
    test=datasets.test_manifest(spec,root,train)
    counts={p:count_record(d) for p,d in test["protocols"].items()}
    published=bundle["test_summary.json"]
    if test["sha256"]!=archive_lock["test_split_sha"] or published!=dict(split_sha=test["sha256"],protocols=counts):
        raise ValueError("Official split/order or counts differ from the existing test lock")
    rows,maps=official_rows(test)
    image_overlap=len({r[0] for r in rows}&{r[0] for r in train["rows"]})
    pid_overlap=len({int(r[1]) for r in rows}&{int(str(r[1]).rsplit("_",1)[-1]) for r in train["rows"]})
    if image_overlap or pid_overlap:
        raise ValueError("Official test and train are not isolated")
    isolation=dict(train_sha=train["sha256"],test_sha=test["sha256"],image_overlap=image_overlap,pid_overlap=pid_overlap)
    lock=dict(base,split_sha=test["sha256"],isolation=isolation,rows=rows,protocol_maps=maps,counts=counts)
    fingerprint=digest(lock)
    ref=out/"provenance.json"
    if ref.exists():
        if not args.resume or digest(read(ref))!=fingerprint:
            raise ValueError("Immutable official run differs; resume with identical flags or use a new output")
    else:
        durable_json(ref,lock)
    try:
        state["modes"]["G05"]=verified_reference(bundle,test,checkpoint,evaluator)
    except (ValueError,KeyError,TypeError) as exc:
        state["modes"]["G05"]=dict(status="UNVERIFIED_REFERENCE",reason=str(exc))
    state.update(fingerprint=fingerprint,checkpoint_sha=checkpoint,counts=counts,isolation=isolation,
                 parity=proof["checks"],pilot_background=pilot_background(base))
    progress=out/"progress.json"
    for m in args.modes:
        state["modes"][m]=dict(status="RUNNING")
    durable_json(progress,state)
    def execute(sub):
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        return global_vectors(model,bn,sample_batch(root,sub,transform,device),args.modes,device)
    data,hashes,timing=extract_batches(out,rows,args.batch_size,args.modes,bn.num_features,
                                       fingerprint,execute,log,state)
    timing["G04_batchnorm"]=timing.pop("G03_head")
    state["timing"]=timing
    for m in args.modes:
        f=data[m]
        rowscores=persist_metrics(out,m,f,hashes[m],test["protocols"],maps,test["sha256"],evaluator["current_sha"],log)
        state["modes"][m]=dict(status="COMPLETE",dimension=f.shape[1],feature_artifact=hashes[m],metrics=rowscores,
            raw_norm=describe(np.linalg.norm(f,axis=1)),normalized_norm=describe(np.linalg.norm(evaluation.l2(f),axis=1)),
            finite=True,early_exit=True)
        durable_json(progress,state)
    render(out,state)
    log(f"Official test finished | {out/'REPORT.md'}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch",type=int,choices=(120,),default=120)
    parser.add_argument("--split",choices=("official-test",))
    parser.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    parser.add_argument("--checkpoint",type=Path,default=WEIGHTS/"model.safetensors")
    parser.add_argument("--pilot-manifest",type=Path,default=WORKSPACE/"history/local/C-P-E7/shared/split_manifest.json")
    parser.add_argument("--dataset-root",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--batch-size",type=int,default=128)
    parser.add_argument("--resume",action="store_true")
    options=parser.add_mutually_exclusive_group()
    options.add_argument("--smoke",action="store_true")
    options.add_argument("--status",action="store_true")
    args=parser.parse_args()
    if not(args.smoke or args.status) and args.split!="official-test":
        parser.error("Official evaluation requires explicit --split official-test")
    args.modes=list(dict.fromkeys(args.modes))
    suffix="-smoke" if args.smoke else f"-{args.modes[0]}" if len(args.modes)==1 else ""
    out=(args.output or DEFAULT.with_name(DEFAULT.name+suffix)).resolve()
    if args.smoke and out==DEFAULT.resolve():
        parser.error("Smoke needs an independent output directory")
    progress=out/"progress.json"
    if args.status:
        if not progress.exists():
            print(f"PENDING | {out}")
        else:
            state=read(progress)
            print(f"Run {state['run_id']} | shards on disk {len(list((out/'features').glob('*.npz')))}")
            for name,mode in state["modes"].items():
                print(name,mode["status"],mode.get("reason",""))
        return 0
    archived_tree=WORKSPACE/"results"
    provenance=out/"provenance.json"
    if (out.is_relative_to(archived_tree.resolve()) or out.is_relative_to(PILOT_SUMMARY.resolve())
            or (provenance.exists() and (args.smoke or read(provenance).get("split")!="official_test"))):
        parser.error("Use an independent official-test output directory")
    out.mkdir(parents=True,exist_ok=True)
    def log(msg):
        text=f"[{timestamp()}] {msg}"
        print(text,flush=True)
        with (out/"run.log").open("a",encoding="utf-8") as stream:
            stream.write(text+"\n")
    try:
        with writer(out,log):
            if progress.exists() and not args.resume:
                raise ValueError("Existing run requires --resume")
            state=read(progress) if progress.exists() else dict(run_id=out.name,modes={})
            for name in args.modes:
                entry=state["modes"].setdefault(name,dict(status="PENDING"))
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
                for name in args.modes:
                    if state["modes"][name]["status"]=="RUNNING":
                        state["modes"][name]["status"]="INTERRUPTED"
                durable_json(progress,state)
                log("Interrupted; run the same command with --resume.")
                return 130
            except (ValueError,RuntimeError,OSError,KeyError,subprocess.SubprocessError) as exc:
                for name in args.modes:
                    entry=state["modes"][name]
                    if entry["status"]!="COMPLETE":
                        state["modes"][name]=dict(status="FAILED" if entry["status"]=="RUNNING" else "BLOCKED",
                                                  reason=str(exc))
                durable_json(progress,state)
                log(f"BLOCKED | {exc}")
                if isinstance(exc,torch.cuda.OutOfMemoryError):
                    log("OOM: E120 shards are preserved; this run keeps the formal batch and precision.")
                return 2
    except (ValueError,OSError) as exc:
        print(f"BLOCKED | {exc}",file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
