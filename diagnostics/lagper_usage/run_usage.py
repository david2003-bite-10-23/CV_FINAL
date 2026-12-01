"""Native LAGPeR L-R0 JX8 E120 Top-2 usage and allocation diagnostic."""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
import traceback

HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parents[1]
SOURCE=WORKSPACE/".local/console-update-worktree"
for path in (WORKSPACE/"diagnostics/cargo_clustering",
             WORKSPACE/"diagnostics/cargo_clustering/capacity_v41",
             WORKSPACE/"diagnostics/cargo_clustering/top2_weights",SOURCE):
    sys.path.insert(0,str(path))

import numpy as np
import torch
from threadpoolctl import threadpool_limits
import yaml

from allocation import profiles
from progress import Progress
from stats_rank import analyze, normalize
from usage_report import publish

PIN="808aaec0f1cd69780b3ec1dd8409ef034eaa7d76"
RUN="0bb3efb8470e4f3893131ef146e3a339"
SHA="afac6727b8162cb24641d5507dfc4a99e91b1d74ef82b55d6247e304740b79ce"
CFG="f18f4184181183b19f0b80c292d0e3bb3241b1cd39f51422b2219c1ab9979471"
TRAIN="7d22c13ca9f53c3d044f7be1b2a203db1854313d2db8d0aa1bf2017d99e6704a"
SPLIT="02ee54517d4f8efc2ac6a61349e0c6bad78a2a7d0c72ebe49165cd4d629b5e73"
SHARD=1024
GROUPS=("shared","aerial","ground")
BACKBONE="fastreid/modeling/backbones/vision_transformer_multiview_ViSA.py"


def check_source():
    if not SOURCE.is_dir():
        raise ValueError(f"Pinned code worktree is missing: {SOURCE}")
    rev=subprocess.check_output(["git","rev-parse","HEAD"],cwd=SOURCE,text=True).strip()
    diff=subprocess.run(["git","diff","--quiet",PIN,"--","fastreid","visa_workspace/model.py",
                        "visa_workspace/evaluation.py","visa_workspace/datasets.py","visa_workspace/spec.py"],
                        cwd=SOURCE,check=False,capture_output=True)
    if rev!=PIN or diff.returncode:
        raise ValueError("L-R0 model/evaluator source differs from the pinned training snapshot")


def audit_and_manifest(profile, local_file):
    from visa_workspace.datasets import train_manifest
    from visa_workspace.settings import dataset_inputs, research_lock
    from visa_workspace.spec import SPECS, digest, read, sha
    archived=WORKSPACE/".local/runs/L-R0"/RUN
    weight=archived/"E120.pth"
    ids,proof=(read(archived/f) for f in ("identity.json","E120.manifest.json"))
    train=read(archived/"train_manifest.json")
    spec=SPECS["L-R0"]
    if (not ids or not proof or not train or not weight.is_file() or
            (ids.get("id"),ids.get("run_id"),ids.get("code_sha"),ids.get("resolved_config_sha"),
             ids.get("manifest_sha"),ids.get("spec_sha"))!=("L-R0",RUN,PIN,CFG,TRAIN,digest(spec))
            or (proof.get("epoch"),proof.get("step"),proof.get("sha256"),proof.get("identity"))!=(120,38160,SHA,ids)):
        raise ValueError("L-R0 E120 identity/proof is missing or differs. Top-3 and all other weights are rejected.")
    if (profile!={"dataset":"LAGPeR","checkpoint":"L-R0","epoch":120,"sha256":SHA,"top_k":2}):
        raise ValueError("This profile accepts only the original LAGPeR L-R0 Top-2 E120")
    init=research_lock()["initialization"]["JX"]
    if ids["init_weight_sha"]!=init["sha256"] or ids["init_tensor_sha"]!=init["tensor_sha256"]:
        raise ValueError("Original JX initialization evidence differs from the research lock")
    raw_config=(archived/"resolved.yaml").read_text(encoding="utf-8")
    if digest(raw_config)!=CFG:
        raise ValueError("Resolved training config hash differs")
    cfg=yaml.safe_load(raw_config)
    backbone=cfg["MODEL"]["BACKBONE"]
    if backbone.get("TOP_K")!=2 or spec["expert_top_k"]!=2:
        raise ValueError("TOPK_MISMATCH: archived native training config is not Top-2")
    if (backbone.get("EXPERTS"),cfg["SOLVER"]["MAX_EPOCH"],cfg["SOLVER"]["IMS_PER_BATCH"],
            cfg["DATALOADER"]["NUM_INSTANCE"],backbone["PRETRAIN_PATH"])!=(8,120,128,8,"@initialization/JX"):
        raise ValueError("Historical JX8 E120 training configuration differs")
    log=(archived/"train.jsonl").read_text(encoding="utf-8").splitlines()
    last=json.loads(log[-1]) if log else {}
    if (last.get("epoch"),last.get("step"))!=(120,38160):
        raise ValueError("L-R0 training log does not reach the locked E120 boundary")
    hf=read(archived/"hf.json")
    if hf and (hf.get("lock",{}).get("weight_sha")!=SHA or hf.get("run_id")!=RUN):
        raise ValueError("Published inference artifact does not link to the same E120")
    optim=read(archived/"optimizer_groups.json",[])
    tokens={n:g["lr"] for g in optim for n in g["names"]
            if n in ("backbone.base.view_token_sky","backbone.base.view_token_ground")}

    local=yaml.safe_load(local_file.read_text(encoding="utf-8-sig"))
    root,steps=dataset_inputs(spec,local)
    current=train_manifest(spec,root,steps)
    if train!=current or current.get("sha256")!=TRAIN:
        raise ValueError("Official LAGPeR train manifest differs from the original L-R0")
    prior=WORKSPACE/".local/lagper-e20-pilot"
    val=read(prior/"validation_manifest.json")
    fitting=read(prior/"train_manifest.json")
    rows=make_rows(train,val,fitting)
    proof_result=dict(dataset="LAGPeR",checkpoint="L-R0",run=RUN,epoch=120,weight_sha=SHA,
        config_sha=CFG,training_commit=PIN,source_backbone_sha=sha(SOURCE/BACKBONE),
        native_k=2,experts=[8,8,8],initialization="JX ViT-B/16",initialization_sha=init["sha256"],
        official_train_sha=TRAIN,ranking_split_sha=SPLIT if val else None, split_seed=val["seed"] if val else 42,
        split_source="existing LAGPeR E20 PID partition" if val else "new seed-42 train-only diagnostic partition",
        view_token_lr=tokens if len(tokens)==2 else "UNKNOWN",
        compliance=("CONFIG_CHECKED" if len(tokens)==2 and set(tokens.values())=={cfg["SOLVER"]["BASE_LR"]}
                    else "VIEW_TOKEN_EVIDENCE_UNVERIFIED"),
        transform=dict(size=cfg["INPUT"]["SIZE_TEST"],mean=cfg["MODEL"]["PIXEL_MEAN"],std=cfg["MODEL"]["PIXEL_STD"]),
        router_source=BACKBONE,router_lines=[235,246,249,254,255,266],
        aggregate_lines=[734,753,789,790,794,796,800,802],
        coefficients="Linear on original Router input, native Top-2 logits, selected softmax; "
                     "Aggregate broadcasts identical weights across token/channel axes",
        training_images=train["images"], training_pids=train["identities"],
        published_weight=({k:hf.get(k) for k in ("repo_id","path","revision","sha256")} if hf else None))
    return weight,root,rows,cfg,ids,proof_result


def make_rows(train, val, fitting):
    from visa_workspace.spec import digest
    from random import Random
    all_rows=train["rows"]
    path_ids=[r[0] for r in all_rows]
    if len(set(path_ids))!=len(path_ids) or any(not r.startswith("bounding_box_train/") or ".." in Path(r).parts for r in path_ids):
        raise ValueError("Training manifest contains duplicated or non-train paths")
    pids={int(r[1].rsplit("_",1)[-1]) for r in all_rows}
    def hashed(blob):
        return digest({k:v for k,v in blob.items() if k!="sha256"})
    if val is not None:
        if (not fitting or val["source_sha"]!=train["sha256"] or val["sha256"]!=hashed(val)
                or fitting["sha256"]!=hashed(fitting) or val["sha256"]!=SPLIT):
            raise ValueError("Existing LAGPeR PID split identity differs")
        held=set(val["heldout_pids"])
        if not held<pids or len(held)!=len(val["heldout_pids"]):
            raise ValueError("Held-out PID mismatch")
    else:
        if fitting is not None:
            raise ValueError("Only half of the archived split is present")
        held=set(Random(42).sample(sorted(pids),round(len(pids)*.1)))
    result=[[*r,"held" if int(r[1].rsplit("_",1)[-1]) in held else "fit"] for r in all_rows]
    if fitting and [r[:-1] for r in result if r[-1]=="fit"]!=fitting["rows"]:
        raise ValueError("Existing E20 fitting membership differs")
    if {r[3] for r in result}!={"Aerial","Ground"} or {r[4] for r in result}!={"fit","held"}:
        raise ValueError("Missing or unsupported LAGPeR view or split")
    return result


def expected(group,rows,start,end):
    return np.asarray([i for i in range(start,end) if group=="shared" or rows[i][3].lower()==group],dtype=np.int64)


def cache_read(folder, rows, start, end, key):
    from visa_workspace.spec import read, sha
    path=folder/f"{start:06}.npz"
    marker=read(path.with_suffix(".json"))
    if marker is None:
        return None
    if marker.get("key")!=key or marker.get("start")!=start or marker.get("end")!=end or not path.is_file() or sha(path)!=marker.get("sha"):
        raise ValueError(f"Corrupt or mismatched shard at row {start}")
    with np.load(path,allow_pickle=False) as file:
        result={g:{name:file[f"{g}_{name}"] for name in ("row","logits","ids","weights")} for g in GROUPS}
    for g,r in result.items():
        n=len(r["row"])
        if (not np.array_equal(r["row"],expected(g,rows,start,end)) or r["logits"].shape!=(n,8)
                or r["ids"].shape!=(n,2) or r["weights"].shape!=(n,2)
                or r["ids"].dtype.kind not in "iu" or r["weights"].dtype!=np.float32
                or r["logits"].dtype!=np.float32 or not np.isfinite(r["logits"]).all()
                or np.any(r["ids"]<0) or np.any(r["ids"]>=8)):
            raise ValueError(f"Shard view mask/shape or IDs differ at row {start}/{g}")
        assert_native_capture(r["logits"],r["ids"],r["weights"])
    return result


def assert_native_capture(logits,ids,weights):
    selected=np.take_along_axis(logits,ids,1)
    order=np.sort(logits,axis=1)[:, -2:][:, ::-1]
    soft=np.exp((selected-selected[:,:1]).astype(float))
    soft/=soft.sum(1,keepdims=True)
    if (not np.array_equal(selected,order) or np.any(ids[:,0]==ids[:,1])
            or not np.isfinite(weights).all() or np.any(weights<0)
            or not np.allclose(weights,soft,rtol=0,atol=2e-6)):
        raise ValueError("Native Top-2 order or selected-softmax mixture differs")
    return float(np.max(np.abs(weights-soft))) if len(ids) else 0.


def store_shard(folder,data,start,end,key):
    from visa_workspace.spec import put,sha
    path=folder/f"{start:06}.npz"
    temp=path.with_suffix(".tmp")
    with temp.open("wb") as out:
        np.savez(out,**{f"{g}_{k}":v for g,r in data.items() for k,v in r.items()})
    temp.replace(path)
    put(path.with_suffix(".json"),dict(key=key,start=start,end=end,sha=sha(path)))


@contextmanager
def gpu_lock(enabled):
    if not enabled:
        yield
        return
    path=WORKSPACE/".local/gpu_writer.lock"
    with path.open("x",encoding="utf-8") as f:
        f.write(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink()



def evaluation_item(row,root):
    from visa_workspace.evaluation import physical_camera
    file,pid,camera,view,_=row
    numeric_camera=int(str(camera).rsplit("_",1)[-1])
    if numeric_camera!=physical_camera("LAGPeR",file):
        raise ValueError("Official train camera metadata differs from the pinned eval mapping")
    return str(root/file),int(str(pid).rsplit("_",1)[-1]),numeric_camera,view


def evaluation_config(cfg_data,device):
    from fastreid.config import CfgNode, get_cfg

    archived=deepcopy(cfg_data)
    # The pinned JX run serialized its multiplier as integer 1. YACS requires
    # the float type from its defaults. The audited archive remains untouched.
    factor=archived["SOLVER"]["PRETRAINED_LR_FACTOR"]
    if type(factor) is int:
        archived["SOLVER"]["PRETRAINED_LR_FACTOR"]=float(factor)
    cfg=get_cfg()
    cfg.set_new_allowed(True)
    cfg.merge_from_other_cfg(CfgNode(archived,new_allowed=True))
    cfg.MODEL.DEVICE=device
    cfg.MODEL.BACKBONE.PRETRAIN=False
    cfg.MODEL.BACKBONE.PRETRAIN_PATH=""
    cfg.DATASETS.TESTS=()
    cfg.DATASETS.COMBINEALL=False
    cfg.freeze()
    return cfg


@torch.inference_mode()
def capture_shards(weight,root,rows,cfg,checkpoint_id,args,folder,key,spans,progress):
    from fastreid.data.build import fast_batch_collator
    from fastreid.data.common import CommDataset
    from fastreid.data.transforms import build_transforms
    from visa_workspace.model import build, routers
    from visa_workspace.spec import SPECS

    state=torch.load(weight,map_location="cpu",weights_only=True,mmap=True)
    if state.get("identity")!=checkpoint_id or state.get("epoch")!=120 or state.get("step")!=38160:
        raise ValueError("The actual E120 payload does not match its committed identity")
    network=build(SPECS["L-R0"],cfg)
    network.load_state_dict(state["model"],strict=True)
    del state
    network.eval()
    groups=routers(network.backbone)
    if any(g.top_k!=2 or g.num_experts!=8 or
           not isinstance(g.gate,torch.nn.Linear) or g.gate.out_features!=8 for g in groups.values()):
        raise ValueError("TOPK_MISMATCH or wrong Expert capacity in the strict-loaded network")
    data=CommDataset([evaluation_item(r,root) for r in rows],build_transforms(cfg,is_train=False),relabel=False)
    raw,captured={},{}

    def record(group,output):
        weight,ids,_=output
        logits=raw.pop(group)
        picked=logits.gather(1,ids)
        if (ids.shape[-1]!=2 or not torch.equal(picked,logits.topk(2,dim=-1).values)
                or not torch.allclose(picked.softmax(-1),weight,rtol=0,atol=2e-6)):
            raise ValueError(f"{group} differs from the native selected-softmax forward")
        captured[group]=[a.detach().cpu().numpy() for a in (logits,ids,weight)]

    already=len(rows)-sum(end-start for start,end in spans)
    started=monotonic()
    folder.mkdir(parents=True,exist_ok=True)
    def forward(indices):
        batch=fast_batch_collator([data[i] for i in indices])
        model_batch={name:x.to(args.device) if torch.is_tensor(x) else x for name,x in batch.items()}
        network(model_batch)

    def validate_batch(begin,stop):
        from visa_workspace.spec import put
        batched=captured.copy()
        captured.clear()
        parsed={}
        indices=dict()
        for i in range(begin,stop):
            indices.setdefault(rows[i][3],i)
        for i in indices.values():
            forward([i])
            for g,event in captured.items():
                offset=int(np.flatnonzero(expected(g,rows,begin,stop)==i)[0])
                base_logits,base_ids,base_weight=(x[offset:offset+1] for x in batched[g])
                if not np.allclose(event[0],base_logits,atol=2e-4,rtol=1e-5):
                    raise ValueError("Single-image and batched native logits differ beyond FP32 tolerance")
                if (not np.array_equal(event[1],base_ids) and
                        not np.allclose(np.take_along_axis(event[0],event[1],1),
                                        np.take_along_axis(event[0],base_ids,1),atol=2e-4,rtol=0)):
                    raise ValueError("Batch size changed native Expert selection outside ties")
                error=float(np.max(np.abs(event[2]-base_weight)))
                if error>2e-4:
                    raise ValueError("Batch size altered native mixture weights")
                old=parsed.get(g,{})
                parsed[g]=dict(logit_max_abs=max(old.get("logit_max_abs",0),float(np.max(np.abs(event[0]-base_logits)))),
                    weight_max_abs=max(old.get("weight_max_abs",0),error))
            captured.clear()
        captured.update(batched)
        put(folder/"batch_parity.json",dict(checked=parsed,first_row=begin,test_batch=stop-begin,cache_key=key))

    with ExitStack() as stack:
        for group,router in groups.items():
            stack.callback(router.gate.register_forward_hook(lambda m,a,y,g=group:raw.update({g:y})).remove)
            stack.callback(router.register_forward_hook(lambda m,a,y,g=group:record(g,y)).remove)
        for start,end in spans:
            lists={g:{k:[] for k in ("row","logits","ids","weights")} for g in GROUPS}
            for begin in range(start,end,args.batch):
                stop=min(begin+args.batch,end)
                forward(range(begin,stop))
                if start==spans[0][0] and begin==start and stop-start>1:
                    validate_batch(begin,stop)
                for group in GROUPS:
                    positions=expected(group,rows,begin,stop)
                    event=captured.pop(group,None)
                    if (not len(positions) and event is not None) or (len(positions) and
                            (event is None or len(event[0])!=len(positions))):
                        raise ValueError("Actual Router groups disagree with the pinned Aerial/Ground mapping")
                    if event is not None:
                        for name,values in zip(lists[group],(positions,*event),strict=True):
                            lists[group][name].append(values)
                if raw or captured:
                    raise ValueError("Unconsumed native routing events")
                done=already+stop-start
                elapsed=monotonic()-started
                progress.advance(done/len(rows),f"{done:,}/{len(rows):,} 影像 | forward {elapsed:.0f}s")
            empty=dict(row=np.empty(0,dtype=np.int64),logits=np.empty((0,8),dtype=np.float32),
                       ids=np.empty((0,2),dtype=np.int64),weights=np.empty((0,2),dtype=np.float32))
            shard={g:{k:np.concatenate(v) if v else empty[k] for k,v in r.items()} for g,r in lists.items()}
            store_shard(folder,shard,start,end,key)
            already+=end-start


def analyze_groups(rows,shards,progress):
    out={}
    for index,group in enumerate(GROUPS,1):
        progress.begin("使用率／容量",index,len(GROUPS),group)
        data={k:np.concatenate([s[group][k] for s in shards]) for k in ("row","logits","ids","weights")}
        if not np.array_equal(data["row"],expected(group,rows,0,len(rows))):
            raise ValueError("Full capture is not exhaustive, unique and ordered")
        meta=[rows[i] for i in data["row"]]
        pid=np.array([r[1] for r in meta])
        part=np.array([r[4] for r in meta])
        view=np.array([r[3] for r in meta])
        scores=np.take_along_axis(data["logits"],data["ids"],1)
        native=normalize(data["ids"],scores,data["weights"])
        if len(native["keep"])!=len(meta):
            raise ValueError(f"{group}: invalid native Router events: {native['invalid']}")
        portion=dict(fit=part=="fit",held=part=="held",full=part!="")
        sections={}
        for j,(name,mask) in enumerate(portion.items()):
            progress.advance(j/6,f"{name} 權重統計與 PID bootstrap")
            sections[name],_=analyze(native["ids"][mask],native["scores"][mask],
                                     native["router"][mask],pid[mask],8)
        coeff=native["router"]
        weights=coeff/coeff.sum(1,keepdims=True)
        progress.advance(.6,"90% 派送容量與 fitting-locked bootstrap")
        values=profiles(native["ids"],weights,part,pid)
        shared={}
        if group=="shared":
            for v in ("Aerial","Ground"):
                mask=view==v
                stats,_=analyze(native["ids"][mask & portion["held"]],native["scores"][mask & portion["held"]],
                                 coeff[mask & portion["held"]],pid[mask & portion["held"]],8)
                shared[v]=dict(held=stats,coverage=profiles(native["ids"][mask],weights[mask],part[mask],pid[mask]))
        out[group]=dict(sections=sections,allocation=values,shared_views=shared,
            coverage_audit={s:dict(expected=int(m.sum()),captured=int(m.sum()),valid=int(m.sum()),
                                   excluded=0,duplicate=0,missing=0,pids=len(set(pid[m]))) for s,m in portion.items()},
            mixture_softmax_error=assert_native_capture(data["logits"],data["ids"],data["weights"]))
        progress.finish("完成")
    return out


def main():
    from visa_workspace.spec import digest,put,sha
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",type=Path,default=HERE/"l-r0-e120.yaml")
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--batch",type=int,default=32)
    parser.add_argument("--local-config",type=Path,default=WORKSPACE/"local.yaml")
    parser.add_argument("--output",type=Path,default=WORKSPACE/".local/etgm_usage/LAGPeR/L-R0")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run",action="store_true")
    mode.add_argument("--cache-only",action="store_true")
    parser.add_argument("--resume",action="store_true",help="Reuse committed matching shards")
    args=parser.parse_args()
    if args.batch<1:
        parser.error("batch must be positive")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    root_out=None
    proof=None
    lock=None
    try:
        with Progress() as progress,threadpool_limits(limits=4):
            progress.message("核對 LAGPeR L-R0 E120 Top-2 與 train-only PID split")
            check_source()
            weight,root,rows,archived_cfg,checkpoint_id,proof=audit_and_manifest(
                yaml.safe_load(args.profile.read_text(encoding="utf-8")),args.local_config)
            cfg=evaluation_config(archived_cfg,args.device)
            for row in rows:
                evaluation_item(row,root)
            if sha(weight)!=SHA:
                raise ValueError("Actual local E120 checkpoint SHA mismatch")
            proof["row_sha"]=digest(rows)
            proof["file_hash_verified"]=True
            progress.message(f"E120 SHA 已核對，原訓練 Top-2，{len(rows):,} 張，split seed {proof['split_seed']}")
            identity=dict(dataset="LAGPeR",checkpoint="L-R0",epoch=120,sha=SHA,config_sha=CFG,
                source=PIN,split_sha=digest(rows),device=args.device,batch=args.batch,shard=SHARD,
                capture_code=sha(Path(__file__)),torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name() if args.device=="cuda" and torch.cuda.is_available() else None)
            key=digest(identity)
            root_out=args.output/f"{SHA[:12]}-{key[:12]}"
            if not args.dry_run:
                root_out.mkdir(parents=True,exist_ok=True)
                candidate=root_out/".active"
                with candidate.open("x",encoding="utf-8") as stream:
                    stream.write(str(os.getpid()))
                lock=candidate
            elif not root_out.is_dir():
                progress.message("Dry-run：資料與權重查核通過；尚無此設定的診斷快取。真實 forward 未執行。")
                return 0
            cache=root_out/"cache"
            spans=[(i,min(i+SHARD,len(rows))) for i in range(0,len(rows),SHARD)]
            got=[cache_read(cache,rows,start,end,key) for start,end in spans]
            pending=[pair for pair,item in zip(spans,got,strict=True) if item is None]
            progress.message(f"Router 快取已完成 {len(spans)-len(pending)}/{len(spans)} shards")
            if args.dry_run:
                progress.message("Dry-run 完成，真實 forward 未執行。")
                return 0
            if pending and len(pending)<len(spans) and not (args.resume or args.cache_only):
                raise ValueError("Partially captured run exists. Add --resume to reuse committed shards.")
            put(root_out/"audit.json",proof)
            put(root_out/"run_manifest.json",dict(identity,status="RUNNING"))
            put(root_out/"private_rows.json",rows)
            if pending and args.cache_only:
                raise ValueError(f"Cache-only missing {len(pending)} full native-forward shards")
            if pending:
                if args.device=="cuda" and not torch.cuda.is_available():
                    raise ValueError("CUDA unavailable; use --device cpu or a matching existing cache")
                progress.begin("擷取 Router",1,1,"L-R0")
                with gpu_lock(args.device=="cuda"):
                    capture_shards(weight,root,rows,cfg,checkpoint_id,args,cache,key,pending,progress)
                progress.finish("全量擷取完成")
                got=[cache_read(cache,rows,start,end,key) for start,end in spans]
            payload=analyze_groups(rows,got,progress)
            warning=any(r["allocation"]["sensitive"] or r["allocation"]["near_threshold"] for r in payload.values())
            status="DONE_WITH_WARNINGS" if warning or proof["compliance"]!="CONFIG_CHECKED" else "DONE"
            manifest=dict(identity,status=status,shards=len(spans),reused_shards=len(spans)-len(pending),
                          extracted_shards=len(pending),native_forward_verified=True)
            put(root_out/"summary.json",payload)
            put(root_out/"run_manifest.json",manifest)
            report,bundle=publish(root_out,manifest,proof,payload)
            progress.message(f"{status} | {report}")
            progress.message(f"報告包 {bundle}")
        return 0
    except (Exception,KeyboardInterrupt) as exc:
        status="PAUSED" if isinstance(exc,KeyboardInterrupt) else "BLOCKED"
        if lock is not None:
            put(root_out/"run_manifest.json",dict(status=status,error_type=type(exc).__name__))
            (root_out/"run.log").write_text(traceback.format_exc(),encoding="utf-8")
            publish(root_out,dict(status=status,error_type=type(exc).__name__),proof,{})
        print(f"{status}: {exc}",file=sys.stderr)
        return 130 if status=="PAUSED" else 2
    finally:
        if lock is not None:
            lock.unlink()


if __name__=="__main__":
    raise SystemExit(main())
