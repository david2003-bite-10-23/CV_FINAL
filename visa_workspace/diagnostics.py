"""Fixed training-sample diagnostics and anonymous export verification."""
from collections import defaultdict
import json
import math
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from .artifacts import download
from .evaluation import evaluate, load_model
from .registry import now
from .settings import Blocked
from .spec import METHODS, REPRO_MODELS, ROOT, put, read, sha
from .srcps import grid_positions, kernel, ordered_indices, original_top64

def patch_stats(raw, indices, features, coords):
    base = original_top64(raw)
    minv, maxv = raw.amin(dim=1,keepdim=True),raw.amax(dim=1,keepdim=True)
    rel = (raw-minv)/(maxv-minv).clamp_min(1e-8)
    def score(idx):
        selected = features.gather(1,idx.unsqueeze(-1).expand(-1,-1,features.shape[-1]))
        selected = F.normalize(selected,dim=-1)
        positions = coords[idx]
        redundancy = kernel(selected,positions,selected,positions)
        redundancy.diagonal(dim1=1,dim2=2).zero_()
        return [raw.gather(1,idx).mean(1).tolist(),rel.gather(1,idx).mean(1).tolist(),
                redundancy.amax(2).mean(1).tolist()]
    kept=(indices[:,:,None]==base[:,None,:]).any(2).sum(1).tolist()
    protected=(ordered_indices(raw,base)[:,:48,None]==indices[:,None,:]).any(2).all(1).tolist()
    return dict(original=base.tolist(), selected=indices.tolist(), baseline=score(base), improved=score(indices),
                replaced=[64-size for size in kept], top48_preserved=protected)

def routing_summary(folder):
    source=folder/"train.jsonl"
    if not source.is_file():
        raise Blocked("E7 diagnostic requires original training routing logs")
    model={}
    for line in source.read_text(encoding="utf-8").splitlines():
        row=json.loads(line)
        for group,(counts, probability_mass, n, loss, histogram) in row.get("routing",{}).items():
            if not n or sum(counts)!=2*n:
                raise Blocked("Router diagnostic denominator differs from Top-2 group counts")
            f=[count/(2*n) for count in counts]
            p=[value/n for value in probability_mass]
            entropy=-sum(value*math.log(value) for value in f if value)
            model.setdefault(group,[]).append(dict(epoch=row["epoch"], selected=counts, items=n, f=f, p=p,
                entropy=entropy,effective_experts=math.exp(entropy),load_raw=loss/n,load_weighted=.0001*loss/n,
                weights_histogram=histogram))
    if set(model)!={"shared","aerial","ground"}:
        raise Blocked("Required E7 group diagnostics are incomplete")
    return model

@torch.inference_mode()
def select_diagnostics(spec, root, checkpoint, lock, train, public):
    from fastreid.data.build import fast_batch_collator
    from fastreid.data.common import CommDataset
    from fastreid.data.transforms import build_transforms
    result=[]
    model,cfg=load_model(spec,lock["identity"],checkpoint,public=public)
    cams=defaultdict(list)
    for row in train["rows"]:
        cams[row[2]].append(row)
    rng=Random(0)
    sample=[row for camera in sorted(cams) for row in rng.sample(cams[camera],min(len(cams[camera]),20))]
    items=[(str(root/path),pid,int(str(cam).rsplit("_",1)[-1]),view) for path,pid,cam,view in sample]
    dataset=CommDataset(items,build_transforms(cfg,is_train=False),relabel=False)
    captured=[]
    def observe(inv,spe,features,grid,a,b,reason):
        coordinates=grid_positions(grid.num_y,grid.num_x,inv.device)
        one=patch_stats(inv.float(),a,features.float(),coordinates)
        two=patch_stats(spe.float(),b,features.float(),coordinates)
        captured.append((one,two,reason.tolist()))
    model.backbone.workspace_selector_observer=observe
    device=next(model.parameters()).device
    for start in range(0,len(items),8):
        stop=min(start+8,len(items))
        batch=fast_batch_collator([dataset[i] for i in range(start,stop)])
        # The collator returns CPU tensors; the evaluation model lives on the GPU.
        model({k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()})
        one,two,flags=captured.pop()
        for i,row in enumerate(sample[start:stop]):
            patches=[{name:([v[i] for v in values] if name in ("baseline","improved") else values[i])
                      for name,values in valueset.items()} for valueset in (one,two)]
            original=len(set(patches[0]["original"]) & set(patches[1]["original"]))
            improved=len(set(patches[0]["selected"]) & set(patches[1]["selected"]))
            annotated=dict(view=row[3],camera=row[2],INV=patches[0],SPE=patches[1],fallback=flags[i],
                           intersection_base=original,intersection_new=improved,union_base=128-original,
                           union_new=128-improved)
            result.append(annotated)
    return result

def save_diagnostics(spec,folder,root,checkpoint,lock,train,public):
    target=folder/"diagnostics.json"
    if read(target,{}).get("checkpoint_sha")==lock["weight_sha"]:
        return
    diagnostics=dict(status="verified",checkpoint_sha=lock["weight_sha"],timestamp=now())
    if spec["e6"]:
        from .train import device_writer
        with device_writer():
            diagnostics["selection"]=select_diagnostics(spec,root,checkpoint,lock,train,public)
    if spec["e7"]:
        diagnostics["routing"]=routing_summary(folder)
    if spec["e6"] or spec["e7"]:
        put(target,diagnostics)

def verify_export(spec,folder,root,lock,train,pulse):
    record=read(folder/"hf.json")
    if not record or record.get("lock")!=lock:
        from .artifacts import WEIGHTS
        record=next((r for r in read(WEIGHTS,[]) if r.get("lock")==lock),None)
    if not record:
        raise Blocked("No immutable HF record for reproducibility")
    proof=folder/"reproducibility.json"
    previous=read(proof,{})
    if (previous.get("checkpoint_sha")==lock["weight_sha"] and previous.get("revision")==record["revision"]
        and previous.get("export_sha256")==record["sha256"] and "recomputed_metrics" in previous):
        return
    recomputed = {}
    with TemporaryDirectory() as cache:
        path=download(record,cache=cache)
        load_model(spec,lock["identity"],path,public=True,device="cpu")
        if spec["model_id"] in REPRO_MODELS:
            with TemporaryDirectory() as output:
                evaluate(spec,Path(output),root,path,lock,train,public=True,pulse=pulse)
                for method in METHODS:
                    expected={r["protocol"]:r for r in read(folder/f"{method}.json",[])}
                    observed={r["protocol"]:r for r in read(Path(output)/f"{method}.json",[])}
                    if set(expected)!=set(observed) or any(
                        abs(row[k]-expected[p][k])>.01 for p,row in observed.items() for k in ("rank1_pct","map_pct")):
                        raise Blocked("Anonymous E120 recomputation differs by more than 0.01 pp")
                    recomputed[method] = list(observed.values())
    put(proof,dict(checkpoint_sha=lock["weight_sha"],anonymous_download_verified=True,
                   strict_load_verified=True,all_protocols_recomputed=spec["model_id"] in REPRO_MODELS,
                   recomputed_metrics=recomputed, test_split_sha=lock["test_split_sha"],
                   verification_timestamp=now(),export_sha256=record["sha256"],revision=record["revision"]))
