"""Check the published inference weights against the official locked Plain result."""
import numpy as np
import torch

from ..artifacts import download
from ..datasets import test_manifest, train_manifest
from ..evaluation import distance, extract, score
from ..results import metrics_valid, remote_bundle
from ..settings import Blocked, inputs
from ..spec import ROOT, digest, put, read
from ..workspace import folder_for
from .runtime import locked_model


def run(spec,local,key,registry):
    from .operator import evaluation_identity,idle_gpu
    from ..train import device_writer
    from safetensors.torch import load_file
    import json

    row=registry.snapshot(include_v3=True)[1].get(key,{})
    lock=row.get("final_allowlist",{})
    run_id=row.get("run_id")
    if lock.get("epoch")!=120 or lock.get("evaluator_sha")!=evaluation_identity() or lock.get("run_id")!=run_id:
        raise Blocked("The evaluated E120 and original clean code checkout are required")
    original=folder_for(local,key,run_id)
    remote=remote_bundle(spec,lock)
    report=read(original/"plain.json") or json.loads(remote.get("plain.json",b"[]"))
    record=read(original/"hf.json") or json.loads(remote.get("hf.json",b"{}"))
    if not metrics_valid(report,spec,lock,"plain") or record.get("lock")!=lock:
        raise Blocked("Official Plain and its matching immutable HF weight are required")
    root,weight,steps=inputs(spec,local)
    training=train_manifest(spec,root,steps)
    test=test_manifest(spec,root,training)
    if training["sha256"]!=lock["identity"]["manifest_sha"] or test["sha256"]!=lock["test_split_sha"]:
        raise Blocked("Official data fingerprint differs")
    checkpoint=download(record)
    expected={row["protocol"]:row for row in report}
    sink=ROOT/".local"/"concat1536-reproduce"/key/run_id
    sink.mkdir(parents=True,exist_ok=True)
    idle_gpu()
    with device_writer(),torch.inference_mode():
        model,cfg,_,_=locked_model(spec,weight,training["identities"],"cuda",0)
        model.load_state_dict(load_file(str(checkpoint)),strict=True)
        model.eval()
        features,_=extract(model,cfg,root,test,sink/"features.npz",digest([lock,"anon-reproduce"]))
        rows={}
        for task,split in test["protocols"].items():
            q,g=split["query"],split["gallery"]
            x=q+g
            distances=distance(np.stack([features[r[0]] for r in x]),len(q),"plain")
            row=score(distances,np.asarray([r[1] for r in x]),np.asarray([r[2] for r in x]),len(q))
            if row["n_valid_query"]!=expected[task]["n_valid_query"] or any(
                    abs(row[m]-expected[task][m])>.01 for m in ("rank1_pct","map_pct")):
                raise Blocked(f"Published checkpoint does not reproduce {task}")
            rows[task]=row
    receipt=dict(checkpoint_sha=lock["weight_sha"],hf_sha=record["sha256"],revision=record["revision"],
        evaluator_sha=lock["evaluator_sha"],test_split_sha=lock["test_split_sha"],metrics=rows,feature_dim=1536)
    put(sink/"reproducibility.json",receipt)
    if original.is_dir() and read(original/"identity.json")==lock["identity"]:
        put(original/"reproducibility.json",receipt)
    print(sink/"reproducibility.json")
