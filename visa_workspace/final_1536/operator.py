"""Formal 1536D list, acceptance, claim, train, resume, Plain and publication."""
import argparse
from pathlib import Path
import subprocess
import os

import numpy as np
import torch
import yaml

from ..datasets import test_manifest
from ..evaluation import checkpoint_proof, device_info, distance, evaluator_sha, extract, score
from ..final_v3.operator import approved_spec, private_examples
from ..registry import Registry, initial, now, process, target
from ..run_identity import machine_id
from ..settings import Blocked, inputs
from ..spec import CONCAT_SPECS, ROOT, digest, put, sha
from .gates import POLICY, require_ready, source_fingerprint
from .runtime import locked_model


def evaluation_identity():
    return digest([evaluator_sha(),source_fingerprint(),"1536d-native-post-bn-plain"])


def approved_release(registry,spec):
    remote=process(ROOT,"ls-remote",registry.url,"refs/heads/main").stdout.split()[0]
    process(ROOT,"fetch","--no-tags","origin",remote)
    approved_spec(registry,spec)
    head=process(ROOT,"rev-parse","HEAD").stdout.strip()
    if process(ROOT,"merge-base","--is-ancestor",head,remote,check=False).returncode:
        raise Blocked("Use a clean checkout of the team release, reachable from main")
    if process(ROOT,"status","--porcelain").stdout.strip():
        raise Blocked("Use a clean checkout of the team release")
    for name in (str(POLICY.as_posix()),f"registry/concat1536/receipts/{spec['id']}.json"):
        expected=(ROOT/name).read_text(encoding="utf-8").replace("\r\n","\n")
        if process(ROOT,"show",f"{remote}:{name}").stdout!=expected:
            raise Blocked("Local acceptance policy or receipt differs from team main")


def idle_gpu():
    from ..train import require_cuda
    require_cuda()
    result=subprocess.run(["nvidia-smi","--query-compute-apps=pid,process_name","--format=csv,noheader"],
                          capture_output=True,text=True,check=True)
    for row in result.stdout.splitlines():
        pid,sep,command=row.partition(",")
        if sep and pid.strip()!=str(os.getpid()) and "python" in command.casefold():
            raise Blocked(f"An existing CUDA Python job is active (PID {pid.strip()})")


def native_plain(spec, folder, local, registry, owner, row):
    from ..train import device_writer, training_workers

    path,lock,train=checkpoint_proof(folder,spec,row["run_id"])
    report=folder/"plain.json"
    if report.is_file():
        raise Blocked("Preserving the already committed Plain evaluation")
    idle_gpu()
    root,initialization,_=inputs(spec,local)
    test=test_manifest(spec,root,train)
    lock.update(methods=["plain"],evaluator_sha=evaluation_identity(),test_split_sha=test["sha256"])
    registry.owned_update(spec["id"],owner,row["lease_id"],phase="evaluating_plain",current_epoch=120,final_allowlist=lock)
    with device_writer(),torch.inference_mode():
        model,cfg,_,_=locked_model(spec,initialization,lock["identity"]["num_classes"],"cuda",training_workers(spec,local))
        payload=torch.load(path,weights_only=True,map_location="cpu",mmap=True)
        model.load_state_dict(payload["model"],strict=True)
        del payload
        model.eval()
        features,seconds=extract(model,cfg,root,test,folder/"v3_features.npz",digest(lock))
        results,visual=[],{}
        for protocol,split in test["protocols"].items():
            q,g=split["query"],split["gallery"]
            rows=q+g
            vectors=np.stack([features[r[0]] for r in rows])
            if vectors.shape[1]!=1536 or vectors.dtype!=np.float32:
                raise Blocked("Official extractor did not produce FP32 1536D vectors")
            dist=distance(vectors,len(q),"plain")
            metrics=score(dist,np.asarray([r[1] for r in rows]),np.asarray([r[2] for r in rows]),len(q))
            if metrics["n_valid_query"]!=split["valid_queries"]:
                raise Blocked("Official valid query count differs")
            results.append(dict(metrics,dataset=spec["dataset"],experiment_id=spec["id"],model_id=spec["model_id"],
                protocol=protocol,postproc="plain",run_id=lock["run_id"],epoch=120,seed=spec["seed"],
                group_ids=[spec["group"]],source_kind="official",split="official_test",verification_level="raw",
                n_query=len(q),n_gallery=len(g),split_sha=test["sha256"],checkpoint_sha=lock["weight_sha"],
                evaluator_sha=lock["evaluator_sha"],code_sha=lock["identity"]["code_sha"],
                resolved_config_sha=lock["identity"]["resolved_config_sha"],global_step=lock["step"],
                hardware_id=digest(device_info()),timestamp=now(),extraction_seconds=seconds,
                readout=spec["readout"],feature_dim=1536))
            print(f"{protocol} | R1 {metrics['rank1_pct']:.4f} | mAP {metrics['map_pct']:.4f}",flush=True)
            visual[protocol]=private_examples(root,folder,protocol,q,g,dist,test["sha256"])
        put(folder/"v3_private_visualization.json",dict(split_sha=test["sha256"],checkpoint=lock["weight_sha"],protocols=visual))
        put(folder/"visualization_receipt.json",dict(split_sha=test["sha256"],checkpoint=lock["weight_sha"],
            protocols={k:{"success":sum(x["hit"] for x in items),"failure":sum(not x["hit"] for x in items),
                          "image_sha256":[sha(folder/"private/plain-retrieval"/x["file"]) for x in items]}
                       for k,items in visual.items()}))
        put(report,results)


def main(argv=None):
    opt=argparse.ArgumentParser(description=__doc__)
    opt.add_argument("stage",choices=("list","audit","smoke","claim","train","resume","plain","upload","sync","reproduce","verify","finalize"))
    opt.add_argument("--id",choices=sorted(CONCAT_SPECS))
    opt.add_argument("--dataset",choices=("CARGO","LAGPeR"))
    opt.add_argument("--settings",type=Path,default=Path("local.yaml"))
    args=opt.parse_args(argv)
    try:
        candidates=[s for k,s in CONCAT_SPECS.items() if (not args.id or k==args.id)
                    and (not args.dataset or s["dataset"]==args.dataset)]
        if args.stage=="list":
            states={}
            if args.settings.is_file():
                local=yaml.safe_load(args.settings.read_text(encoding="utf-8"))
                states=Registry(target(local)[0]).snapshot(include_v3=True)[1]
            for spec in candidates:
                key=spec["id"]
                try:
                    require_ready(spec)
                    state=states.get(key,{})
                    status=state.get("status","AVAILABLE")
                except Blocked:
                    state=states.get(key,{})
                    status="BLOCKED"
                print(f"{key} | {status} | owner {state.get('owner') or '—'} | {spec['batch']} batch | 1536D")
            return 0
        local=yaml.safe_load(args.settings.read_text(encoding="utf-8"))
        if args.stage in ("audit","smoke"):
            from .acceptance import run
            return run(candidates,local,physical=args.stage=="smoke")
        if not args.id or args.dataset:
            opt.error("provide one --id")
        spec=CONCAT_SPECS[args.id]
        url,owner=target(local)
        registry=Registry(url)
        if args.stage=="reproduce":
            from .reproduce import run
            run(spec,local,args.id,registry)
            return 0
        require_ready(spec)
        approved_release(registry,spec)
        if args.stage=="claim":
            from ..datasets import train_manifest
            root,_,steps=inputs(spec,local)
            train_manifest(spec,root,steps)
            registry.update(args.id,lambda old: initial(spec) if old is None else old,
                            lambda actual,expected: actual==expected,create=True)
            row=registry.claim(args.id,owner)
            print(f"Claim confirmed | {args.id} | {owner} | {row['run_id']}")
            return 0
        row=registry.snapshot(include_v3=True)[1].get(args.id,{})
        if row.get("owner")!=owner or row.get("status")!="RUNNING" or not row.get("lease_id"):
            raise Blocked("A matching owned 1536D lease is required")
        if row.get("phase") in ("blocked","paused"):
            raise Blocked("Recover the owned lease before an execution stage")
        if args.stage in ("upload","sync"):
            from ..final_v3 import publish
            session=publish.V3Session(local,args.id)
            (publish.upload if args.stage=="upload" else publish.sync)(session)
            return 0
        from ..workspace import folder_for
        folder=folder_for(local,args.id,row["run_id"])
        if args.stage in ("verify","finalize"):
            from .verify import verify
            return verify(spec,folder,local,registry,owner,row,finalize=args.stage=="finalize")
        if args.stage=="plain":
            native_plain(spec,folder,local,registry,owner,row)
            return 0
        available=list(folder.glob("E[0-9][0-9][0-9].pth"))
        if bool(available)!=(args.stage=="resume"):
            raise Blocked("Use explicit resume only with the original run's checkpoint")
        if (folder/"E120.pth").is_file():
            raise Blocked("E120 already sealed; only Plain/publication applies")
        head=process(ROOT,"rev-parse","HEAD").stdout.strip()
        if row.get("training_head",head)!=head:
            raise Blocked(f"Resume in the original pinned checkout {row['training_head']}")
        machine=machine_id()
        if row.get("training_machine",machine)!=machine:
            raise Blocked("Original checkpoint machine differs")
        idle_gpu()
        registry.owned_update(args.id,owner,row["lease_id"],phase="preflight",training_head=head,training_machine=machine)

        def pulse(epoch,phase):
            registry.owned_update(args.id,owner,row["lease_id"],phase=phase,current_epoch=epoch,training_started=True)

        from ..console import TrainingConsole, PREFIX, timestamp
        from ..train import execute
        import json
        console=TrainingConsole()
        try:
            execute(spec,local,folder,heartbeat=pulse,training_head=head,run_id=row["run_id"],
                    progress=lambda kind,**fields:console.handle(PREFIX+json.dumps(
                        dict(kind=kind,timestamp=timestamp(),**fields),ensure_ascii=False)))
        finally:
            console.finish()
        return 0
    except (Blocked,RuntimeError,OSError,ValueError,subprocess.SubprocessError) as exc:
        print(f"BLOCKED | {exc}",flush=True)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
