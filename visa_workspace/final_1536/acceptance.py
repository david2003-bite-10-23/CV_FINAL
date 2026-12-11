"""Train-only E0 audit and isolated physical acceptance. Never claims or starts E120."""
from contextlib import nullcontext
from itertools import chain, islice
from types import SimpleNamespace
from uuid import uuid4
import gc
import traceback
from unittest.mock import patch

import torch
from fastreid.solver.build import build_lr_scheduler
from fastreid.utils.events import EventStorage
from ..artifacts import sample_input
from ..datasets import train_manifest
from ..model import build, routers
from ..settings import Blocked, inputs
from ..spec import ROOT, SPECS, digest, put, sha
from ..train import Trainer, device_writer, training_workers
from ..final_v3.model import tensor_hash
from ..final_v3.runtime import ac_parity, check_fixed, resume_probe, verify_optimizer
from .gates import REQUIRED, source_fingerprint
from .runtime import locked_model


def fresh(batch):
    return dict(batch,images=batch["images"].clone())


@torch.inference_mode()
def eval_checks(model,device):
    model.eval()
    raw=sample_input()
    h,f,l,v,domain,_=model.encode_local(fresh(raw))
    f_bn=model.f_head(f[:,:,None,None])
    l_bn=model.local_head(l[:,:,None,None])
    expected=torch.nn.functional.normalize(torch.cat((f_bn,l_bn),1),dim=1)
    actual=model(fresh(raw))
    if actual.shape!=(2,1536) or actual.dtype!=torch.float32 or not torch.isfinite(actual).all():
        raise Blocked("Inference output is not finite FP32 1536D")
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    b=model.backbone
    image=model.preprocess_image(fresh(raw))
    patches=b.base.patch_embed(image)
    # Exercise the original PV8 caller with the same guidance, views and patches.
    native_input=torch.cat((h[:,None],v[:,None],patches),1)
    synthetic_normalized=torch.cat(((h+v)[:,None],v[:,None],patches),1)
    cams=raw["camids"].to(model.device)
    with patch.object(b.base,"forward",return_value=native_input),patch.object(b.b1,"forward",return_value=synthetic_normalized):
        official=b(image,cams,domain)[1].flatten(1)
    direct=b.forward_visa_local(h[:,None],v[:,None],patches,patches,domain,image.dtype)[0][:,0]
    torch.testing.assert_close(official,direct,atol=4e-6,rtol=4e-6)
    model.train()
    return dict(shape=list(actual.shape),trace=len(model.forward_trace),post_bn_max_error=float((actual-expected).abs().max()),
                local_reference_max_error=float((official-direct).abs().max()),device=device,
                backends="native PV8 shared implementation")


def isolated_gradients(model,raw):
    ids=raw["targets"].tolist()
    keep=list(dict.fromkeys([0,next(i for i,p in enumerate(ids) if p!=ids[0]),
                              *[raw["viewids"].index(v) for v in sorted(set(raw["viewids"]))],*range(8)]))[:10]
    batch={k:v[keep] if torch.is_tensor(v) and v.ndim else [v[i] for i in keep]
           if isinstance(v,(list,tuple)) and len(v)==len(ids) else v for k,v in raw.items()}
    state={k:v.detach().clone() for k,v in model.named_buffers()}
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]),EventStorage(),torch.amp.autocast("cuda"):
        terms=model(fresh(batch))
        local=sum(terms[k] for k in ("Local_ID","Local_Triplet","Router_Balance"))
        global_term=terms["F_ID"]+terms["F_Triplet"]
    params={name:p for name,p in model.named_parameters() if p.requires_grad and
            any(part in name for part in ("local_head.weight","share_gcn.gcn_weights","share_router.gate.weight",
                                         "share_experts.","view_token_", "afm.last.weight","mapper."))}
    out={}
    try:
        for label,loss,retain in (("local",local,True),("global",global_term,False)):
            gradients=torch.autograd.grad(loss,tuple(params.values()),allow_unused=True,retain_graph=retain)
            out[label]={k:float(g.detach().float().norm()) if g is not None else 0.
                        for k,g in zip(params,gradients,strict=True)}
        for names in ("local_head.weight","share_gcn.gcn_weights","share_router.gate.weight","share_experts.","view_token_"):
            if not any(k.find(names)>=0 and 0<v<float("inf") for k,v in out["local"].items()):
                raise Blocked(f"Local-only gradient did not reach {names}")
        if not any("view_token_" in k and 0<v<float("inf") for k,v in out["global"].items()):
            raise Blocked("Global-only gradient did not traverse early View Tokens")
        if not any("afm." in k and 0<v<float("inf") for k,v in out["local"].items()):
            raise Blocked("Local-only gradient did not reach early AFM")
        if not any("mapper." in k and 0<v<float("inf") for k,v in out["global"].items()):
            raise Blocked("Global-only gradient did not reach the Cross Mapper")
        if any(any(s in k for s in ("local_head","share_gcn","share_router","share_experts")) and v
               for k,v in out["global"].items()):
            raise Blocked("Global-only loss touched a Local-only parameter")
    finally:
        with torch.no_grad():
            for key,value in state.items():
                model.get_buffer(key).copy_(value)
    return out


def physical_checks(spec,root,data,model,cfg,opt,origins,folder):
    train=SimpleNamespace(spec=spec,root=root,data=data)
    loader=Trainer.build_train_loader(train,cfg)
    model.init_banks(data["identities"],data["sha256"],f"smoke:{folder.name}")
    for bank in model.banks.values():
        bank.assert_empty()
    if model.banks and model.banks["H"].data["mean"].data_ptr()==model.banks["F"].data["mean"].data_ptr():
        raise Blocked("Alignment banks have shared writable storage")
    iterator=iter(loader)
    first=next(iterator)
    gradients=isolated_gradients(model,first)
    put(folder/"isolated_gradients.json",gradients)
    local_features=[]
    def capture_local(_,args):
        local_features.append(args[0].detach().float().cpu().clone())
    with model.local_head.register_forward_pre_hook(capture_local):
        ac_parity(model,first,opt,folder)
    if len(local_features)!=4:
        raise Blocked("AC parity did not exercise the Local head exactly once per forward")
    for start,atol,rtol in ((0,2e-5,2e-4),(2,1e-3,1e-2)):
        torch.testing.assert_close(local_features[start],local_features[start+1],atol=atol,rtol=rtol)
    put(folder/"local_ac_parity.json",dict(fp32_max_abs=float((local_features[0]-local_features[1]).abs().max()),
        amp_max_abs=float((local_features[2]-local_features[3]).abs().max())))
    schedule=build_lr_scheduler(cfg,opt,data["steps_per_epoch"])
    scaler=torch.amp.GradScaler("cuda")
    updates,records=0,[]
    router_counts={name:torch.zeros(8,dtype=torch.long) for name in routers(model.backbone)}
    def trace_router(_,__,out,name):
        router_counts[name]+=torch.bincount(out[1].detach().cpu().flatten(),minlength=8)
    hooks=[router.register_forward_hook(lambda m,a,o,k=name:trace_router(m,a,o,k))
           for name,router in routers(model.backbone).items()]
    applied=[]
    loss_keys={"H_ID","H_Triplet","V_CE","Local_ID","Local_Triplet","Router_Balance",
               "GRL_CE","F_ID","F_Triplet","H_Intra","F_Inter"}
    coverage=set()
    parameter_names=[name for name in ("heads.weight","f_head.weight","local_head.weight",
                    "backbone.base.view_token_sky","backbone.base.view_token_ground","backbone.share_gcn.gcn_weights",
                    "view_adv_head.0.weight","afm.last.weight") if name in origins and origins[name]["requires_grad"]]
    before={name:tensor_hash(model.get_parameter(name)) for name in parameter_names}
    torch.cuda.reset_peak_memory_stats()
    try:
        with opt.register_step_post_hook(lambda *_:applied.append(True)),EventStorage() as storage:
            for i,batch in enumerate(islice(chain((first,),iterator),48),1):
                storage.iter=i-1
                if len(batch["images"])!=spec["batch"]:
                    raise Blocked("Physical batch differs from registered matrix")
                opt.zero_grad(set_to_none=True)
                bn_before={n:int(b) for n,b in model.named_buffers() if n.endswith("num_batches_tracked")}
                with torch.amp.autocast("cuda"):
                    loss=model(batch)
                    total=sum(loss.values())
                if set(loss)!=loss_keys or not torch.isfinite(total):
                    raise Blocked("Unexpected loss keys or nonfinite physical loss")
                routed={k:counts.clone() for k,counts in router_counts.items()}
                scaler.scale(total).backward()
                scaler.unscale_(opt)
                if any(b.successful_step!=updates for b in model.banks.values()):
                    raise Blocked("Checkpoint recomputation changed bank state")
                if any(not torch.equal(routed[k],v) for k,v in router_counts.items()):
                    raise Blocked("Checkpoint recomputation repeated router dispatch accounting")
                for name,before_steps in bn_before.items():
                    increment=int(model.get_buffer(name))-before_steps
                    expected=int(name.startswith(("heads.","f_head.","local_head.")))
                    if increment!=expected:
                        raise Blocked(f"Unexpected BN buffer updates at {name}: {increment}")
                if set(model.ac_trace)!=set(range(1,13)) or len(model.ac_trace)<=12 or not all(
                        row["checkpoint"] for row in model.forward_trace):
                    raise Blocked("Physical forward did not checkpoint all 12 encoder blocks")
                scaler.step(opt)
                scaler.update()
                success=len(applied)>updates
                if success:
                    updates+=1
                    model.commit_banks(True)
                    if "warmup_sched" in schedule:
                        schedule["warmup_sched"].step()
                    coverage.update(k for k in ("H_Intra","F_Inter") if k in loss and float(loss[k].detach())!=0.)
                check_fixed(model,origins)
                records.append(dict(batch=i,updates=updates,scale=scaler.get_scale(),counts=model.bank_counts,
                                    losses={k:float(v.detach()) for k,v in loss.items()}))
                print(f"{spec['id']} | physical batch {i} | optimizer updates {updates}",flush=True)
                if updates>=5 and len(coverage)==2 and i%2==0:
                    break
    finally:
        for hook in hooks:
            hook.remove()
        put(folder/"physical_steps.json",records)
    if updates<5 or len(coverage)!=2:
        raise Blocked("Five real updates and both alignment loss paths were not demonstrated")
    changed={k:tensor_hash(model.get_parameter(k))!=value for k,value in before.items()}
    if not all(changed.values()) or any(not torch.count_nonzero(v) for v in router_counts.values()):
        raise Blocked("A required task tensor or router path did not update")
    put(folder/"bank_and_route_audit.json",dict(banks={k:v.diagnostics(spec["steps_per_epoch"]) for k,v in model.banks.items()},
        selected={k:v.tolist() for k,v in router_counts.items()},changed=changed,alignment_losses=sorted(coverage)))
    reserved=torch.cuda.max_memory_reserved()
    allocated=torch.cuda.max_memory_allocated()
    resume_probe(train,loader,iterator,model,cfg,opt,schedule,scaler,i,folder)
    return dict(updates=updates,peak_allocated=allocated,peak_reserved=reserved,
                gpu=torch.cuda.get_device_name(),batches=i)


def run(specs,local,physical):
    from .operator import idle_gpu
    torch.set_num_threads(3)
    prepared,common,donors={}, {}, {}
    failed=False
    for spec in specs:
        key,ds=spec["id"],spec["dataset"]
        folder=ROOT/".local/concat1536-audit"/key/uuid4().hex[:12]
        folder.mkdir(parents=True)
        info=dict(schema="concat1536-acceptance-v1",status="BLOCKED",ac=True,amp=True,split="official_train",
                  batch=spec["batch"],spec_sha=digest(spec),source_sha=source_fingerprint(),stage="smoke" if physical else "audit")
        try:
            if physical:
                idle_gpu()
            with device_writer() if physical else nullcontext():
                if ds not in prepared:
                    root,weight,steps=inputs(spec,local)
                    prepared[ds]=(root,weight,train_manifest(spec,root,steps))
                root,weight,data=prepared[ds]
                info.update(init_sha256=sha(weight),train_manifest_sha256=data["sha256"],steps=data["steps_per_epoch"])
                device="cuda" if physical else "cpu"
                model,cfg,origins,encoder=locked_model(spec,weight,data["identities"],device,training_workers(spec,local))
                opt,wrapper,groups=verify_optimizer(model,cfg,spec,origins)
                e0={n:item["sha256"] for n,item in origins.items()}
                # Every overlapping initialized parameter must be identical, independent of ablation topology.
                previous=common.setdefault(ds,{})
                if any(previous[n]!=value for n,value in e0.items() if n in previous):
                    raise Blocked("Shared E0 tensors differ across repeated audits of the same dataset")
                previous.update(e0)
                patch_embed=model.backbone.base.patch_embed
                if (patch_embed.num_y,patch_embed.num_x)!=(21,10 if ds=="CARGO" else 12):
                    raise Blocked("Dataset-specific positional grid differs")
                if ds not in donors:
                    from fastreid.utils.env import seed_all_rng
                    donor_spec=SPECS[f"{key[0]}-F-PV8"]
                    donor_cfg=cfg.clone()
                    donor_cfg.defrost()
                    donor_cfg.MODEL.DEVICE="cpu"
                    seed_all_rng(0)
                    donor=build(donor_spec,donor_cfg)
                    local_names={n for n in e0 if n.startswith("local_head.") or n.startswith("backbone.") and
                                 not n.startswith(("backbone.base.","backbone.b1."))}
                    native=dict(donor.named_parameters())
                    donors[ds]={n:tensor_hash(native[n.replace("local_head.","local_heads.")]) for n in local_names}
                    del donor
                if any(e0[n]!=value for n,value in donors[ds].items()):
                    raise Blocked("Local E0 differs from the original dataset PV8")
                portable=cfg.clone()
                portable.defrost()
                portable.MODEL.BACKBONE.PRETRAIN_PATH="@initialization/E240"
                (folder/"resolved.yaml").write_text(portable.dump(),encoding="utf-8")
                put(folder/"parameter_origin_manifest.json",origins)
                put(folder/"optimizer_groups.json",groups)
                put(folder/"e0_tensors.json",e0)
                put(folder/"frozen_parameters.json",{n:e0[n] for n in model.frozen_encoder})
                check_fixed(model,origins)
                info.update(pinned_count=len(model.frozen_encoder),encoder_e0_sha=digest({n:e0[n] for n in encoder}),
                    local_e0_sha=digest(donors[ds]),resolved_config_sha=sha(folder/"resolved.yaml"))
                info["inference"]=eval_checks(model,device)
                if physical:
                    info.update(physical_checks(spec,root,data,model,cfg,opt,origins,folder))
                    info.update(status="PASS",gates=dict.fromkeys(sorted(REQUIRED),"PASS"))
                else:
                    info.update(status="CPU_AUDIT_PASS")
                del model,opt,wrapper
        except Exception as exc:
            failed=True
            info.update(error=f"{type(exc).__name__}: {exc}")
            (folder/"traceback.txt").write_text(traceback.format_exc(),encoding="utf-8")
        put(folder/"receipt.json",info)
        print(f"{key} | {info['status']} | {info.get('error','')} | {folder}",flush=True)
        gc.collect()
        if physical and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    return int(failed)
