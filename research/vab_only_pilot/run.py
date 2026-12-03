"""Preflight and isolated smoke for VAB Only E20."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

WORKSPACE = Path(__file__).resolve().parents[2]
SOURCE = WORKSPACE / ".local/vab-only-pilot-source"
OUT = WORKSPACE / ".local/vab-only-pilot"
BASE = "a477b54efb50a80d7a6927398c506cda7c8da2a9"
SPLIT_SOURCE = "70425b607d759197c8f8f115c16f00a2e7a5337b"
PILOT = WORKSPACE / ".local/hf-pilot-baselines/056b23e9591158dbe3b7d727130b43efe5c36916/personvit_experts4"
SPLIT = WORKSPACE / "history/local/C-P-E7/shared/split_manifest.json"
WEIGHT_SHA = "1a658afe7cb2f7aae676b9d84a15c960e57b5ef9459e4ea677b38ae7e6708a35"
INIT_SHA = "4f562d20a555d61e4677d940b8b49785c952226646a1a25d72595b4ddcd87a12"
TEACHER_SHA = "162c5a4da79fa1db85302be4049a4a172d7ec8d0f49209f3d3bbc150b0a547c7"
SPLIT_SHA = "7a23f70a7c00ad0c405fe31749fb258153ed6ffbbc3193f645a302689ce67822"
PROTOCOLS = {"ALL":"CARGO_VAL", "AG":"CARGO_VAL_AG", "GG":"CARGO_VAL_GG", "AA":"CARGO_VAL_AA"}
KEPT = {"loss_cls_id", "loss_triplet_id", "loss_cls_view", "loss_oreg"}
REMOVED = {"loss_cls_local", "loss_triplet_local", "load_balance_loss"}
BLOCKER = ("The historical E20 archive does not contain the ordered train/validation image manifest "
           "or a recorded hash of cargo_val.py at training time. The later source and AA query log "
           "corroborate the candidate split, but do not prove it was the exact historical split.")


def git(*args):
    return subprocess.check_output(["git","-C",str(SOURCE),*args])


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    from tempfile import NamedTemporaryFile
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode="w",dir=path.parent,encoding="utf-8",delete=False) as stream:
        temp = Path(stream.name)
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def assets():
    import yaml
    local = yaml.safe_load((WORKSPACE/"local.yaml").read_text(encoding="utf-8"))
    dataset = Path(local["datasets"]["CARGO"]["root"]).resolve(strict=True)
    teacher = Path(local["initialization"]["E240"]["original"]["path"])
    init = Path(local["initialization"]["E240"]["CARGO"]["path"])
    manifest = read(PILOT/"manifest.json")
    evidence = {r["path"]:r["sha256"] for r in manifest["evidence"]}
    evidence_files = ("config.yaml","source_changes.patch","source_commit.txt","source_status.txt",
                      "metrics.json","train.stdout.log")
    for file in evidence_files:
        require(sha(PILOT/file)==evidence[file],f"Historical evidence hash differs: {file}")
    weight = PILOT/"model.safetensors"
    require(sha(weight)==manifest["safetensors"]["sha256"]==WEIGHT_SHA,"Wrong E20 weights")
    require(sha(init)==INIT_SHA and sha(teacher)==TEACHER_SHA,"Wrong PersonViT initialization")
    require((manifest["completed_epochs"],manifest["completed_iterations"],
             manifest["final_eval_from_log"]["CARGO_VAL"])==(20,3620,{"rank1_pct":94.0,"map_pct":87.88}),
            "Wrong historical control")
    require(git("rev-parse","HEAD").decode().strip()==BASE==(PILOT/"source_commit.txt").read_text().strip(),
            "Wrong historical source revision")
    git("apply","--reverse","--check",str(PILOT/"source_changes.patch"))
    source_files = read(Path(__file__).with_name("historical_files.json"))
    for rel, checksum in source_files.items():
        require(sha(SOURCE/rel)==checksum,f"Historical implementation changed: {rel}")
    config = yaml.safe_load((PILOT/"config.yaml").read_text(encoding="utf-8"))
    b, s = config["MODEL"]["BACKBONE"], config["SOLVER"]
    require((b["EXPERTS"],b["TOP_K"],config["SEED"],s["IMS_PER_BATCH"],s["MAX_EPOCH"],
             config["DATALOADER"]["NUM_WORKERS"],config["DATALOADER"]["NUM_INSTANCE"])==(4,2,0,256,20,8,4),
            "Historical configuration is not the requested Pilot")
    require(config["DATASETS"]["NAMES"]==["CARGO_VAL"] or config["DATASETS"]["NAMES"]=="('CARGO_VAL',)",
            "Training source is not the historical validation Pilot")
    return dataset, init, teacher, weight, manifest, evidence


def candidate_split(root):
    from fastreid.data.datasets.cargo_val import CARGO_VAL, CARGO_VAL_AG, CARGO_VAL_GG, CARGO_VAL_AA, _parse
    specs = dict(zip(PROTOCOLS,(CARGO_VAL,CARGO_VAL_AG,CARGO_VAL_GG,CARGO_VAL_AA),strict=True))
    manifest = read(SPLIT)
    claimed = manifest.pop("sha256")
    require(digest(manifest)==claimed==SPLIT_SHA,"Candidate split fingerprint differs")
    ds = CARGO_VAL(root=str(root.parent))
    def parsed(rows):
        return [[Path(item[0]).relative_to(root).as_posix(),*_parse(item[0])] for item in rows]
    for name in ("train","query","gallery"):
        require(parsed(getattr(ds,name))==manifest[name],f"Candidate ordered {name} differs")
    train, held = manifest["train"],manifest["query"]+manifest["gallery"]
    require(not ({row[0] for row in train}&{row[0] for row in held}
                 or {row[1] for row in train}&{row[1] for row in held}),"Split overlap")
    stats = {}
    for protocol, cls in specs.items():
        data = object.__new__(cls)
        query = data._items([row[0] for row in ds.query],is_train=False,view=data.query_view)
        gallery = data._items([row[0] for row in ds.gallery],is_train=False,view=data.gallery_view)
        rows = manifest["protocols"][protocol]
        for key, items in (("query",query),("gallery",gallery)):
            observed = [row+[item[2]] for row,item in zip(parsed(items),items,strict=True)]
            require(observed==rows[key],f"Candidate {protocol} {key} differs")
        g = {}
        for _,pid,cam,_ in gallery:
            g.setdefault(pid,set()).add(cam)
        valid = [Path(path).name for path,pid,cam,_ in query if g.get(pid,set())-{cam}]
        stats[protocol] = [len(query),len(gallery),len(valid)]
        if protocol=="AA":
            archived = json.loads(git("show","768b863:results/val/per_query_personvit_experts4.json"))["CARGO_VAL_AA"]
            require([r["path"] for r in archived]==valid,"Historical AA valid query order differs")
    return manifest,stats


def native_cfg(init, pretrain):
    from fastreid.config import get_cfg
    cfg = get_cfg()
    cfg.merge_from_file(str(PILOT/"config.yaml"))
    cfg.MODEL.DEVICE="cpu"
    cfg.MODEL.HEADS.NUM_CLASSES=2250
    cfg.MODEL.BACKBONE.PRETRAIN=pretrain
    cfg.MODEL.BACKBONE.PRETRAIN_PATH=str(init) if pretrain else ""
    cfg.freeze()
    return cfg


def cpu_graph_for_smoke():
    import ast
    from unittest.mock import patch
    from model import backbone, historical_method

    def device_only(body):
        for stmt in ast.walk(ast.Module(body=body,type_ignores=[])):
            if isinstance(stmt,ast.keyword) and stmt.arg=="device" and ast.unparse(stmt.value)=="'cuda'":
                stmt.value=ast.parse("feat.device",mode="eval").body
        return body

    graph = backbone.GraphConvolution
    method=historical_method(graph.forward,device_only,"cpu_smoke_graph")
    return patch.object(graph,"forward",method)


def smoke(root, init, weight, manifest, device):
    import torch
    import warnings
    warnings.filterwarnings("ignore",message="TypedStorage is deprecated.*",category=UserWarning)
    from safetensors.torch import load_file
    from fastreid.data.data_utils import read_image
    from fastreid.data.transforms import build_transforms
    from fastreid.modeling import build_model
    from fastreid.solver.build import build_optimizer
    from fastreid.utils.env import seed_all_rng
    from fastreid.utils.events import EventStorage
    from model import VABOnly, old_g02

    cfg=native_cfg(init,True)
    seed_all_rng(cfg.SEED)
    fresh=build_model(cfg)
    native_rng=torch.get_rng_state()
    reduced=VABOnly(cfg,fresh)
    torch.set_rng_state(native_rng)
    match=all(torch.equal(value,fresh.state_dict()[name]) for name,value in reduced.state_dict().items())
    require(match,"Shared initialization is not identical to the reconstructed native initialization")
    init_hash=hashlib.sha256()
    for name,value in sorted(reduced.state_dict().items()):
        init_hash.update(name.encode()+b"\0")
        init_hash.update(value.detach().cpu().contiguous().numpy().tobytes())
    require(set(dict(reduced.backbone.named_children()))=={"base","b1"} and not hasattr(reduced,"local_heads"),
            "Reduced model contains a local branch")
    ref_counts = dict(full=sum(p.numel() for p in fresh.parameters()),
                      vab=sum(p.numel() for p in reduced.parameters()),
                      deployment=sum(p.numel() for p in reduced.backbone.parameters()))
    fresh, reduced = fresh.to(device), reduced.to(device)
    options={}
    for model,name in ((fresh,"native"),(reduced,"vab")):
        opt, groups = build_optimizer(cfg,model)
        parameters={id(p):n for n,p in model.named_parameters()}
        options[name] = {parameters[id(p)]:{"lr":g["lr"],"wd":g["weight_decay"]}
                         for g in groups.original() for p in g["params"]}
    require(all(options["native"][k]==v for k,v in options["vab"].items()),"Shared optimizer policy differs")
    for view in ("sky","ground"):
        require(options["vab"][f"backbone.base.view_token_{view}"]["lr"]==.0016,"Historical View Token LR differs")
    # Deterministic smoke inputs from two train identities present in both views.
    train = {}
    for path,pid,cam,view in manifest["train"]:
        train.setdefault(pid,{}).setdefault(view,(path,pid,cam,view))
    ids = [pid for pid,rows in train.items() if len(rows)==2][:2]
    rows = [train[pid][view] for pid in ids for view in ("Aerial","Ground")]
    transform=build_transforms(cfg,is_train=False)
    sample=dict(images=torch.stack([transform(read_image(str(root/path))) for path,*_ in rows]).to(device),
                targets=torch.tensor([0,0,1,1],device=device),camids=torch.tensor([r[2]-1 for r in rows],device=device),
                viewids=[r[3] for r in rows])
    copy_batch=lambda:dict(sample,images=sample["images"].clone(),targets=sample["targets"].clone())
    rng=torch.get_rng_state()
    gpu_rng=torch.cuda.get_rng_state() if device=="cuda" else None
    with EventStorage():
        native=fresh(copy_batch())
        torch.set_rng_state(rng)
        if gpu_rng is not None:
            torch.cuda.set_rng_state(gpu_rng)
        candidate=reduced(copy_batch())
    require(set(native)==KEPT|REMOVED and set(candidate)==KEPT,"Loss paths differ")
    torch.testing.assert_close(native["loss_cls_id"],candidate["loss_cls_id"],atol=1e-5,rtol=1e-5)
    for name in KEPT:
        torch.testing.assert_close(native[name],candidate[name],atol=1e-5,rtol=1e-5)

    grad_names = ("backbone.base.view_token_sky","backbone.base.view_token_ground","backbone.b1.0.attn.qkv.weight")
    expected_params = dict(fresh.named_parameters())
    observed={}
    for label,names in (("shared",KEPT),("local",REMOVED-{"load_balance_loss"}),("load_balance",{"load_balance_loss"})):
        grads=torch.autograd.grad(sum(native[key] for key in sorted(names)),[expected_params[k] for k in grad_names],
                                  retain_graph=label!="load_balance",allow_unused=True)
        observed[label]={key:None if grad is None else float(grad.detach().float().norm().item())
                         for key,grad in zip(grad_names,grads,strict=True)}
        require(all(value is None or math.isfinite(value) for value in observed[label].values()),"Nonfinite gradient")
    for key, value in reduced.heads.bottleneck.state_dict().items():
        torch.testing.assert_close(value, fresh.heads.bottleneck.state_dict()[key],rtol=1e-5,atol=1e-6)
    require(int(reduced.heads.bottleneck[0].num_batches_tracked)==2,"Native Global BN should update twice")
    reduced_optimizer,_=build_optimizer(cfg,reduced)
    sum(candidate[key] for key in sorted(KEPT)).backward()
    reduced_params=dict(reduced.named_parameters())
    for key in (*grad_names,"heads.weight","view_heads.weight"):
        grad=reduced_params[key].grad
        require(grad is not None and bool(torch.isfinite(grad).all()),f"Missing or invalid gradient: {key}")
    reduced_optimizer.step()
    del native, candidate, expected_params, fresh

    # Full baseline is built and loaded separately, after the initialization check.
    old=build_model(native_cfg(init,False))
    old.load_state_dict(load_file(str(weight)),strict=True)
    old.eval().requires_grad_(False).to(device)
    reduced.eval()
    captured=[]
    def forbidden(*_):
        raise ValueError("A training head or local module ran during G02 extraction")
    with torch.inference_mode(), ExitStack() as stack:
        stack.callback(old.heads.register_forward_pre_hook(lambda _,args: captured.append(args[0].flatten(1))).remove)
        old(copy_batch())
    require(len(captured)==1,"Native global training head input hook is ambiguous")
    with torch.inference_mode(), ExitStack() as stack:
        for mod in (old.heads,old.local_heads,old.view_heads,old.backbone.share_router,
                    old.backbone.share_gcn,reduced.heads,reduced.view_heads):
            stack.callback(mod.register_forward_pre_hook(forbidden).remove)
        raw=old_g02(old,copy_batch())
        vab=reduced(copy_batch())
    torch.testing.assert_close(raw,captured[0],rtol=1e-6,atol=1e-6)
    for values in (raw,vab):
        require(values.shape==(4,768) and bool(torch.isfinite(values).all())
                and bool((values.norm(dim=1)>0).all()),"Invalid raw G02")
    return dict(status="PASSED",device=device,reconstructed_initialization_sha=init_hash.hexdigest(),
                parameter_counts=ref_counts,common_optimizer_groups=options["vab"],
                removed_optimizer_parameters=sorted(options["native"].keys()-options["vab"].keys()),
                gradients=observed,losses_preserved=sorted(KEPT),losses_removed=sorted(REMOVED),
                global_bn_train_updates=2,max_abs_native_g02=float((raw-captured[0]).abs().max()),
                min_native_g02_cosine=float(torch.nn.functional.cosine_similarity(raw,captured[0]).min()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--status",action="store_true")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--run-id",default="pv4-vab20")
    parser.add_argument("--accept-candidate-split",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--phase",choices=("all","baseline","train","evaluate"),default="all")
    args=parser.parse_args()
    if not args.run_id or not all(c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.run_id):
        parser.error("Use an alphanumeric run ID")
    folder=OUT/(args.run_id+"-smoke" if args.smoke else args.run_id)
    state=folder/"progress.json"
    if args.status:
        print(state.read_text(encoding="utf-8") if state.is_file() else json.dumps({"status":"PENDING"}))
        return 0
    sys.path[:0] = [str(SOURCE),str(WORKSPACE/"research/sgps_offline"),str(WORKSPACE)]
    try:
        root, init, teacher, weight, historical, evidence=assets()
        manifest, protocols=candidate_split(root)
        provenance=dict(dataset=str(root),split=dict(path=str(SPLIT),semantic_sha=SPLIT_SHA,file_sha=sha(SPLIT)),
                        checkpoint=dict(path=str(weight),sha256=WEIGHT_SHA,facts=historical["final_eval_from_log"]),
                        initialization=dict(converted=str(init),converted_sha256=INIT_SHA,
                                            teacher=str(teacher),teacher_sha256=TEACHER_SHA),
                        source=dict(commit=BASE,patch=evidence["source_changes.patch"],candidate_parser_commit=SPLIT_SOURCE),
                        config_sha=evidence["config.yaml"],candidate_protocols=protocols)
        save(folder/"provenance.json",provenance)
        if args.smoke:
            import torch
            torch.set_num_threads(2)
            with ExitStack() as stack:
                if args.device=="cpu":
                    stack.enter_context(cpu_graph_for_smoke())
                result=smoke(root,init,weight,manifest,args.device)
            save(folder/"smoke.json",result)
            save(folder/"config_diff.json",dict(backbone="base + b1",removed=["ETGM","DLFM","local_heads"],
                 removed_losses=sorted(REMOVED),same_train_losses=sorted(KEPT),same_optimizer_for_shared=True,
                 head="native Global and View BNNecks; G02 retrieval bypasses both",
                 native_config_sha=evidence["config.yaml"]))
            save(state,dict(status="SMOKE_PASSED",formal_status="BLOCKED",reason=BLOCKER))
            print(f"SMOKE PASSED | {folder}")
            return 0
        if not args.accept_candidate_split:
            save(state,dict(status="BLOCKED",reason=BLOCKER,protocols=protocols))
            print("BLOCKED | Use --accept-candidate-split only for the approved candidate comparison.")
            return 2
        from sgps_ablation_storage import writer
        from pipeline import run_pipeline, TAG
        import torch
        # SGPS imports add their workspace to sys.path; workers must resolve
        # FastReID from the historical source tree when they spawn on Windows.
        sys.path.remove(str(SOURCE))
        sys.path.insert(0,str(SOURCE))

        fingerprint=digest([provenance, TAG, str(torch.__version__), str(torch.version.cuda),
                            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no-cuda",
                            {path.name:sha(path) for path in Path(__file__).parent.glob("*.py")},
                            {name:sha(WORKSPACE/"research/sgps_offline"/name)
                             for name in ("sgps_ablation_storage.py","report.py")}])
        with writer(folder,print):
            lockfile=folder/"run_lock.json"
            if lockfile.exists() and read(lockfile)["fingerprint"]!=fingerprint:
                raise ValueError("Run fingerprint changed; preserve it and use a different run ID")
            if args.preflight:
                if not lockfile.exists():
                    save(state,dict(status="READY",split=TAG,protocols=protocols,historical_limitation=BLOCKER))
                print(f"READY | {TAG} | 181 steps/epoch | B256 | 20 epochs")
                return 0
            import warnings
            warnings.filterwarnings("ignore",message="TypedStorage is deprecated.*",category=UserWarning)
            warnings.filterwarnings("ignore",message=".*torch.cuda.amp.autocast.*deprecated.*",category=FutureWarning)
            if not args.resume and lockfile.exists():
                raise ValueError("Existing run requires --resume")
            if not lockfile.exists():
                save(lockfile,dict(fingerprint=fingerprint,provenance=provenance,split=TAG,historical_limitation=BLOCKER))
            try:
                run_pipeline(folder,native_cfg(init,True),root,manifest,protocols,weight,
                             fingerprint,sha,read,digest,args.resume,args.phase)
            except KeyboardInterrupt:
                save(state,dict(status="INTERRUPTED",split=TAG,
                                reason="Resume from last verified completed epoch or evaluation shard"))
                print("INTERRUPTED | Run again with --resume; incomplete training epoch is replayed.")
                return 130
            except Exception as exc:
                save(state,dict(status="FAILED",split=TAG,reason=str(exc)))
                print(f"FAILED | {exc}",file=sys.stderr)
                return 2
        return 0
    except (ValueError,OSError,RuntimeError,subprocess.SubprocessError,KeyError) as exc:
        if not (folder/"run_lock.json").exists() and not (folder/"writer.lock").exists():
            save(state,dict(status="BLOCKED",reason=str(exc)))
        print(f"BLOCKED | {exc}",file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
