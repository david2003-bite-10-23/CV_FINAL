"""Run the SGPS CLIP-DINOiser and native PV4 E120 offline diagnosis."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
import warnings

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
from visa_workspace.spec import digest, sha
from visa_workspace.console import timestamp
from numerics import ALPHA, BRANCHES, align, build_arrays
from report import audit_raw, dump, summarize

SPLIT_SHA = "7a23f70a7c00ad0c405fe31749fb258153ed6ffbbc3193f645a302689ce67822"
VIEWS = ("Aerial", "Ground")
CACHE = WORKSPACE/".local/sgps-e120"
WEIGHTS = WORKSPACE/".local/cargo-clustering/weights/C04"


def log(message):
    print(f"[{timestamp()}] {message}", flush=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_npz(path, **arrays):
    temporary = path.with_suffix(path.suffix+".tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file, **arrays)
    temporary.replace(path)


def read_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def locked_rows(split, root):
    import hashlib
    manifest = read(split)
    body = {k:v for k,v in manifest.items() if k!="sha256"}
    actual = hashlib.sha256(json.dumps(body,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    if actual != SPLIT_SHA or manifest["sha256"] != SPLIT_SHA:
        raise ValueError("Expected the original Pilot 90/10 split SHA")
    fit, held = manifest["train"], manifest["query"] + manifest["gallery"]
    fit_ids, ids = {r[1] for r in fit}, {r[1] for r in held}
    if len(held)!=5084 or len(ids)!=250 or len(fit)!=46367 or len(fit_ids)!=2250 or fit_ids & ids:
        raise ValueError("Unexpected Pilot split counts or ID overlap")
    keys = {r[0] for r in fit+held}
    if len(keys)!=51451:
        raise ValueError("Duplicate split keys")
    train = (root/"train").resolve(strict=True)
    held.sort(key=lambda r:r[0])
    for rel, _, _, view in held:
        if view not in VIEWS or not (root/rel).resolve(strict=True).is_relative_to(train):
            raise ValueError("An image escaped official train or has invalid view")
    return held, keys, fit_ids|ids


def prove_training_overlap(root, historical, all_keys, all_pids):
    from visa_workspace.datasets import train_manifest
    from visa_workspace.spec import SPECS

    identified = historical["hf"]["lock"]["identity"]["manifest_sha"]
    source = "CARGO official train"
    try:
        manifest = train_manifest(SPECS["C-F-PV4"], root, 200)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        return dict(status="UNKNOWN_TRAIN_OVERLAP", training_source=source, expected_manifest_sha=identified,
                    reason=str(exc), images=None, ids=None)
    keys = {r[0] for r in manifest["rows"]}
    pids = {int(str(r[1]).rsplit("_", 1)[-1]) for r in manifest["rows"]}
    if manifest["sha256"] != identified:
        return dict(status="UNKNOWN_TRAIN_OVERLAP", training_source=source, expected_manifest_sha=identified,
                    reason="Native and reconstructed train manifest SHA differ", images=None, ids=None)
    if (keys, pids) != (all_keys, all_pids):
        raise ValueError("Pilot and reconstructed formal train inventory differ")
    return dict(status="TRAIN_SEEN_IN_SAMPLE", images=5084, ids=250,
                n_training_images=len(keys), n_training_ids=len(pids), training_source=source,
                train_manifest_sha=identified)


def sample_batch(root, rows, transform, device):
    import torch
    from fastreid.data.data_utils import read_image

    images = torch.stack([transform(read_image(str(root/r[0]), format="RGB")) for r in rows]).to(device)
    return dict(images=images, camids=torch.tensor([r[2]-1 for r in rows],device=device),
                viewids=[r[3] for r in rows])


def phase(output, phase_name, rows, batch_size, fingerprint, execute, device):
    import torch

    index_path=output/f"{phase_name}_shards.json"
    index=read(index_path) if index_path.is_file() else dict(fingerprint=fingerprint,shards={},seconds=0.)
    if index["fingerprint"] != fingerprint:
        raise ValueError(f"{phase_name} shard fingerprint differs")
    target=output/"shards"/phase_name
    target.mkdir(parents=True,exist_ok=True)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    last=0.
    previous_seconds=index["seconds"]
    started=time.monotonic()
    chunks=[]
    for i in range(0,len(rows),batch_size):
        filename=f"{i:05d}.npz"
        path=target/filename
        keys=[r[0] for r in rows[i:i+batch_size]]
        old=index["shards"].get(filename)
        if old:
            if not path.is_file() or sha(path)!=old:
                raise ValueError(f"Missing or changed committed shard {phase_name}/{filename}")
            arrays=read_npz(path)
        else:
            arrays=execute(rows[i:i+batch_size],check=i==0)
            arrays["image_key"]=np.asarray(keys)
            write_npz(path,**arrays)
            index["shards"][filename]=sha(path)
            index["seconds"]=previous_seconds+time.monotonic()-started
            dump(index_path,index)
        if arrays["image_key"].tolist()!=keys:
            raise ValueError(f"Shard data alignment differs at {phase_name}/{filename}")
        chunks.append(arrays)
        now=time.monotonic()
        done=i+len(keys)
        if i==0 or done==len(rows) or now-last>=20:
            duration=now-started
            eta=(len(rows)-done)*duration/done
            log(f"{phase_name} | {done:,}/{len(rows):,} | ETA {eta:.0f}s")
            last=now
    if len(index["shards"])!=len(chunks):
        raise ValueError("Unexpected stale shards")
    if device.startswith("cuda"):
        index["peak_allocated"]=max(index.get("peak_allocated",0),torch.cuda.max_memory_allocated(device))
        index["peak_reserved"]=max(index.get("peak_reserved",0),torch.cuda.max_memory_reserved(device))
    dump(index_path,index)
    arrays={k:np.concatenate([b[k] for b in chunks]) for k in chunks[0]}
    return arrays, {k:index.get(k) for k in ("seconds","peak_allocated","peak_reserved")}


def install_dependencies():
    dep=CACHE/"deps"
    required=("open_clip","omegaconf","ftfy","antlr4","hf_xet")
    if not all((dep/member).is_dir() for member in required):
        log("Installing official inference dependencies into the SGPS-only directory")
        subprocess.run([sys.executable,"-m","pip","install","--target",str(dep),"--no-deps",
                        "-r",str(HERE/"requirements-inference.txt")],check=True)
    return dep


def run(args):
    import torch
    import torchvision
    import yaml
    import models

    device=str(torch.device(args.device))
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA device unavailable; specify --device cpu")
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    if args.dataset_root is None:
        local=yaml.safe_load((WORKSPACE/"local.yaml").read_text(encoding="utf-8"))
        args.dataset_root=Path(local["datasets"]["CARGO"]["root"])
    root=args.dataset_root.resolve(strict=True)
    held, keys, pids=locked_rows(args.split_manifest,root)
    rows=([next(r for r in held if r[3]==v) for v in VIEWS] if args.smoke_test else held)
    # Do not allow a failed external download to trigger thousands of native forwards.
    dep = install_dependencies() if args.install_deps else CACHE/"deps"
    if not args.smoke_test:
        models.clip_asset(args.clip_weight, dep)
    environment=dict(torch=str(torch.__version__), numpy=np.__version__, torchvision=torchvision.__version__,
                     cuda=torch.version.cuda, device=device,
                     gpu=torch.cuda.get_device_name(device) if device.startswith("cuda") else None)
    source_files=[*sorted(HERE.glob("*.py")),
                  WORKSPACE/"fastreid/modeling/backbones/vision_transformer_multiview_ViSA.py",
                  WORKSPACE/"fastreid/modeling/meta_arch/baseline_multi_view_ViSA.py",
                  WORKSPACE/"fastreid/data/transforms/build.py"]
    revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=WORKSPACE,text=True).strip()
    model, transform, grid, historical=models.pv4(WORKSPACE,args.checkpoint,args.config,device)
    overlap=prove_training_overlap(root,historical,keys,pids)
    binding=dict(visa_git=revision, sources={p.relative_to(WORKSPACE).as_posix():sha(p) for p in source_files},
                 split_sha=SPLIT_SHA, split_file_sha=sha(args.split_manifest), model_sha=models.PV4_SHA,
                 config_sha=models.CONFIG_SHA, clip_commit=models.UPSTREAM, clip_sha=models.CLIP_SHA,
                 clip_assets=models.SOURCE, concepts=dict(positive=models.POSITIVE,negative=models.NEGATIVE),
                 grid=grid, row_identity=digest(rows), dataset_root=str(root), batch=args.batch_size,
                 mode="smoke" if args.smoke_test else "full", environment=environment, alpha=ALPHA)
    lock=output/"run_lock.json"
    fp=digest(binding)
    if lock.is_file():
        if not args.resume or read(lock)["fingerprint"]!=fp:
            raise ValueError("Output exists. Use --resume for the same source and settings, or a new --output.")
    else:
        dump(lock,dict(fingerprint=fp,details=binding))
    def native(sub,check):
        batch=sample_batch(root,sub,transform,device)
        cosine,indices=models.collect_selector(model,batch,grid,check)
        if check:
            demo=build_arrays(cosine, indices, np.zeros((len(sub),12,grid["patches"]),np.float32),alpha=0)
            np.testing.assert_array_equal(demo["fused_rank_indices"][...,:64],indices)
            log("PASS PV4 native score shape, exact index / embedding parity, alpha=0")
        return dict(cosine=cosine,indices=indices)
    first,pv_time=phase(output,"pv4",rows,args.batch_size,fp,native,device)
    del native,model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    net,dense=models.dense_model(CACHE,dep,args.clip_weight,device)
    def semantic(sub,check):
        batch=sample_batch(root,sub,transform,device)
        rgb=batch["images"].float().div(255.)
        dense_score=models.dense_logits(net,rgb,check=check)
        logits=align(dense_score,grid,net.vit_patch_size).cpu().numpy()
        return dict(logits=logits)
    second,dense_time=phase(output,"dense",rows,args.batch_size,fp,semantic,device)
    if not np.array_equal(first["image_key"],second["image_key"]):
        raise ValueError("Native and CLIP-DINOiser image order differs")
    raw=build_arrays(first["cosine"],first["indices"],second["logits"])
    raw["image_key"]=first["image_key"]
    audit_raw(rows,raw)
    write_npz(output/"raw_scores.npz",**raw)
    raw_path=output/"raw_scores.npz"
    evidence=dict(fingerprint=fp, grid=grid, branch_order=BRANCHES, split_sha=SPLIT_SHA,
                  training_overlap=overlap, pv4=historical, dense=dense, commit=revision,
                  environment=environment, run_type=binding["mode"], n_images=len(rows),
                  n_ids=len({r[1] for r in rows}), concepts=binding["concepts"],
                  align="bilinear cell-center scaling x16, align_corners=False, crop padding, mean PV4 footprints",
                  valid_image_coverage={"min_valid_fraction":1.0,
                        "native_footprint_union_fraction":
                        ((grid["grid"][0]-1)*grid["stride"][0]+grid["kernel"][0]) *
                        ((grid["grid"][1]-1)*grid["stride"][1]+grid["kernel"][1]) /
                        (grid["size"][0]*grid["size"][1])},
                  phase_metrics={"pv4":pv_time,"dense":dense_time}, raw_sha=sha(raw_path),
                  cache_bytes=sum(p.stat().st_size for p in (output/"shards").rglob("*.npz"))+raw_path.stat().st_size,
                  score_schema={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in raw.items()})
    dump(output/"provenance.json",evidence)
    dump(output/"rows.json",rows)
    log("Building statistics, overlap tables, and figures")
    summarize(output,rows,raw,evidence)
    log(f"Completed {len(rows):,} images | {output/'REPORT.md'}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root",type=Path)
    parser.add_argument("--checkpoint",type=Path,default=WEIGHTS/"model.safetensors")
    parser.add_argument("--config",type=Path,default=WEIGHTS/"resolved.yaml")
    parser.add_argument("--clip-weight",type=Path,default=CACHE/"open_clip_model.safetensors")
    parser.add_argument("--split-manifest",type=Path,default=WORKSPACE/"history/local/C-P-E7/shared/split_manifest.json")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--install-deps",action="store_true")
    parser.add_argument("--resume",action="store_true")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke-test",action="store_true")
    mode.add_argument("--summarize-only",action="store_true")
    args=parser.parse_args()
    if not 1<=args.batch_size<=64:
        parser.error("batch-size must be between 1 and 64")
    args.output=(args.output or CACHE/("smoke" if args.smoke_test else "analysis")).resolve()
    try:
        if args.summarize_only:
            output=args.output
            proof=read(output/"provenance.json")
            rows=read(output/"rows.json")
            raw_path=output/"raw_scores.npz"
            if (sha(raw_path)!=proof["raw_sha"] or len(rows)!=proof["n_images"] or
                digest(rows)!=read(output/"run_lock.json")["details"]["row_identity"]):
                raise ValueError("Raw score archive or image manifest identity mismatch")
            summarize(output,rows,read_npz(raw_path),proof)
            log(f"Rebuilt {output/'REPORT.md'} from existing arrays")
        else:
            import torch
            warnings.filterwarnings("ignore",message=r"TypedStorage is deprecated.*",category=UserWarning)
            with torch.inference_mode():
                run(args)
    except KeyboardInterrupt:
        log("Interrupted; use --resume with the same settings.")
        return 130
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        log(f"BLOCKED | {exc}")
        return 2
    return 0


if __name__=="__main__":
    sys.exit(main())
