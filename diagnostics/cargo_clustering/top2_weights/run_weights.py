"""Independent offline Top-2 weight diagnostic for captured ETGM routing."""
import argparse
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "capacity_v41"))
from entry import ROOT, WORK, MODELS, audit, cached_features, cached_or_extract, load_source, raw_router, sources, train_data
from progress import Progress
from visa_workspace.spec import digest, put, read, sha

import numpy as np
from threadpoolctl import threadpool_limits
import torch
import yaml

from stats_rank import analyze, normalize
from weight_report import publish
import jx_baseline


EXPECTED = {"shared": (46367, 5084), "aerial": (20108, 2230), "ground": (26259, 2854)}
C02_SHA = "33826c685321391d6c8b998d25c986d2d8c45f169fb11f9cea3536972ac275ce"
BACKBONE = "fastreid/modeling/backbones/vision_transformer_multiview_ViSA.py"


def prepare(args, config, identity, folder, progress):
    cid = config["checkpoint"]
    root, rows, split = train_data()
    fit = {r[1] for r in rows if r[4]=="fit"}
    held = {r[1] for r in rows if r[4]=="held"}
    if fit & held or (len(fit),len(held))!=(2250,250) or len({r[0] for r in rows}) != len(rows):
        raise ValueError("PID split, train coverage or image IDs differ")
    if cid==jx_baseline.CID:
        asset_dir = jx_baseline.assets(args.allow_download)
        verified, cfg = jx_baseline.inventory(asset_dir,split)
        info = dict(verified, file_sha=jx_baseline.SHA, weight_file=str(asset_dir/"model.safetensors"))
        target = folder/"features"/cid
        key = digest([identity,cid,info["file_sha"],info["config_sha"]])
        route = "C-R0 archived E120, captured from validated eval forward"
        if cached_features(target,key,rows):
            return rows,split,info,target,route
        if not args.allow_extract:
            raise FileNotFoundError("C-R0 verified per-image cache is missing; use --allow-extract")
        if args.device=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device cpu or an existing cache.")
        from visa_workspace.train import device_writer
        with (device_writer() if args.device=="cuda" else nullcontext()):
            model = jx_baseline.model_from(asset_dir,cfg)
            target,_ = cached_or_extract(cid,folder,identity,rows,np.arange(len(rows)),root,None,None,
                                         info,model,cfg,args,progress)
        return rows,split,info,target,route
    legacy, profile, entries = sources(args, rows, split)
    info = entries.get(cid)
    if args.previous_run:
        prior = read(args.previous_run/"feature_manifest.json")
        if (not prior or prior["checkpoint"]!=cid or prior["rows_sha"]!=digest(rows)
                or prior["split_sha"]!=split["split_sha"] or prior["checkpoint_sha"]!=MODELS[cid][4]):
            raise ValueError("Selected v4.1 run has incompatible feature lineage")
        if info is None:
            if not args.allow_extract:
                raise ValueError("Weight audit metadata missing; cache-only cannot construct the source model")
            info, _, _ = load_source(cid, False)
        candidate = args.previous_run/"features"/cid
        if (candidate/"complete.json").is_file():
            marker = read(candidate/"complete.json")
            if (marker["files"] != prior["file_hashes"] or marker["key"] != prior["cache_key"]
                    or prior["config_sha"] != info["config_sha"] or prior["dtype"] != "float32"):
                raise ValueError("Selected v4.1 cache key or file hashes differ")
            old_manifest = read(args.previous_run/"manifest.json", {})
            if old_manifest.get("reference_code",{}).get(BACKBONE)!=sha(ROOT/BACKBONE):
                raise ValueError("Selected v4.1 Router/Aggregate source differs")
            if cached_features(candidate, marker["key"], rows):
                return rows, split, info, candidate, "v4.1 verified full feature cache"
    if legacy is not None and info and info.get("features")=="DONE":
        candidate = legacy/cid/"features"
        if cached_features(candidate,digest([info["file_sha"],info["config_sha"],profile]),rows):
            return rows, split, info, candidate, "verified full Router cache reused by v4.1"
    if not args.allow_extract:
        raise FileNotFoundError("Verified per-image Router coefficients not found. Group aggregates "
                                "cannot recover the distribution. Run with --allow-extract to capture original routing.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu or existing verified cache")
    info, model, cfg = load_source(cid, False)
    from visa_workspace.train import device_writer
    with (device_writer() if args.device=="cuda" else nullcontext()):
        target, _ = cached_or_extract(cid,folder,identity,rows,np.arange(len(rows)),root,None,None,
                                       info,model,cfg,args,progress)
    return rows, split, info, target, "original forward re-extracted in eval mode"


def group_analysis(group, feature_dir, rows, info, target, progress):
    cache = np.load(feature_dir/f"{group}.npy", mmap_mode="r", allow_pickle=False)
    required = {"z","logits","probs","ids","weights","row"}
    if not required.issubset(cache.dtype.names or ()):
        raise ValueError(f"{group} missing actual per-image fields: {required-set(cache.dtype.names or ())}")
    expected_rows = np.array([i for i,r in enumerate(rows) if group=="shared" or r[3].lower()==group])
    if not np.array_equal(cache["row"],expected_rows):
        raise ValueError(f"{group}: image ID order, coverage or active view mask is inconsistent")
    selected = [rows[i] for i in expected_rows]
    pid = np.array([r[1] for r in selected])
    view = np.array([r[3] for r in selected])
    fit = np.array([r[4]=="fit" for r in selected])
    if (int(fit.sum()),int((~fit).sum())) != EXPECTED[group]:
        raise ValueError(f"{group}: fitting/held-out counts differ")
    if cache["weights"].dtype != np.float32 or cache["logits"].dtype != np.float32:
        raise ValueError(f"{group}: cache precision differs from the validated FP32 path")
    raw_ids = cache["ids"].astype(np.intp)
    if raw_ids.min()<0 or raw_ids.max()>=info["experts"]:
        raise ValueError(f"{group}: illegal Expert ID in checkpoint cache")
    scores = np.take_along_axis(cache["logits"],raw_ids,1)
    rank = normalize(raw_ids,scores,cache["weights"],experts=info["experts"])
    keep = rank["keep"]
    if len(keep) != len(cache):
        put(target/"excluded_private.json", dict(invalid=rank["invalid"],
            image_ids=[selected[i][0] for i in rank["excluded"]]))
        raise ValueError(f"{group}: invalid actual coefficients {rank['invalid']}; see excluded_private.json")
    replay = raw_router(cache,Path(info["weight_file"]),group)
    weights = rank["router"]
    raw_sum_max_error = float(np.max(np.abs(weights.sum(1)-1)))
    exp_first = 1/(1+np.exp(-(rank["scores"][:,0]-rank["scores"][:,1]).astype(float)))
    sigmoid_error = float(np.max(np.abs(exp_first-weights[:,0])))
    if raw_sum_max_error>2e-6 or sigmoid_error>2e-6:
        raise ValueError(f"{group}: real coefficients fail recorded Top-2 softmax invariants")
    pre = np.take_along_axis(cache["probs"],raw_ids,1).sum(1)
    masks = {"fit":fit,"held":~fit,"full":np.ones(len(fit),dtype=bool)}
    views = ("all","Aerial","Ground") if group=="shared" else ("all",)
    result = dict(n=len(cache), invalid=rank["invalid"], raw_sum_max_error=raw_sum_max_error,
                  sigmoid_error=sigmoid_error, replay=replay, sections={})
    arrays = {}
    for split_index,(split,mask) in enumerate(masks.items()):
        for subset_index,subset in enumerate(views):
            subset_mask = mask if subset=="all" else (mask & (view==subset))
            progress.advance((split_index*len(views)+subset_index)/(3*len(views)),
                             f"{split}／{subset} 統計與 PID bootstrap")
            ids, scores, raw = (rank[k][subset_mask] for k in ("ids","scores","aggregate"))
            analyzed, pmax = analyze(ids,scores,raw,pid[subset_mask],info["experts"])
            analyzed["pre_topk_selected_mass_mean"] = float(pre[subset_mask].mean())
            result["sections"][f"{split}/{subset}"] = analyzed
            arrays[f"{split}_{subset}"] = pmax
    target.mkdir(parents=True,exist_ok=True)
    temporary = target/"pmax.tmp"
    with temporary.open("wb") as dest:
        np.savez(dest,**arrays)
    temporary.replace(target/"pmax.npz")
    return result


def execute(args, config, progress):
    cid = config["checkpoint"]
    approved = {c:MODELS[c][4] for c in ("C02","C04")} | {jx_baseline.CID:jx_baseline.SHA}
    if cid not in approved or approved[cid]!=config["checkpoint_sha256"]:
        raise ValueError("Provide a pinned CARGO C02/C04/C-R0 config with the exact existing checkpoint SHA")
    if cid==jx_baseline.CID and args.previous_run:
        raise ValueError("Do not use PersonViT v4.1 results as C-R0 provenance")
    if cid=="C02" and config["checkpoint_sha256"]!=C02_SHA:
        raise ValueError("C02 checkpoint SHA differs from the approved weight")
    identity = dict(checkpoint=cid,checkpoint_sha256=config["checkpoint_sha256"],cache_run=args.cache_run,
                    code={p.name:sha(p) for p in HERE.glob("*.py")}, config_sha=sha(args.config),
                    source_sha=sha(ROOT/BACKBONE), top_k=2, seed=42, ratio=1.,
                    torch=version("torch"),numpy=version("numpy"),
                    extract_settings=dict(device=args.device,batch_size=args.batch_size,workers=0),
                    reused_code={p.name:sha(p) for p in (HERE.parent/"inputs.py",
                        HERE.parent/"capacity_v41"/"entry.py",HERE.parent/"capacity_v41"/"numerics.py")},
                    previous_run=args.previous_run.name if args.previous_run else None)
    folder = args.output/digest(identity)[:16]
    folder.mkdir(parents=True,exist_ok=True)
    lock=folder/".active"
    with lock.open("x",encoding="utf-8") as stream:
        import os
        stream.write(str(os.getpid()))
    manifest = dict(identity,status="RUNNING", groups=dict.fromkeys(EXPECTED,"PENDING"))
    audit_row = None
    evidence = None
    try:
        def log(message):
            progress.message(message)
            with (folder/"run.log").open("a",encoding="utf-8") as stream:
                stream.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %z')} {message}\n")

        log(f"{cid} 全量 rank-weight 診斷，三組，輸出 {folder}")
        put(folder/"manifest.json",manifest)
        progress.begin("核對逐影像快取",1,1,cid)
        rows, split, info, source, route = prepare(args,config,identity,folder,progress)
        audit_row = ({k:v for k,v in info.items() if k!="weight_file"}
                     if cid==jx_baseline.CID else audit(cid,info,split))
        if cid=="C02" and audit_row["view_token_lr"]!=.008:
            raise ValueError("C02 View Token LR evidence differs from the archived exploratory run")
        if cid!=jx_baseline.CID:
            audit_row["interpretation"] = "EXPLORATORY_ONLY" if audit_row["compliance"]!="CHECKED" else "HISTORICAL"
        put(folder/"audit.json",audit_row)
        marker = read(source/"complete.json")
        evidence = dict(cache_source=route,files=marker["files"],cache_key=marker["key"],
                        counts=marker["counts"],split=split,rows_sha=digest(rows),source_sha=identity["source_sha"],
                        tensor="Router [N,2] scalar coefficients, broadcast [N,1,1] over expert tokens/channels",
                        source=BACKBONE, router_lines=[235,246,249,254,255,266,278],
                        aggregate_lines=[734,753,789,790,794,796,800,802],
                        coefficients="Router and Aggregate use same coefficients because the model passes Router "
                                     "weights directly into _compute_expert_output and broadcasts them over tokens/channels.")
        old = read(folder/"evidence.json")
        if old is not None and old!=evidence:
            raise ValueError("Feature lineage changed since the previous run; specify a new output path")
        put(folder/"evidence.json",evidence)
        progress.finish("快取查核通過")
        log(f"快取來源 {route} | counts={marker['counts']}")
        for index,group in enumerate(EXPECTED,1):
            progress.begin("Top-2 權重",index,len(EXPECTED),group)
            target = folder/group
            result = target/"summary.json"
            plot_data = target/"pmax.npz"
            commit = read(target/"committed.json",{})
            verified = (args.resume and result.is_file() and plot_data.is_file() and
                        commit==dict(summary=sha(result),pmax=sha(plot_data),evidence=digest(evidence)))
            if not verified:
                put(result,group_analysis(group,source,rows,info,target,progress))
                put(target/"committed.json",dict(summary=sha(result),pmax=sha(plot_data),evidence=digest(evidence)))
                progress.finish("完成")
            else:
                progress.finish("沿用")
            manifest["groups"][group]="DONE"
            put(folder/"manifest.json",manifest)
            log(f"{group} | {'沿用已驗證結果' if verified else '新結果已存檔'}")
        manifest["status"] = "DONE_WITH_WARNINGS" if audit_row["interpretation"]=="EXPLORATORY_ONLY" else "DONE"
    except KeyboardInterrupt:
        manifest.update(status="PAUSED",failure="KeyboardInterrupt")
    except Exception as error:
        manifest.update(status="PARTIAL" if "DONE" in manifest["groups"].values() else "BLOCKED",
                        failure=type(error).__name__)
        progress.message(f"{type(error).__name__}: {error}")
        with (folder/"run.log").open("a",encoding="utf-8") as stream:
            stream.write(traceback.format_exc())
    finally:
        try:
            manifest["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            put(folder/"manifest.json",manifest)
            report, zip_path = publish(folder,manifest,audit_row,evidence, args.previous_run)
            progress.message(f"{manifest['status']} | {report}")
            progress.message(f"報告包 {zip_path}")
        finally:
            lock.unlink()
    return 0 if manifest["status"].startswith("DONE") else 130 if manifest["status"]=="PAUSED" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=HERE/"c02.yaml")
    parser.add_argument("--cache-run",default="4f5b20597a961c6c",help="Legacy full feature run id")
    parser.add_argument("--previous-run",type=Path,help="Validated v4.1 run to cross-check or directly reuse")
    parser.add_argument("--output",type=Path,default=WORK/"top2-rank-weight")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--cache-only",action="store_true",help="Only use verified per-image forward cache (default)")
    mode.add_argument("--allow-extract",action="store_true",help="If missing, allow eval extraction with existing local weight")
    parser.add_argument("--allow-download",action="store_true",help="For C-R0, fetch missing pinned public weight and metadata")
    parser.add_argument("--resume",action="store_true",help="Reuse completed group outputs with identical provenance")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda",help="Eval extraction device only")
    parser.add_argument("--batch-size",type=int,default=32)
    args=parser.parse_args()
    if args.batch_size<1:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(4)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.allow_download and (not args.allow_extract or config.get("checkpoint")!=jx_baseline.CID):
        parser.error("--allow-download requires --allow-extract and the C-R0 config")
    with Progress() as progress,threadpool_limits(limits=4):
        return execute(args,config,progress)


if __name__=="__main__":
    raise SystemExit(main())
