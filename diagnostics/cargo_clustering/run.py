"""Offline ETGM allocation diagnostic. Default runs all stages in the foreground."""
import argparse
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
import gc
import os
import subprocess
import sys
import time
import warnings

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from visa_workspace.spec import digest, put, read, sha
from clustering import GROUPS, SPACES, representations, router_summary, stratified
from inputs import MODELS, ROOT, WORK, extract, inventory, train_data
from progress import Progress
from report import write_report
from search import FULL, SMOKE, space_search


def cached_features(folder, key, rows):
    marker = read(folder / "complete.json")
    if marker is None:
        return False
    if marker["key"] != key:
        raise ValueError("Feature cache identity differs")
    for group in GROUPS:
        path = folder / f"{group}.npy"
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        expected = [i for i,row in enumerate(rows) if group=="shared" or row[3].lower()==group]
        if (len(data)!=marker["counts"][group] or not np.array_equal(data["row"],expected)
                or sha(path)!=marker["files"][group]):
            raise ValueError(f"Corrupt or misaligned feature cache: {group}")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("all","inventory","extract","primary","cluster","routing","report"),default="all")
    ap.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    ap.add_argument("--smoke",action="store_true",help="Small real-image engineering run, isolated from full analysis")
    ap.add_argument("--batch-size",type=int,default=32)
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch-size must be positive")
    with Progress() as progress:
        execute(args,progress)


def execute(args,progress):
    say = progress.message
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    warnings.filterwarnings("ignore",message="TypedStorage is deprecated.*",category=UserWarning)
    start = time.monotonic()
    plan = SMOKE if args.smoke else FULL
    device = args.device
    root, rows, data_proof = train_data()
    if args.smoke:
        sample = []
        for part,n in (("fit",192),("held",96)):
            section = [r for r in rows if r[4]==part]
            selected = stratified([r[1] for r in section],[r[3] for r in section],n,balanced=True)
            sample.extend(section[i] for i in selected)
        rows = sorted(sample,key=lambda r:r[0])
    profile = dict(plan=plan, smoke=args.smoke, split=data_proof, row_sha=digest(rows), device=device,
                   inference="float32", batch_size=args.batch_size,
                   sources={p.name:sha(p) for p in HERE.glob("*.py")},
                   model_sources={p:sha(ROOT/p) for p in (
                       "fastreid/modeling/backbones/vision_transformer_multiview_ViSA.py",
                       "fastreid/modeling/meta_arch/baseline_multi_view_ViSA.py",
                       "fastreid/data/transforms/build.py")},
                   versions={p:version(p) for p in ("torch","numpy","scipy","scikit-learn","hdbscan","safetensors")},
                   git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    run = WORK / ("smoke" if args.smoke else "full") / digest(profile)[:16]
    run.mkdir(parents=True,exist_ok=True)
    put(run / "run_manifest.json",profile)
    put(run / "image_rows.json",rows)
    inv_path = run / "inventory.json"
    entries = read(inv_path,{})
    say(f"{'SMOKE' if args.smoke else 'FULL'} | {len(rows)} CARGO train images | {run}")
    if args.stage=="all":
        say(f"特徵擷取 {len(MODELS)} 組 | 分群診斷 {len(MODELS)*len(GROUPS)} 組 | ETA 為當前組的估計")
    if args.stage in ("all","inventory","extract"):
        collect = args.stage!="inventory"
        if collect and device=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device cpu or choose --stage inventory.")
        if collect and device=="cuda":
            from visa_workspace.train import device_writer
            lock = device_writer()
        else:
            lock = nullcontext()
        with lock:
            reference_input = None
            for index,cid in enumerate(MODELS,1):
                progress.begin("擷取" if collect else "盤點",index,len(MODELS),cid)
                progress.advance(detail="核對權重與 strict load")
                status = "完成"
                try:
                    info, model, cfg = inventory(cid,device if collect else "cpu")
                    if info["epoch"]==120 and info["training_sha"]!=data_proof["formal_train_sha"]:
                        raise ValueError("Formal run training membership differs from the local train lock")
                    comparable = (info["pixel_mean"],info["pixel_std"])
                    if reference_input is not None and comparable!=reference_input:
                        raise ValueError("Common deterministic preprocessing differs")
                    reference_input = comparable
                    entries[cid] = info
                    if collect:
                        features = run / cid / "features"
                        key = digest([info["file_sha"],info["config_sha"],profile])
                        valid = cached_features(features,key,rows)
                        if not valid:
                            progress.advance(0.,"準備擷取",cached=True)
                            counts = extract(model,cfg,root,rows,features,device,args.batch_size,
                                             lambda n,total: progress.advance(n/total,f"影像 {n:,}/{total:,}"))
                            put(features / "complete.json",dict(key=key,counts=counts,
                                files={g:sha(features / f"{g}.npy") for g in GROUPS}))
                        else:
                            status = "沿用快取"
                        entries[cid]["features"] = "DONE"
                    progress.advance(1.)
                    del model
                except (OSError, ValueError, RuntimeError, KeyError) as error:
                    status = "失敗"
                    record = entries.setdefault(cid,{})
                    if record.get("status")=="VERIFIED" and collect:
                        record.update(features="FAILED",error=str(error))
                    else:
                        record.update(status="INCOMPATIBLE" if isinstance(error,(RuntimeError,ValueError,KeyError))
                                      else "MISSING",error=str(error))
                    say(f"{cid} | {error}")
                finally:
                    gc.collect()
                    if collect and device=="cuda":
                        torch.cuda.empty_cache()
                    put(inv_path,entries)
                progress.finish(status)
    destination = HERE/"CARGO_CLUSTERING_REPORT.md"
    if args.smoke and destination.is_file() and any((WORK/"full").glob("*/published_report.json")):
        destination = run/"CARGO_CLUSTERING_REPORT.md"
    if args.stage in ("all","primary","cluster","routing"):
        if not any((run/cid/"features/complete.json").is_file() for cid in MODELS):
            say("No verified feature cache. Run --stage extract first.")
        with threadpool_limits(limits=4):
            stage = "派送" if args.stage=="routing" else "分群"
            space_count = 2 if args.stage=="primary" else len(SPACES)
            for model_index,cid in enumerate(MODELS):
                eligible = (run/cid/"features/complete.json").is_file() and entries.get(cid,{}).get("features")=="DONE"
                for group_index,group in enumerate(GROUPS,1):
                    index = model_index*len(GROUPS)+group_index
                    progress.begin(stage,index,len(MODELS)*len(GROUPS),f"{cid}/{group}")
                    if not eligible:
                        progress.finish("跳過，缺特徵快取")
                        continue
                    target = run/cid/group
                    target.mkdir(parents=True,exist_ok=True)
                    cache = np.load(run/cid/"features"/f"{group}.npy",mmap_mode="r")
                    meta = [rows[i] for i in cache["row"]]
                    mask = np.asarray([r[4]=="fit" for r in meta])
                    put(target/"routing.json",{part:router_summary(cache[sel]) for part,sel in
                        (("all",np.ones(len(cache),dtype=bool)),("fit",mask),("held",~mask))})
                    if args.stage == "routing":
                        progress.finish("完成")
                        continue
                    status = "沿用快取"
                    for space_index,(name,data,descr) in enumerate(representations(cache,mask)):
                        if args.stage == "primary" and name not in ("raw","sphere"):
                            break
                        done = target/name/"summary.json"
                        if done.is_file():
                            progress.advance((space_index+1)/space_count,f"{name} 沿用快取",cached=True)
                            continue
                        if status != "部分失敗":
                            status = "完成"
                        progress.advance(space_index/space_count,f"{name} 準備")
                        def update(text,fraction,cached=False):
                            progress.advance((space_index+fraction)/space_count,text,cached)
                        try:
                            result = space_search(name,data,cache,meta,mask,target,plan,descr,update,sensitivities=True)
                            put(done,result)
                            if any(row["status"]=="FAILED" for row in result["rows"]):
                                status = "部分失敗"
                        except (OSError, ArithmeticError, RuntimeError, ValueError) as error:
                            status = "部分失敗"
                            put(target/name/"failure.json",dict(error=str(error),status="FAILED"))
                            say(f"{cid}/{group}/{name} | {error}")
                    progress.finish(status)
                    write_report(run,entries,rows,profile,time.monotonic()-start,destination)
    write_report(run,entries,rows,profile,time.monotonic()-start,destination)
    if not args.smoke:
        put(run/"published_report.json",dict(report=str(destination)))
    say(f"Report: {destination}")


if __name__ == "__main__":
    main()
