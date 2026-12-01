"""Analyze committed feature caches while the original foreground run extracts."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import os
import re
import sys
import time

DIAGNOSTICS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DIAGNOSTICS))

from run import cached_features

import numpy as np
from threadpoolctl import threadpool_limits

from clustering import GROUPS, SPACES, representations
from inputs import MODELS, ROOT, WORK
from progress import Progress
from search import space_search
from visa_workspace.spec import digest, put, read, sha


@contextmanager
def single_worker(path):
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"已存在並行程序標記 {path}") from exc
    try:
        os.write(fd, str(os.getpid()).encode("ascii"))
        yield
    finally:
        os.close(fd)
        path.unlink()


def publish(scratch, target):
    """Claim an untouched destination atomically on the same local volume."""
    if not (scratch / "summary.json").is_file():
        raise ValueError(f"Incomplete space {scratch}")
    target.parent.mkdir(parents=True,exist_ok=True)
    try:
        scratch.rename(target)
    except OSError:
        if target.exists():
            return False
        raise
    return True


def original_owner():
    lock = ROOT / ".local/gpu_writer.lock"
    try:
        return lock.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return ""


def analyze(run, profile, rows, owner, progress):
    scratch_root = run / "parallel"
    checked = set()
    done = set()
    jobs = [(model,group) for model in MODELS for group in reversed(GROUPS)]
    while original_owner() == owner:
        available = read(run/"inventory.json",{})
        for number,(model,group) in enumerate(jobs,1):
            if original_owner() != owner:
                return
            if (model,group) in done or available.get(model,{}).get("features") != "DONE":
                continue
            entry = available[model]
            source = run/model/"features"
            if model not in checked:
                key = digest([entry["file_sha"],entry["config_sha"],profile])
                if not cached_features(source,key,rows):
                    raise ValueError(f"{model} feature cache missing or uncommitted")
                checked.add(model)
            data = np.load(source/f"{group}.npy",mmap_mode="r",allow_pickle=False)
            metadata = [rows[i] for i in data["row"]]
            fit = np.asarray([item[4]=="fit" for item in metadata])
            target = run/model/group
            scratch = scratch_root/model/group
            progress.begin("並行分群",number,len(jobs),f"{model}/{group}")
            status = "完成"
            for number_space,(name,features,info) in enumerate(representations(data,fit)):
                if original_owner() != owner:
                    progress.finish("已交由主流程接續")
                    return
                claimed = target/name
                if claimed.exists():
                    progress.advance((number_space+1)/len(SPACES),f"{name} 由主流程處理或沿用",cached=True)
                    continue
                folder = scratch/name
                summary = folder/"summary.json"

                def update(detail,portion,cached=False):
                    progress.advance((number_space+portion)/len(SPACES),detail,cached)

                update(f"{name} 準備",0.)
                if not summary.is_file():
                    result = space_search(name,features,data,metadata,fit,scratch,profile["plan"],
                                          info,update,sensitivities=True)
                    put(summary,result)
                if not publish(folder,claimed):
                    status = "完成，部分空間已由主流程接手"
                progress.advance((number_space+1)/len(SPACES),f"{name} 已處理")
            progress.finish(status)
            done.add((model,group))
        if len(done)==len(jobs):
            return
        time.sleep(5)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",required=True,help="Existing full diagnostic run ID printed in the extraction terminal")
    args = ap.parse_args()
    if not re.fullmatch("[a-f0-9]{16}",args.run):
        ap.error("--run must be a 16-character diagnostic run ID")
    run = WORK/"full"/args.run
    profile = read(run/"run_manifest.json")
    rows = read(run/"image_rows.json")
    owner = original_owner()
    if not profile or not rows or not owner:
        ap.error("需要指定既有的完整診斷 run，且主程序仍在擷取特徵。")
    originals = {p.name:sha(p) for p in DIAGNOSTICS.glob("*.py")}
    if profile.get("sources")!=originals or digest(rows)!=profile.get("row_sha") or digest(profile)[:16]!=args.run:
        ap.error("現有程式或影像清單與主程序的 run 身分不同。")
    with single_worker(run/"parallel-worker.lock"), threadpool_limits(limits=4), Progress() as progress:
        progress.message("CPU 分群並行；沿用同一份資料和搜尋規則。主視窗負責擷取與最後報告。")
        analyze(run,profile,rows,owner,progress)
        progress.message("並行階段結束。原本視窗會使用已提交的結果，並接續其餘工作。")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n並行分群已停止。已完成的結果與暫存搜尋紀錄保留。",file=sys.stderr)
        sys.exit(130)
