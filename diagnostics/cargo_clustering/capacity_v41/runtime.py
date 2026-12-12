"""Interruptible native controls and verified reuse of v4.1 A/B results."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
from time import monotonic

import numpy as np

from progress import duration
from visa_workspace.spec import put, read, sha


LEGACY_ENTRY = "9154fea4bddc2a9b36e073b91315509195ec06ab7d765ac75d01ccf9b76d44ec"
LEGACY_STUDY = "f286c96cae45fc78ea6aeaa3bf91958975e2f58d7fb9edd0779ffba01da2dcbc"
PHASES = {
    "PCA": (5, 45),
    "HDBSCAN": (180, 900),
    "GMM": (10, 120),
}


def controls(x, y, seed, folder, threads, progress):
    """Poll a separate process so Ctrl+C can interrupt native HDBSCAN on Windows."""
    with tempfile.TemporaryDirectory(dir=folder, prefix="controls-") as private:
        tmp = Path(private)
        np.save(tmp / "fit.npy", x)
        np.save(tmp / "held.npy", y)
        cmd = [sys.executable, "-X", "utf8", str(Path(__file__).with_name("study.py")),
               str(tmp), str(seed), str(threads)]
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        stage = None
        with (tmp / "worker.log").open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
            try:
                while True:
                    try:
                        status = proc.wait(timeout=1)
                        break
                    except subprocess.TimeoutExpired:
                        current = next((k for k in reversed(PHASES) if (tmp / f"{k}.phase").exists()), "PCA")
                        if current != stage:
                            stage, started = current, monotonic()
                        elapsed = monotonic() - started
                        lo, hi = PHASES[stage]
                        size_ratio = len(x)/46367
                        scale = size_ratio**2 if stage == "HDBSCAN" else size_ratio
                        lo, hi = max(1, lo*scale), max(5, hi*scale)
                        if elapsed >= hi:
                            eta = "超出初估"
                        else:
                            eta = f"約 {duration(lo-elapsed)[3:]}–{duration(hi-elapsed)[3:]}"
                        progress.advance(detail=f"{stage} 已用 {duration(elapsed)[3:]} | 剩 {eta}")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
        if status:
            detail = (tmp / "worker.log").read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"Controls worker exited {status}: {detail[-2500:]}")
        return read(tmp / "structure.json"), np.load(tmp / "projection.npy", allow_pickle=False)


def reuse_ab(source, output, manifest, feature, coverage, progress):
    """Copy only the unchanged legacy A/B computation after comparing feature lineage."""
    old = read(source / "manifest.json")
    if not old or (source / ".active").exists():
        raise ValueError("Source run is missing or active")
    code = old.get("code", {})
    if (code.get("entry.py"), code.get("study.py"), code.get("numerics.py")) != (
            LEGACY_ENTRY, LEGACY_STUDY, sha(Path(__file__).with_name("numerics.py"))):
        raise ValueError("Source run is not the compatible legacy A/B implementation")
    required = ("checkpoint", "sample_ratio",
                "seed", "device", "chunk", "threads", "packages", "gpu", "reference_code", "top_k")
    if any(old.get(k) != manifest.get(k) for k in required) or read(source / "feature_manifest.json") != feature:
        raise ValueError("Source and destination analysis settings or feature hashes differ")
    for key in ("checkpoint_sha", "split", "sampled_rows_sha"):
        if key in old and old[key] != manifest.get(key):
            raise ValueError(f"Source manifest {key} differs")
    count = 0
    for group in ("shared", "aerial", "ground"):
        n = next(r["valid"] for r in coverage if r["group"] == group and r["split"] == "held")
        here = output / "C02" / group
        there = source / "C02" / group
        for i in range(1, 17):
            record, arrays = (there / f"M{i:02}{ext}" for ext in (".json", ".npz"))
            done = here / record.name
            if done.is_file() or not (record.is_file() and arrays.is_file()):
                continue
            proof = read(record)
            with np.load(arrays, allow_pickle=False) as data:
                centers, errors = data["centers"], data["errors"]
                if (proof["m"] != i or proof["fit"]["seed"] != 42+i or centers.shape != (i, 768)
                        or errors.shape != (n,) or not np.isfinite(errors).all()
                        or (errors < 0).any() or not np.allclose(np.linalg.norm(centers, axis=1), 1, atol=1e-5)):
                    raise ValueError(f"Source artifact is inconsistent: {group}/{record.name}")
            here.mkdir(parents=True, exist_ok=True)
            temporary = here / arrays.with_suffix(".incoming").name
            shutil.copyfile(arrays, temporary)
            os.replace(temporary, here / arrays.name)
            put(done, proof)
            count += 1
    progress.message(f"沿用舊版已完成的 A/B 項目 {count} 個")
