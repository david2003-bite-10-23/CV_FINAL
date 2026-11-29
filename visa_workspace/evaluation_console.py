"""Observe foreground evaluation without changing the pinned evaluator source."""

from datetime import timedelta
import sys
import time
from unittest.mock import patch
import warnings

from visa_workspace.console import timestamp


class EvaluationConsole:
    def __init__(self):
        self.interactive = sys.stdout.isatty()
        self.width = 0
        self.last_update = 0.0

    def finish(self):
        if self.width:
            print(flush=True)
            self.width = 0

    def message(self, text):
        self.finish()
        print(f"[{timestamp()}] {text}", flush=True)

    def progress(self, label, done, total, started, *, force=False):
        now = time.monotonic()
        if not (done == 0 or force) and now - self.last_update < (0.25 if self.interactive else 15):
            return
        self.last_update = now
        filled = 16 * done // total
        elapsed = now - started
        eta = str(timedelta(seconds=round(elapsed * (total - done) / done))) if done else "--:--:--"
        bar = "=" * filled + "-" * (16 - filled)
        text = f"[{timestamp()}] {label} [{bar}] {done}/{total} | ETA {eta}"
        if self.interactive:
            print("\r" + text.ljust(self.width), end="", flush=True)
            self.width = len(text)
        else:
            print(text, flush=True)

    def batches(self, loader):
        total = len(loader.dataset)
        label = "擷取影像特徵"
        started = time.monotonic()
        done = 0
        self.progress(label, done, total, started)
        for batch in loader:
            yield batch
            done += len(batch["images"])
            self.progress(label, done, total, started, force=done == total)
        self.finish()


def quiet_known_warnings():
    warnings.filterwarnings("ignore", message=r"Cython rank evaluation .* is unavailable.*",
                            category=UserWarning, module=r"fastreid\.evaluation\.rank")
    warnings.filterwarnings("ignore", message=r"TypedStorage is deprecated.*",
                            category=UserWarning, module=r"fastreid\.data\.transforms\.functional")


def evaluate(spec, folder, root, weight, lock, train, public=False, pulse=None, *, runner=None):
    from fastreid import data as reid_data
    from visa_workspace import evaluation

    console = EvaluationConsole()
    run = evaluation.evaluate if runner is None else runner
    original_extract = evaluation.extract
    original_loader = reid_data.build_reid_test_loader
    original_distance = evaluation.distance
    original_score = evaluation.score
    protocols_by_size = {}
    names = {"plain": "Plain", "alpha_qe": "αQE", "reranking": "Re-ranking"}
    repeat = 0
    label = ""
    started = 0.0

    def loader(*args, **kwargs):
        batches, num_query = original_loader(*args, **kwargs)
        return console.batches(batches), num_query

    def extract(model, cfg, root, test, cache, key, pulse=None):
        for protocol, rows in test["protocols"].items():
            size = len(rows["query"]), len(rows["gallery"])
            protocols_by_size.setdefault(size, []).append(protocol)
        cached = cache.is_file()
        result = original_extract(model, cfg, root, test, cache, key, pulse)
        console.message(f"{'沿用特徵快取' if cached else '已儲存特徵快取'}，共 {len(result[0]):,} 張影像")
        console.message("開始檢索，距離計算每完成一次就更新進度")
        return result

    def distance(features, nq, method):
        nonlocal repeat, label, started
        if repeat == 0:
            candidates = protocols_by_size.get((nq, len(features) - nq), [])
            protocol = candidates[0] if len(candidates) == 1 else f"Q{nq}/G{len(features) - nq}"
            label = f"{names[method]} {protocol} 距離計算"
            started = time.monotonic()
        result = original_distance(features, nq, method)
        repeat += 1
        return result

    def report():
        if repeat:
            # The evaluator calls pulse after it closes each timed distance sample.
            console.progress(label, repeat, 3, started, force=True)
        if pulse:
            pulse()

    def score(distances, ids, cameras, nq):
        nonlocal repeat
        console.message(f"{label.removesuffix(' 距離計算')} 正在評分")
        result = original_score(distances, ids, cameras, nq)
        repeat = 0
        return result

    console.message(f"{spec['id']} E120 正式測試，核對切分並載入模型")
    # Apply display hooks only for this foreground call. The original evaluator owns the
    # immutable lock, cache validation, scoring, and atomic result commits.
    try:
        with (patch.object(reid_data, "build_reid_test_loader", loader),
              patch.object(evaluation, "extract", extract),
              patch.object(evaluation, "distance", distance),
              patch.object(evaluation, "score", score)):
            result = run(spec, folder, root, weight, lock, train, public=public, pulse=report)
    finally:
        console.finish()
    console.message(f"正式測試已完成，結果目錄 {folder}")
    return result
