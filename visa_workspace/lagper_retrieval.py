"""Run the fixed LAGPeR E20-selected profile from a verified E120 feature cache."""
import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import re
import sys
from threading import Event, Thread
import time
import warnings

from .console import timestamp
from .settings import Blocked
from .spec import ROOT, SPECS, digest, put, read, sha

PROFILE = ROOT / "protocols/lagper-retrieval-e20-v1.json"
METHODS = ("alpha_qe", "reranking")
PROTOCOLS = ("AG", "GA", "GAG")
LEGACY_EVALUATOR = "d0be9f39f3104084deaed9c6d13b8a25e7f16122747a4eef2c03b783c1cfd727"


def announce(message):
    print(f"[{timestamp()}] {message}", flush=True)


@contextmanager
def heartbeat(label):
    done = Event()
    start = time.monotonic()

    def pulse():
        while not done.wait(30):
            announce(f"{label} | 計算中，已用 {time.monotonic()-start:.0f}s")

    worker = Thread(target=pulse, daemon=True)
    worker.start()
    try:
        yield
    finally:
        done.set()
        worker.join()


def expand(features, nq, k, alpha, progress=None):
    import numpy as np
    from .evaluation import l2

    features = l2(features)
    query, gallery = features[:nq], features[nq:]
    expanded = np.empty_like(gallery)
    for start in range(0, len(gallery), 128):
        scores = gallery[start:start+128] @ gallery.T
        indices = np.argsort(-scores, axis=1)[:, :k+1]
        weights = np.take_along_axis(scores, indices, 1).clip(0)**alpha
        expanded[start:start+len(scores)] = l2((weights[..., None] * gallery[indices]).sum(1))
        if progress:
            progress(start+len(scores), len(gallery))
    scores = query @ expanded.T
    indices = np.argsort(-scores, axis=1)[:, :k]
    weights = np.take_along_axis(scores, indices, 1).clip(0)**alpha
    return np.concatenate((l2(query + (weights[..., None] * expanded[indices]).sum(1)), expanded))


def retrieval(features, nq, method, params, progress=None):
    import torch
    from fastreid.utils.compute_dist import build_dist

    if method == "alpha_qe":
        features = expand(features, nq, **params, progress=progress)
    vectors = torch.from_numpy(features)
    plain = build_dist(vectors[:nq], vectors[nq:], metric="cosine")
    if method == "alpha_qe":
        return plain
    normal = torch.nn.functional.normalize(vectors, dim=1)
    jaccard = build_dist(normal[:nq], normal[nq:], metric="jaccard", k1=params["k1"], k2=params["k2"])
    return (1-params["lambda"])*jaccard + params["lambda"]*plain


def find_run(workspace, key, run_id):
    base = workspace / ".local/runs" / key
    if run_id and not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise Blocked("Invalid run ID.")
    choices = [base / run_id] if run_id else sorted(base.glob("*"))
    eligible = [p for p in choices if (p/"E120.manifest.json").is_file()
                and (p/"evaluation_identity.json").is_file() and (p/"features.npz").is_file()]
    if len(eligible) != 1:
        raise Blocked(f"{key}: 找不到唯一已完成原始評估、且具有 E120 證明和 features.npz 的 run。"
                      "請先按原流程完成評估，或用 --run-id 選定已有的 run。")
    return eligible[0]


def cache_identity(spec, record, identity, weight_sha):
    from .model import resolved

    cfg = resolved(spec, classes=identity["num_classes"], device="cuda")
    if record["evaluator_sha"] == LEGACY_EVALUATOR:
        # This field was added after the first L-R0 run. Only the cache digest uses the prior schema.
        cfg.defrost()
        cfg.SOLVER.pop("VIEW_TOKEN_LR_FACTOR", None)
        cfg.freeze()
    body = {k: v for k, v in record.items() if k != "test_manifest_sha"}
    return digest([body, cfg.dump(), weight_sha])


def prepared(workspace, spec, folder, profile):
    import numpy as np
    import yaml
    from . import datasets, evaluation
    from .settings import dataset_inputs

    record = read(folder/"evaluation_identity.json")
    weight, proof, train = evaluation.checkpoint_proof(folder, spec, folder.name)
    identity = proof["identity"]
    expected = dict(experiment_id=spec["id"], model_id=spec["model_id"], run_id=folder.name,
                    dataset="LAGPeR", epoch=120, split="official_test", checkpoint_sha=proof["weight_sha"],
                    global_step=proof["step"], code_sha=identity["code_sha"],
                    resolved_config_sha=identity["resolved_config_sha"])
    if any(record.get(k) != v for k, v in expected.items()):
        raise Blocked("E120 and original evaluation identity disagree.")
    if record["evaluator_sha"] not in (LEGACY_EVALUATOR, proof["evaluator_sha"]):
        raise Blocked("Original feature-cache evaluator is unsupported by this runner.")
    prior_lock = read(folder/"verification.json", {}).get("lock")
    if prior_lock:
        for field, key in (("evaluator_sha", "evaluator_sha"), ("weight_sha", "checkpoint_sha"),
                           ("test_split_sha", "split_sha"), ("run_id", "run_id")):
            if prior_lock.get(field) != record[key]:
                raise Blocked("The original test allowlist and cache identity disagree.")
    # Check the actual trained expert Top-K independently of αQE neighbor k.
    resolution = yaml.safe_load((folder/"resolved.yaml").read_text(encoding="utf-8-sig"))
    if resolution["MODEL"]["BACKBONE"]["TOP_K"] != spec["expert_top_k"]:
        raise Blocked("The trained Expert Top-K differs from the experiment ID.")
    local = yaml.safe_load((workspace/"local.yaml").read_text(encoding="utf-8-sig"))
    root, _ = dataset_inputs(spec, local)
    test = datasets.test_manifest(spec, root, train)
    if test["sha256"] != record["split_sha"] or test["sha256"] != record["test_manifest_sha"]:
        raise Blocked("The current official test split differs from the original evaluation.")
    paths = list(dict.fromkeys(r[0] for p in test["protocols"].values() for r in p["query"]+p["gallery"]))
    cache = folder/"features.npz"
    cache_sha = sha(cache)
    with np.load(cache, allow_pickle=False) as arrays:
        key = str(arrays["key"])
        if key != cache_identity(spec, record, identity, proof["weight_sha"]) or arrays["paths"].tolist() != paths:
            raise Blocked("Feature-cache digest or path order differs from the pinned evaluation.")
        vectors = arrays["features"]
    if vectors.dtype != np.float32 or vectors.shape != (len(paths), 1536) or not np.isfinite(vectors).all():
        raise Blocked("Invalid cached E120 embeddings.")
    originals = {m: read(folder/f"{m}.json", []) for m in METHODS}
    for method, rows in originals.items():
        if {x["protocol"] for x in rows} != set(PROTOCOLS) or len(rows) != len(PROTOCOLS) or any(
                row.get("postproc") != method or row.get("checkpoint_sha") != proof["weight_sha"]
                or row.get("evaluator_sha") != record["evaluator_sha"] or row.get("split_sha") != test["sha256"]
                for row in rows):
            raise Blocked(f"Original locked results for {method} are missing or differ from this run.")
    lock = dict(expected, profile_id=profile["id"], profile_sha=sha(PROFILE), evaluator_sha=proof["evaluator_sha"],
                original_evaluator_sha=record["evaluator_sha"], runner_sha=sha(__file__),
                feature_sha=cache_sha, original_feature_key=key, test_split_sha=test["sha256"],
                expert_top_k=spec["expert_top_k"], methods=list(METHODS), protocols=list(PROTOCOLS))
    return lock, test["protocols"], dict(zip(paths, vectors, strict=True)), originals


def run(args):
    import numpy as np
    import torch
    from .evaluation import score

    workspace = args.workspace.resolve(strict=True)
    spec = SPECS[args.id]
    profile = read(PROFILE)
    folder = find_run(workspace, args.id, args.run_id)
    announce(f"{args.id} | 核對 E120、Expert Top-K={spec['expert_top_k']}、官方 split 與既有特徵快取")
    lock, protocols, features, originals = prepared(workspace, spec, folder, profile)
    output = workspace/".local/retrieval"/profile["id"]/args.id/folder.name
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output/"eval_lock.json"
    if lock_path.exists() and read(lock_path) != lock:
        raise Blocked(f"Existing result lock differs at {lock_path}. Preserve it before evaluating a new version.")
    put(lock_path, lock)
    announce(f"{len(features):,} 張 E120 特徵已核對，AG／GA／GAG")
    if args.preflight:
        announce(f"前置檢查通過 | {lock_path}")
        return 0
    result_path = output/"results.json"
    report = read(result_path, dict(lock=lock, parameters=profile["parameters"], rows={}))
    if report["lock"] != lock or report["parameters"] != profile["parameters"]:
        raise Blocked("Partial results disagree with the newly verified lock.")
    expected_keys = {f"{p}/{m}" for p in PROTOCOLS for m in METHODS}
    if not set(report["rows"]) <= expected_keys:
        raise Blocked("Unexpected evaluation records.")
    for p in PROTOCOLS:
        data = protocols[p]
        rows = data["query"]+data["gallery"]
        nq = len(data["query"])
        vectors = np.stack([features[row[0]] for row in rows])
        pids, cams = (np.asarray([row[i] for row in rows]) for i in (1, 2))
        for method in METHODS:
            key = f"{p}/{method}"
            old = next(r for r in originals[method] if r["protocol"] == p)
            label = f"{p} {method}"
            params = profile["parameters"][method]
            if key not in report["rows"]:
                announce(f"[{len(report['rows'])}/6] {label} | 開始")
                start = time.monotonic()
                last = [start]
                def progress(done, total):
                    now = time.monotonic()
                    if done == total or now-last[0] > 15:
                        filled = round(16*done/total)
                        announce(f"{label} [{'='*filled}{'-'*(16-filled)}] {done:,}/{total:,}")
                        last[0] = now
                with heartbeat(label), torch.inference_mode():
                    distances = retrieval(vectors, nq, method, params, progress)
                    elapsed = time.monotonic()-start
                    result = score(distances, pids, cams, nq)
                    del distances
                if result["n_valid_query"] != data["valid_queries"] or any(
                    not math.isfinite(result[k]) or not 0 <= result[k] <= 100.00001 for k in ("rank1_pct", "map_pct")
                ):
                    raise Blocked(f"{key} | invalid result or query count")
                report["rows"][key] = dict(result, protocol=p, method=method, params=params,
                    n_query=nq, n_gallery=len(data["gallery"]), postprocessing_seconds=elapsed,
                    previous={x: old[x] for x in ("rank1_pct", "map_pct")},
                    delta_pp={x: result[x]-old[x] for x in ("rank1_pct", "map_pct")})
                put(result_path, report)
            row = report["rows"][key]
            filled = round(16*len(report["rows"])/6)
            announce(f"[{'='*filled}{'-'*(16-filled)}] {len(report['rows'])}/6 | {label} | "
                     f"R1 {row['rank1_pct']:.2f} | mAP {row['map_pct']:.2f}")
    report["complete"] = True
    put(result_path, report)
    announce(f"完成 | {result_path}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--id", default="L-R0", choices=[s["id"] for s in SPECS.values() if s["dataset"] == "LAGPeR"])
    parser.add_argument("--run-id")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message=r"Cython rank evaluation .* is unavailable.*",
                            category=UserWarning, module=r"fastreid\.evaluation\.rank")
    try:
        return run(args)
    except KeyboardInterrupt:
        announce("已中止。重跑會接續已存檔的協議。")
        return 130
    except (Blocked, FileNotFoundError) as exc:
        announce(f"停止 | {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
