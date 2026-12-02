"""Locked official-split evaluation with one feature extraction per image."""
import json
from pathlib import Path
import platform
from statistics import median
import time

import numpy as np
import torch

from .datasets import test_manifest
from .model import build, resolved
from .registry import now
from .settings import Blocked
from .spec import METHODS, ROOT, digest, put, read, sha

def l2(features):
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise Blocked("Cannot normalize empty or nonfinite features")
    return features / norms

def alpha_qe(features, nq, chunk=128):
    gallery = features[nq:]
    expanded = np.empty_like(gallery)
    for start in range(0, len(gallery), chunk):
        scores = gallery[start:start+chunk] @ gallery.T
        # Preserve the pinned implementation's k+1 gallery neighbors, including self.
        neighbors = np.argsort(-scores, axis=1)[:, :3]
        weight = np.take_along_axis(scores, neighbors, 1).clip(0)**3
        expanded[start:start+len(scores)] = l2((weight[..., None] * gallery[neighbors]).sum(1))
    queries = features[:nq]
    scores = queries @ expanded.T
    neighbors = np.argsort(-scores, axis=1)[:, :2]
    weight = np.take_along_axis(scores, neighbors, 1).clip(0)**3
    return np.concatenate((l2(queries + (weight[..., None] * expanded[neighbors]).sum(1)), expanded))

def evaluator_sha():
    from fastreid.evaluation import rank
    from fastreid.utils import compute_dist
    from . import model, srcps
    from fastreid.modeling.backbones import vision_transformer_multiview_ViSA as backbone
    from fastreid.modeling.meta_arch import baseline_multi_view_ViSA as architecture
    sources = [__file__, rank.__file__, compute_dist.__file__, model.__file__, srcps.__file__,
               backbone.__file__, architecture.__file__]
    sources.extend(Path(__file__).with_name(name) for name in ("dmgf_v2.py", "dmgf_depth.py"))
    return digest([sha(path) for path in sources])

def checkpoint_proof(folder, spec, run_id, checkpoint_name="E120.pth", proof_name="E120.manifest.json"):
    path = folder/checkpoint_name
    proof = read(folder/proof_name, {})
    identity = read(folder / "identity.json", {})
    train = read(folder / "train_manifest.json", {})
    if (not path.is_file() or proof.get("epoch") != 120 or proof.get("identity") != identity
            or proof.get("step") != 120*train.get("steps_per_epoch", -1)
            or digest({key: value for key, value in train.items() if key != "sha256"}) != train.get("sha256")
            or identity.get("manifest_sha") != train.get("sha256") or identity.get("id") != spec["id"]
            or identity.get("run_id", run_id) != run_id
            or identity.get("spec_sha") != digest(spec) or sha(path) != proof.get("sha256")):
        raise Blocked("No verified E120 checkpoint for this run and spec")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if identity.get("source") == "external":
        # An external E120 carries its model and a link to the original checkpoint, not this
        # workspace's resumable trainer state (see visa_workspace/external.py).
        required = {"model", "source_checkpoint_sha256"}
        if (spec["frozen"] or payload.get("source_checkpoint_sha256") != identity.get("source_checkpoint_sha256")
                or not read(folder/"provenance.json", {}).get("external")):
            raise Blocked("External E120 lacks its original checkpoint link or provenance")
    else:
        required = {"model", "optimizer", "lr_sched", "warmup_sched", "grad_scaler", "random_state", "sampler_seed"}
    if (not required <= payload.keys() or not payload.get("model") or payload.get("identity") != identity
        or payload.get("epoch") != 120 or payload.get("step") != proof["step"]):
        raise Blocked("E120 payload must contain the original complete training state")
    if spec["frozen"]:
        audit = read(folder/"frozen_parameters.json", {})
        if not audit.get("parameters") or audit != proof.get("frozen") or audit != payload.get("frozen"):
            raise Blocked("E120 and the original Frozen optimizer evidence disagree")
    return path, dict(experiment_id=spec["id"], run_id=run_id, epoch=120, step=proof["step"],
                      weight_sha=proof["sha256"], evaluator_sha=evaluator_sha(), methods=list(METHODS),
                      protocols=spec["protocols"], spec_sha=digest(spec), identity=identity), train

def device_info():
    return dict(gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
                os=platform.platform(), cpu=platform.processor(), torch=str(torch.__version__),
                cuda=torch.version.cuda)

@torch.inference_mode()
def load_model(spec, identity, weight, public=False, device="cuda"):
    cfg = resolved(spec, classes=identity["num_classes"], device=device)
    model = build(spec, cfg)
    if weight.suffix == ".safetensors":
        from safetensors.torch import load_file
        model.load_state_dict(load_file(str(weight)), strict=True)
    else:
        state = torch.load(weight, weights_only=True, map_location="cpu")
        model.load_state_dict(state if public else state["model"], strict=True)
    return model.eval(), cfg

@torch.inference_mode()
def extract(model, cfg, root, test, cache, key, pulse=None):
    from fastreid.data import build_reid_test_loader
    from fastreid.data.common import CommDataset
    from fastreid.data.transforms import build_transforms
    unique = {}
    for items in test["protocols"].values():
        for path, pid, camera, view in items["query"] + items["gallery"]:
            # Protocols can remap camera IDs for scoring. Embeddings use the physical camera.
            previous = unique.get(path)
            if previous and previous[-1] != view:
                raise Blocked("Test protocols disagree on view metadata")
            unique.setdefault(path, (str(root / path), pid, physical_camera(test["dataset"], path), view))
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as arrays:
            if str(arrays["key"]) == key and arrays["paths"].tolist() == list(unique):
                return dict(zip(unique, arrays["features"], strict=True)), float(arrays["seconds"])
        raise Blocked("Feature cache provenance differs")
    transform = build_transforms(cfg, is_train=False)
    if hasattr(model.backbone, "dmgf"):
        from .dmgf_depth import DepthDataset
        data = DepthDataset(list(unique.values()), transform, model.workspace_depth_db, root, relabel=False)
    else:
        data = CommDataset(list(unique.values()), transform, relabel=False)
    loader, _ = build_reid_test_loader(data, cfg.TEST.IMS_PER_BATCH, 0, num_workers=0)
    features = []
    start = time.monotonic()
    for batch in loader:
        features.append(model(batch).detach().cpu().float())
        if pulse:
            pulse()
    result = torch.cat(features).numpy()
    if not np.isfinite(result).all():
        raise Blocked("Nonfinite test features")
    elapsed = time.monotonic()-start
    temp = cache.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, key=key, paths=list(unique), features=result, seconds=elapsed)
    temp.replace(cache)
    return dict(zip(unique, result, strict=True)), elapsed

def physical_camera(dataset, path):
    name = Path(path).name
    if dataset == "CARGO":
        return int(name.split("_", 1)[0][3:])-1
    import re
    camera = int(re.search(r"_c([-\d]+)", name).group(1))
    return camera - (camera > 10)

def distance(features, nq, method):
    from fastreid.utils.compute_dist import build_dist
    if method == "alpha_qe":
        features = alpha_qe(l2(features), nq)
    vectors = torch.from_numpy(features)
    plain = build_dist(vectors[:nq], vectors[nq:], "cosine")
    if method == "reranking":
        # Same normalization and Jaccard/cosine mixture as pinned ReIDEvaluator.
        norm = torch.nn.functional.normalize(vectors, dim=1)
        rerank = build_dist(norm[:nq], norm[nq:], metric="jaccard", k1=20, k2=6)
        return .7 * rerank + .3 * plain
    return plain

def score(distances, ids, cameras, nq):
    from fastreid.evaluation.rank import evaluate_rank
    cmc, ap, _ = evaluate_rank(distances, ids[:nq], ids[nq:], cameras[:nq], cameras[nq:],
                               max_rank=1, use_cython=False)
    return dict(rank1_pct=float(cmc[0])*100, map_pct=float(np.mean(ap))*100, n_valid_query=len(ap))

def evaluate(spec, folder, root, weight, lock, train, public=False, pulse=None):
    from .train import device_writer
    with device_writer():
        return _evaluate(spec, folder, root, weight, lock, train, public, pulse)

def _evaluate(spec, folder, root, weight, lock, train, public, pulse):
    from fastreid.data import build as data_build
    from .train import SyncLoader
    data_build.DataLoaderX = SyncLoader
    test = test_manifest(spec, root, train)
    if test["sha256"] != lock.get("test_split_sha"):
        raise Blocked("Official test manifest differs from the immutable evaluation lock")
    put(folder/"test_summary.json", dict(split_sha=test["sha256"], protocols={
        protocol: dict(n_query=len(rows["query"]), n_gallery=len(rows["gallery"]),
                       n_valid_query=rows["valid_queries"])
        for protocol, rows in test["protocols"].items()}))
    config_hash = lock["identity"]["resolved_config_sha"]
    identity = dict(experiment_id=spec["id"], model_id=spec["model_id"], run_id=lock["run_id"],
                    dataset=spec["dataset"], group_ids=[spec["group"]], epoch=120, split="official_test",
                    global_step=lock["step"], seed=spec["seed"], code_sha=lock["identity"]["code_sha"],
                    resolved_config_sha=config_hash, split_sha=test["sha256"], checkpoint_sha=lock["weight_sha"],
                    evaluator_sha=lock["evaluator_sha"], source_kind="official", verification_level="raw")
    cache_inputs = []
    if spec.get("dmgf"):
        from .dmgf_depth import prepare_cache
        keys = {row[0] for split in test["protocols"].values() for row in (*split["query"], *split["gallery"])}
        def announce(msg):
            print(f"[{now()}] {msg}", flush=True)
            if pulse:
                pulse()
        depth_db, depth_sha = prepare_cache(spec["dataset"], root, "official_test", test["sha256"],
                                            keys, notify=announce)
        cache_inputs.append(depth_sha)
        proof = dict(sha256=depth_sha, split_sha=test["sha256"])
        proof_path = folder/"test_depth_cache.json"
        if proof_path.is_file() and read(proof_path) != proof:
            raise Blocked("DMGF test depth differs from the original evaluation inputs")
        put(proof_path, proof)
        identity["test_depth_sha"] = depth_sha
    model, cfg = load_model(spec, lock["identity"], weight, public=public)
    if spec.get("dmgf"):
        model.workspace_depth_db = depth_db
    features, seconds = extract(model, cfg, root, test, folder/"features.npz",
                                digest([identity, cfg.dump(), sha(weight), *cache_inputs]), pulse)
    hardware = device_info()
    costs = read(folder / "postproc_cost.json", {})
    for method in METHODS:
        path = folder/f"{method}.json"
        by_protocol = {r["protocol"]: r for r in read(path, [])
                       if all(r.get(key) == value for key,value in identity.items())}
        for proto, values in test["protocols"].items():
            if proto in by_protocol and f"{method}/{proto}" in costs:
                continue
            queries, galleries = values["query"], values["gallery"]
            nq = len(queries)
            rows = queries+galleries
            data = np.stack([features[r[0]] for r in rows])
            pids = np.asarray([r[1] for r in rows])
            cameras = np.asarray([r[2] for r in rows])
            times = []
            for _ in range(3):
                start = time.monotonic()
                distances = distance(data, nq, method)
                times.append(time.monotonic()-start)
                if pulse:
                    pulse()
            result = score(distances, pids, cameras, nq)
            if result["n_valid_query"] != values["valid_queries"]:
                raise Blocked("Valid query count differs from official exclusion")
            row = dict(identity, **result, protocol=proto, postproc=method, n_query=nq, n_gallery=len(galleries),
                       hardware_id=digest(hardware), timestamp=now(), extraction_seconds=seconds)
            costs[f"{method}/{proto}"] = dict(samples_seconds=times, median_seconds=median(times),
                                             hardware=hardware, n_query=nq, n_gallery=len(galleries),
                                             checkpoint_sha=lock["weight_sha"], feature_dimension=data.shape[1])
            by_protocol[proto] = row
            put(path, list(by_protocol.values()))
            put(folder / "postproc_cost.json", costs)
    put(folder / "evaluation_identity.json", dict(identity, test_manifest_sha=test["sha256"]))
