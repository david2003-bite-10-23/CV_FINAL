"""Read-only F15 checkpoint byte comparison for both archived Frozen ViSA runs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from safetensors import safe_open

from ..artifacts import download
from ..settings import Blocked, inputs
from ..spec import ROOT, SPECS, put, sha


ARCHIVES = (
    ("5bb88eec64929e6e06fed16e4dec03d2e08c0ab0", "C-Z-PV8", "867ff53a0dc24c11926d2a793679628e"),
    ("8ab20edc539e8995f47949dbe46be1fe790a143c", "L-Z-PV8", "21ddc99fe387469497eece8975de6da3"),
)

def teacher_key(name):
    if name.startswith("backbone.b1.0."):
        return "blocks.11." + name.removeprefix("backbone.b1.0.")
    if name.startswith("backbone.b1.1."):
        return "norm." + name.removeprefix("backbone.b1.1.")
    return name.removeprefix("backbone.base.")


def inspect_ranges(ref, key, run, local, parts):
    """Read only complete tensor ranges. A partial file cannot verify the export SHA."""
    directory = f"{key}/{run}"
    proof = evidence(ref, directory, "hf.json")
    prefix = parts/"cargo.safetensors"
    regions = [(0, prefix.stat().st_size, prefix)]
    for file in sorted(parts.glob("cargo-*.chunk")):
        _, start, end = file.stem.split("-")
        start, end = int(start), int(end)+1
        if file.stat().st_size == end-start:
            regions.append((start, end, file))
    with prefix.open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        if not 0 < header_size < 10_000_000:
            raise Blocked("Invalid safetensors header")
        header = json.loads(stream.read(header_size))
    _, teacher_path, _ = inputs(SPECS[key], local)
    teacher = torch.load(teacher_path, map_location="cpu", weights_only=True)
    frozen = evidence(ref, directory, "frozen_parameters.json")["parameters"]
    findings, task = {}, {}
    for name, item in header.items():
        if name not in frozen and not name.startswith(("heads.", "backbone.base.view_token_")):
            continue
        if item["dtype"] != "F32":
            continue
        start, end = (value+8+header_size for value in item["data_offsets"])
        for low, high, file in regions:
            if low <= start and end <= high:
                with file.open("rb") as stream:
                    stream.seek(start-low)
                    values = np.frombuffer(stream.read(end-start), dtype="<f4").reshape(item["shape"])
                if name in frozen:
                    expected = teacher[teacher_key(name)].numpy()
                    findings[name] = np.array_equal(values, expected)
                else:
                    task[name] = dict(finite=bool(np.isfinite(values).all()), nonzero=int(np.count_nonzero(values)))
                break
    return dict(status="BLOCKED_AUDIT", export_sha_verified=False, expected_bytes=proof["bytes"],
        covered_range_bytes=sum(end-start for start,end,_ in regions), frozen_total=len(frozen),
        frozen_compared=len(findings), frozen_mismatches=[n for n,v in findings.items() if not v], task=task)


def evidence(ref, directory, name):
    return json.loads(subprocess.check_output(["git", "show", f"{ref}:results/runs/{directory}/{name}"],
                                              cwd=ROOT, text=True, encoding="utf-8"))


def audit(ref, key, run, local, weight=None):
    directory = f"{key}/{run}"
    proof = evidence(ref, directory, "hf.json")
    manifest = evidence(ref, directory, "frozen_parameters.json")
    groups = evidence(ref, directory, "optimizer_groups.json")
    plain = evidence(ref, directory, "plain.json")
    _, teacher, _ = inputs(SPECS[key], local)
    teacher = torch.load(teacher, map_location="cpu", weights_only=True)
    path = weight or download(proof)
    if path.stat().st_size != proof["bytes"] or sha(path) != proof["sha256"]:
        raise Blocked("Frozen export bytes do not match the archived receipt")
    original = hashlib.sha256()
    mismatches, unavailable = [], []
    frozen = manifest["parameters"]
    mode = {"backbone.base.view_token_sky", "backbone.base.view_token_ground"}
    lr = {name: g["lr"] for g in groups for name in g["names"]}
    if set(frozen) & lr.keys() or any(lr.get(name) != .0016 for name in mode):
        raise Blocked("The historical optimizer violates encoder exclusion or View Token LR")
    with safe_open(path, framework="pt", device="cpu") as state:
        for name in sorted(frozen):
            key_in_teacher = teacher_key(name)
            if name not in state.keys() or key_in_teacher not in teacher:
                unavailable.append(name)
                continue
            param = state.get_tensor(name)
            original.update(name.encode())
            original.update(param.contiguous().numpy().tobytes())
            if list(param.shape) != frozen[name] or not torch.equal(param, teacher[key_in_teacher]):
                mismatches.append(name)
        bn = {}
        for name in state.keys():
            if name.endswith(("running_mean", "running_var")):
                p = state.get_tensor(name)
                bn[name] = dict(finite=bool(p.isfinite().all()), min=float(p.min()), max=float(p.max()),
                                zeros=int((p == 0).sum()))
    return dict(status="BLOCKED_AUDIT", checkpoint_sha256=proof["checkpoint_sha"], export_sha256=proof["sha256"],
                training_code=proof["code_commit"], archive_commit=ref, run=run, frozen_tensors=len(frozen),
                published_frozen_hash=manifest["sha256"], computed_export_frozen_hash=original.hexdigest(),
                byte_equal=not mismatches and not unavailable and original.hexdigest() == manifest["sha256"],
                mismatches=mismatches, missing_keys=unavailable, bn_statistics=bn,
                original_plain={r["protocol"]: [r["rank1_pct"],r["map_pct"]] for r in plain},
                pending=("Exact historical evaluator replay, independent feature health, and controlled historical smoke"))


def replay(ref, key, run, local, weight, folder):
    """Re-run archived Plain only, with its original evaluator and ordered manifest."""
    from ..datasets import test_manifest, train_manifest
    from ..evaluation import distance, evaluator_sha, extract, load_model, score
    from ..train import SyncLoader, device_writer, require_cuda
    from fastreid.data import build as data_build

    directory = f"{key}/{run}"
    archive = evidence(ref, directory, "evaluation_identity.json")
    if evaluator_sha() != archive["evaluator_sha"]:
        raise Blocked("The imports do not reproduce the archived evaluator SHA")
    spec = SPECS[key]
    root, _, steps = inputs(spec, local)
    train = train_manifest(spec, root, steps)
    test = test_manifest(spec, root, train)
    if test["sha256"] != archive["test_manifest_sha"]:
        raise Blocked("The official manifest differs from the archived test protocol")
    data_build.DataLoaderX = SyncLoader
    rank = 0
    def pulse():
        nonlocal rank
        rank += 1
        if rank == 1 or rank % 40 == 0:
            print(f"Historical CARGO E120 Plain | extracted {rank} batches", flush=True)

    require_cuda()
    with device_writer():
        model, cfg = load_model(spec, {"num_classes": train["identities"]}, weight)
        provenance = "|".join([sha(weight), test["sha256"], evaluator_sha(), cfg.dump()])
        features, seconds = extract(model, cfg, root, test, folder/"cargo_archive_features.npz",
                                    hashlib.sha256(provenance.encode()).hexdigest(), pulse)
    matrix = np.stack(list(features.values()))
    norms = np.linalg.norm(matrix, axis=1)
    original = {row["protocol"]:row for row in evidence(ref, directory, "plain.json")}
    outputs = {}
    for protocol, rows in test["protocols"].items():
        pairs = rows["query"]+rows["gallery"]
        result = score(distance(np.stack([features[r[0]] for r in pairs]), len(rows["query"]), "plain"),
                       np.asarray([r[1] for r in pairs]), np.asarray([r[2] for r in pairs]), len(rows["query"]))
        if result["n_valid_query"] != rows["valid_queries"] or result["n_valid_query"] != original[protocol]["n_valid_query"]:
            raise Blocked(f"Historical valid query count differs: {protocol}")
        outputs[protocol] = dict(result, archived_rank1=original[protocol]["rank1_pct"],
                                 archived_map=original[protocol]["map_pct"])
    health = {name: feature_stats(matrix[::max(1, len(matrix)//1024), window])
              for name, window in (("native_concat", slice(None)), ("INV_BN", slice(None, 768)),
                                   ("local_BN", slice(768, None)))}
    put(folder/"feature_health.json", dict(historical_e120=health, unique_paths=len(features), sample="ordered stride"))
    return dict(status="BLOCKED_AUDIT", evaluator_sha=evaluator_sha(), manifest_sha=test["sha256"],
        feature_seconds=seconds, feature_shape=list(matrix.shape), zero_norm=int((norms==0).sum()),
        min_norm=float(norms.min()), max_norm=float(norms.max()), outputs=outputs)


def feature_stats(matrix):
    norms = np.linalg.norm(matrix, axis=1)
    centered = matrix-matrix.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    power = singular.astype(np.float64)**2
    entropy = power[power>0] / max(power.sum(), 1e-30)
    unit = matrix/np.maximum(norms[:, None], 1e-12)
    count = len(unit)
    return dict(rows=count, dimensions=matrix.shape[1], zero_norm=int((norms==0).sum()),
                mean_std=float(matrix.std(axis=0).mean()), effective_rank=float(np.exp(-np.sum(entropy*np.log(entropy))))
                if len(entropy) else 0., unique_exact=len(np.unique(matrix, axis=0)),
                mean_cosine=float((np.square(unit.sum(0)).sum()-np.square(unit).sum())/(count*(count-1))))


def train_feature_probe(ref, key, run, local, weight, folder):
    from collections import defaultdict
    from torch.utils.data import DataLoader
    from fastreid.data.build import fast_batch_collator
    from fastreid.data.common import CommDataset
    from fastreid.data.transforms import build_transforms
    from ..datasets import train_manifest
    from ..evaluation import distance, evaluator_sha, load_model, physical_camera, score

    archive = evidence(ref, f"{key}/{run}", "evaluation_identity.json")
    if evaluator_sha() != archive["evaluator_sha"]:
        raise Blocked("The imports do not reproduce the archived evaluator SHA")
    fixture = np.array([[1., 0.], [0., 1.], [-1., 0.], [1., 0.], [.8, .2], [0., 1.], [.6, .4]], dtype=np.float32)
    rank = score(distance(fixture, 3, "plain"), np.array([1, 2, 3, 1, 1, 2, 9]),
                 np.array([0, 0, 0, 0, 1, 1, 1]), 3)
    if rank != {"rank1_pct":100., "map_pct":100., "n_valid_query":2}:
        raise Blocked(f"Archived evaluator fails hand-computed same-camera/exclusion case: {rank}")
    put(folder/"evaluator_regression.json", dict(evaluator_sha=evaluator_sha(), fixture=rank,
        verifies=["ascending cosine distance", "same PID and camera exclusion", "no-positive query exclusion"]))
    spec = SPECS[key]
    root, _, steps = inputs(spec, local)
    train = train_manifest(spec, root, steps)
    by_pid = defaultdict(lambda: defaultdict(list))
    for path, pid, _, view in train["rows"]:
        by_pid[pid][view].append((str(root/path), pid, physical_camera(spec["dataset"], path), view))
    rows = [row for views in [v for v in by_pid.values() if min(
        len(v.get("Aerial", [])), len(v.get("Ground", []))) >= 2][:8]
        for view in ("Aerial", "Ground") for row in views[view][:2]]
    if len(rows) != 32:
        raise Blocked("Insufficient balanced train-derived examples")
    model, cfg = load_model(spec, {"num_classes": train["identities"]}, weight, device="cpu")
    taps = defaultdict(list)

    def layer(name):
        def capture(_, __, output):
            taps[name+"_G"].append(output[:, 0].detach())
            taps[name+"_V"].append(output[:, 1].detach())
            taps[name+"_G_minus_V"].append((output[:, 0]-output[:, 1]).detach())
        return capture

    def head(name):
        def capture(_, args, output):
            taps[name+"_preBN"].append(args[0].flatten(1).detach())
            taps[name+"_postBN"].append(output.detach())
        return capture

    handles = [block.register_forward_hook(layer(f"block_{i:02d}")) for i, block in enumerate(
        [*model.backbone.base.blocks[:-1], model.backbone.b1], start=1)]
    handles += [model.heads.register_forward_hook(head("INV")),
                model.local_heads.register_forward_hook(head("local"))]
    transform = build_transforms(cfg, is_train=False)
    loader = DataLoader(CommDataset(rows, transform, relabel=False), batch_size=8,
                        collate_fn=fast_batch_collator, shuffle=False)
    try:
        with torch.inference_mode():
            for batch in loader:
                taps["native_concat"].append(model(batch).detach())
    finally:
        for handle in handles:
            handle.remove()
    labels = np.asarray([row[1] for row in rows])
    views = np.asarray([row[3] for row in rows])
    pos = (labels[:, None] == labels) & (views[:, None] != views)
    neg = (labels[:, None] != labels) & (views[:, None] != views)
    result = {}
    for name, batches in taps.items():
        matrix = torch.cat(batches).float().numpy()
        if not np.isfinite(matrix).all():
            raise Blocked(f"Nonfinite historical train-derived features: {name}")
        unit = matrix/np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        cosine = unit@unit.T
        result[name] = dict(feature_stats(matrix), same_pid_cross_view_cosine=float(cosine[pos].mean()),
                            different_pid_cross_view_cosine=float(cosine[neg].mean()))
    return dict(source="official_train", train_manifest_sha=train["sha256"], checkpoint_sha=sha(weight),
                strict_load=True, sample_rows=len(rows), sample_fingerprint=hashlib.sha256(
                    json.dumps(rows, ensure_ascii=False).encode()).hexdigest(), taps=result)


def control_train_feature_probe(ref, key, run, local, weight, folder):
    key, run = "C-F-PV8", "759a84b70f844310a6ca03af6dc79f74"
    ref = "8ab20edc539e8995f47949dbe46be1fe790a143c"
    proof = evidence(ref, f"{key}/{run}", "hf.json")
    if weight.stat().st_size != proof["bytes"] or sha(weight) != proof["sha256"]:
        raise Blocked("Normal control export does not match the same-evaluator historical receipt")
    result = train_feature_probe(ref, key, run, local, weight, folder)
    result["archived_plain"] = {row["protocol"]: [row["rank1_pct"],row["map_pct"]]
                                for row in evidence(ref, f"{key}/{run}", "plain.json")}
    return result


def historical_smoke(ref, key, run, local, weight, folder):
    from types import SimpleNamespace
    from fastreid.data import build as data_build
    from fastreid.solver import build_optimizer
    from fastreid.solver.build import build_lr_scheduler
    from fastreid.utils.env import seed_all_rng
    from fastreid.utils.events import EventStorage
    from ..datasets import train_manifest
    from ..model import build, frozen_names, hash_parameters, resolved
    from ..train import SyncLoader, Trainer, device_writer, require_cuda

    directory = f"{key}/{run}"
    spec = SPECS[key]
    root, initial, steps = inputs(spec, local)
    frozen_hash = evidence(ref, directory, "frozen_parameters.json")["sha256"]
    train = train_manifest(spec, root, steps)
    archived = evidence(ref, directory, "hf.json")
    if train["sha256"] != archived["lock"]["identity"]["manifest_sha"] or sha(initial) != archived["init_weight_sha"]:
        raise Blocked("Old train data or Teacher does not match the exact archived run")
    require_cuda()
    with device_writer():
        cfg = resolved(spec, initial, "cuda", 0, train["identities"])
        seed_all_rng(spec["seed"])
        model = build(spec, cfg).train()
        fixed = frozen_names(model)
        if hash_parameters(model, fixed) != frozen_hash:
            raise Blocked("Historical E0 encoder does not match the recorded Frozen hash")
        opt, _ = build_optimizer(cfg, model)
        scheduler = build_lr_scheduler(cfg, opt, steps)
        owners = {parameter.untyped_storage().data_ptr() for group in opt.param_groups for parameter in group["params"]}
        parameters = dict(model.named_parameters())
        if any(parameters[name].untyped_storage().data_ptr() in owners for name in fixed):
            raise Blocked("Historical optimizer storage overlaps the Frozen encoder")
        data_build.DataLoaderX = SyncLoader
        batch = next(iter(Trainer.build_train_loader(SimpleNamespace(spec=spec, data=train, root=root), cfg)))
        if len(batch["images"]) != 256 or set(batch["viewids"]) != {"Aerial", "Ground"}:
            raise Blocked("Historical gradient probe requires one native B256 mixed-view batch")
        prefixes = ("backbone.base.view_token_", "backbone.share_experts.", "backbone.sky_experts.",
                    "backbone.ground_experts.", "backbone.share_router.", "backbone.sky_router.",
                    "backbone.ground_router.", "backbone.share_gcn.", "heads.", "local_heads.")
        active = {n:p for n,p in parameters.items() if p.requires_grad and n.startswith(prefixes)}
        initial_values = {n: p.detach().cpu().clone() for n,p in active.items()}
        trained = []
        scaler = torch.amp.GradScaler("cuda")
        applied, records, gradients = [], [], {}
        with opt.register_step_post_hook(lambda *_: applied.append(True)), EventStorage() as storage:
            for i in range(16):
                storage.iter = i
                opt.zero_grad(set_to_none=False)
                with torch.amp.autocast("cuda"):
                    losses = model(dict(batch, images=batch["images"].clone()))
                scaler.scale(sum(losses.values())).backward()
                scaler.unscale_(opt)
                norms = {n: float(p.grad.float().norm()) for n,p in active.items() if p.grad is not None}
                old_count = len(applied)
                scaler.step(opt)
                scaler.update()
                if len(applied) != old_count:
                    trained.append({n: float(g.detach()) for n,g in losses.items()})
                    for n,g in norms.items():
                        if np.isfinite(g):
                            gradients[n] = max(g, gradients.get(n, 0.))
                    if "warmup_sched" in scheduler:
                        scheduler["warmup_sched"].step()
                if hash_parameters(model, fixed) != frozen_hash or any(parameters[n].grad is not None for n in fixed):
                    raise Blocked("Old frozen parameter changed or received gradients")
                records.append(dict(batch=i+1, scaler=scaler.get_scale(), applied=len(applied)))
                print(f"Historical Frozen E0 B256 | batches {i+1} | optimizer updates {len(applied)}/5", flush=True)
                if len(applied) >= 5:
                    break
        deltas = {n: bool((p.detach().cpu() != initial_values[n]).any()) for n,p in active.items()}
        coverage = {prefix: [n for n in active if n.startswith(prefix) and gradients.get(n, 0.) > 0 and deltas[n]]
                    for prefix in prefixes}
        if len(applied) < 5 or not all(coverage.values()) or not all(deltas.get(f"backbone.base.view_token_{v}")
                                                                    for v in ("sky", "ground")):
            raise Blocked("Historical optimizer did not exercise every requested branch")
    return dict(status="PASS", same_fixed_batch=True, historical_code=archived["code_commit"], batch=256,
                train_only=True, amp=True, ac=cfg.MODEL.BACKBONE.ACTIVATION_CHECKPOINTING, encoder_sha=frozen_hash,
                steps=records, losses_on_success=trained, grad_norms=gradients, parameter_updates=deltas,
                coverage={part:len(names) for part,names in coverage.items()})


def replay_from_worktree(worktree, settings, weight, folder, stage):
    program = """
import runpy, sys, torch, yaml
from pathlib import Path
source, settings, weight, folder = map(Path, sys.argv[1:5])
stage = sys.argv[5]
torch.set_num_threads(3)
ns = runpy.run_path(str(source), run_name='visa_workspace.final_v3.frozen_history')
with settings.open(encoding='utf-8') as stream:
    local = yaml.safe_load(stream)
result = ns[stage](*ns['ARCHIVES'][0], local, weight, folder)
ns['put'](folder/f'cargo_{stage}.json', result)
"""
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-u", "-c", program,
                    str(Path(__file__).resolve()), str(settings.resolve()), str(weight.resolve()), str(folder.resolve()), stage],
                   cwd=worktree, check=True)
    return json.loads((folder/f"cargo_{stage}.json").read_text(encoding="utf-8"))


def main():
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--cargo-export", type=Path)
    parser.add_argument("--lagper-export", type=Path)
    parser.add_argument("--cargo-ranges", type=Path)
    parser.add_argument("--cargo-only", action="store_true")
    parser.add_argument("--replay-cargo", type=Path, metavar="PINNED_EVALUATOR_WORKTREE")
    parser.add_argument("--probe-cargo-train", type=Path, metavar="PINNED_EVALUATOR_WORKTREE")
    parser.add_argument("--smoke-cargo-history", type=Path, metavar="PINNED_EVALUATOR_WORKTREE")
    parser.add_argument("--cargo-control-export", type=Path)
    args = parser.parse_args()
    local = yaml.safe_load(args.settings.read_text(encoding="utf-8"))
    out = ROOT/".local"/"v3-audit"/"frozen-history"
    receipt = out/"checkpoint_load_audit.json"
    results = json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else {}
    if args.cargo_ranges:
        results["C-Z-PV8-partial"] = inspect_ranges(*ARCHIVES[0], local, args.cargo_ranges)
        put(out/"cargo_partial_ranges.json", results["C-Z-PV8-partial"])
        return 1
    if args.cargo_control_export:
        if not args.probe_cargo_train:
            parser.error("--cargo-control-export requires --probe-cargo-train")
        replay_from_worktree(args.probe_cargo_train, args.settings, args.cargo_control_export, out,
                             "control_train_feature_probe")
        return 0
    worktree = args.replay_cargo or args.probe_cargo_train or args.smoke_cargo_history
    for ref, key, run in (ARCHIVES[:1] if args.cargo_only or worktree else ARCHIVES):
        try:
            override = args.cargo_export if key.startswith("C-") else args.lagper_export
            results[key] = audit(ref, key, run, local, override)
            put(out/"checkpoint_load_audit.json", results)
            if key.startswith("C-") and worktree:
                weight = override or download(evidence(ref, f"{key}/{run}", "hf.json"))
                stage = ("replay" if args.replay_cargo else
                         "train_feature_probe" if args.probe_cargo_train else "historical_smoke")
                results[key][stage] = replay_from_worktree(worktree, args.settings, weight, out, stage)
            print(key, "encoder bytes match:", results[key]["byte_equal"], flush=True)
        except Exception as exc:
            results[key] = dict(results.get(key, {}), status="BLOCKED_AUDIT", error=str(exc))
            print(key, "BLOCKED_AUDIT:", exc, flush=True)
        put(out/"checkpoint_load_audit.json", results)
    print(out/"checkpoint_load_audit.json")
    return int(any(value["status"] != "PASS" for value in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
