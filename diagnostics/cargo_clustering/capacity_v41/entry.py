"""Generate the ETGM v4.1 fixed Top-2 capacity report for all CARGO train images."""
import argparse
from collections import Counter
from contextlib import nullcontext
import gc
from importlib.metadata import version
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))

import numpy as np
from safetensors import safe_open
import torch
from threadpoolctl import threadpool_limits
import yaml

from inputs import GROUPS, MODELS, ROOT, WORK, extract, inventory, train_data
from progress import Progress
from run import cached_features
from visa_workspace.spec import digest, put, read, sha

from numerics import Blocks, reconstruction, routing, spherical, stats, top2, unit
from study import capacity, contingency, geometry, nearest, reference, stability
from output import publish
from runtime import controls, reuse_ab

MS = tuple(range(1, 17))
RATIO = 1.
SEED = 42


def coverage(rows, selected):
    records = []
    for group in GROUPS:
        for part in ("fit", "held"):
            keep = lambda row: row[4] == part and (group == "shared" or row[3].lower() == group)
            total = [r for r in rows if keep(r)]
            sample = [rows[i] for i in selected if keep(rows[i])]
            records.append(dict(group=group, split=part, expected_population=len(total),
                                sampled=len(sample), sample_pids=len({r[1] for r in sample}),
                                camera_count=dict(Counter(str(r[2]) for r in sample)),
                                view_count=dict(Counter(str(r[3]) for r in sample))))
    return records


def sources(args, rows, split):
    if args.cache_run == "none":
        return None, None, {}
    if not re.fullmatch(r"[0-9a-f]{16}", args.cache_run):
        raise ValueError("--cache-run must be a full cache run ID or none")
    folder = WORK / "full" / args.cache_run
    profile = read(folder / "run_manifest.json")
    if not profile:
        return None, None, {}
    if (digest(profile)[:16] != args.cache_run or profile["smoke"]
            or profile["row_sha"] != digest(rows) or profile["split"] != split
            or profile.get("inference") != "float32"
            or profile["sources"].get("inputs.py") != sha(HERE.parent / "inputs.py")
            or any(sha(ROOT / p) != value for p, value in profile["model_sources"].items())):
        raise ValueError("Cache identity differs from current split/model/transform; use --cache-run none for extraction")
    return folder, profile, read(folder / "inventory.json", {})


def audit(cid, info, split):
    e, epoch, _, _, expected, formal = MODELS[cid]
    weight = Path(info["weight_file"])
    config = weight.parent / ("resolved.yaml" if formal else "config.yaml")
    if (sha(config) != info["config_sha"] or sha(weight) != expected or info["file_sha"] != expected
            or info["experts"] != e or info["epoch"] != epoch or info["top_k"] != 2
            or not info["strict_load"] or info["status"] != "VERIFIED"):
        raise ValueError("Checkpoint/config identity mismatch")
    cfg = yaml.safe_load(config.read_text(encoding="utf-8-sig"))
    solver, solver_data, model = cfg["SOLVER"], cfg["DATALOADER"], cfg["MODEL"]
    backbone = model["BACKBONE"]
    warnings, unavailable = [], []
    if solver.get("IMS_PER_BATCH") != 256 or solver_data.get("NUM_INSTANCE") != 4:
        warnings.append("B256／4 instances per ID 未獲設定檔支持")
    if formal and info["training_sha"] != split["formal_train_sha"]:
        warnings.append("正式權重的訓練 manifest 與本機鎖定資料不同")
    if not formal and info["training_sha"] != split["split_sha"]:
        warnings.append("Pilot 訓練 split 與本機鎖定 split 不同")
    if info["view_lr"] != .0016:
        warnings.append(f"View Token LR 實際證據為 {info['view_lr']}，預期 0.0016")
    if model.get("FREEZE_LAYERS") or solver.get("FREEZE_ITERS", 0):
        warnings.append("設定包含凍結層或期間，需核對 fine-tuned baseline")
    groups = read(weight.parent / "optimizer_groups.json")
    if groups is None:
        unavailable.append("實際 optimizer groups 未提供。歷史 View Token LR 依既有 config 推導")
    else:
        groups = [dict(lr=g["lr"], weight_decay=g.get("weight_decay"),
                       parameter_count=len(g["names"])) for g in groups]
    if not formal:
        unavailable.append("Pilot 的 PersonViT 初始化原始 SHA 未驗證")
    return dict(checkpoint=cid, epoch=epoch, experts=e, schedule_epochs=solver["MAX_EPOCH"],
                compliance="NONCOMPLIANT" if warnings else ("UNVERIFIED" if unavailable else "CHECKED"),
                comparison="CONFOUNDED", warnings=warnings, missing_evidence=unavailable,
                training_sha=info["training_sha"], steps=info["steps"], source_commit=info["source_code"],
                checkpoint_sha=expected, config_sha=info["config_sha"], revision=info["revision"],
                train_manifest_role="official train" if formal else "historical 90/10 split",
                initialization="PersonViT E240", initialization_sha=(
                    "162c5a4da79fa1db85302be4049a4a172d7ec8d0f49209f3d3bbc150b0a547c7" if formal else None),
                optimizer_groups=groups, view_token_lr=info["view_lr"],
                view_token_lr_evidence="optimizer_groups" if formal else "config-derived",
                solver={k: solver.get(k) for k in ("OPT", "SCHED", "BASE_LR", "PRETRAINED_LR_FACTOR",
                      "WARMUP_ITERS", "WARMUP_FACTOR", "ETA_MIN_LR", "WEIGHT_DECAY", "IMS_PER_BATCH", "FREEZE_ITERS")},
                freeze_layers=model.get("FREEZE_LAYERS"), sampler=solver_data.get("SAMPLER_TRAIN"),
                instances=solver_data.get("NUM_INSTANCE"), prompt_len=backbone.get("PROMPT_LEN"),
                prompt_depth=backbone.get("PROMPT_DEPTH"), top_k=backbone.get("TOP_K"),
                balance=backbone.get("MOE_BALANCE_LOSS"), balance_lambda=backbone.get("MOE_BALANCE_LAMBDA"),
                losses=model.get("LOSSES", {}), transform=dict(size=cfg["INPUT"]["SIZE_TEST"],
                mean=info["pixel_mean"], std=info["pixel_std"], eval="deterministic"))


def raw_router(cache, path, group):
    name = dict(shared="share", aerial="sky", ground="ground")[group]
    prefix = f"backbone.{name}_router.gate"
    with safe_open(str(path), framework="pt", device="cpu") as file:
        w = file.get_tensor(prefix + ".weight")
        b = file.get_tensor(prefix + ".bias")
    x = torch.from_numpy(np.ascontiguousarray(cache["z"]))
    replay = torch.nn.functional.linear(x, w, b)
    logits = np.array(cache["logits"])
    ids = cache["ids"].astype(np.intp)
    weights = cache["weights"]
    if not np.isfinite(logits).all() or ids.min() < 0 or ids.max() >= logits.shape[1]:
        raise ValueError("Invalid cached original Router output")
    actual = torch.from_numpy(logits).gather(1, torch.from_numpy(ids))
    ordered = torch.from_numpy(logits).topk(2).values
    computed = actual.softmax(-1)
    replay_ids = replay.topk(2).indices.numpy()
    different = np.any(replay_ids != ids, axis=1)
    replay_values = replay.numpy()
    gaps = np.abs(np.take_along_axis(replay_values, ids, 1) -
                  np.take_along_axis(replay_values, replay_ids, 1))
    unexplained = int(np.any(gaps[different] > .0002, axis=1).sum())
    if (not np.allclose(replay_values, logits, atol=.0002, rtol=1e-5)
            or unexplained or not torch.allclose(actual, ordered, atol=1e-6, rtol=0)
            or not np.allclose(computed.numpy(), weights, atol=1e-6)
            or not np.allclose(torch.from_numpy(logits).softmax(-1).numpy(), cache["probs"], atol=1e-6)):
        raise ValueError("Original Router Linear replay or cached Top-2 differs")
    normalized_weights = torch.nn.functional.normalize(w, dim=1)
    return dict(replay_max_abs=float(np.max(np.abs(replay_values-logits))),
                replay_near_tie_rows=int(different.sum()), replay_unexplained=unexplained,
                pre_topk_probs="full-softmax used for balance; routing selects logits then softmax over two",
                aggregate="direct weighted sum; original forward reuses captured Router Top-2 coefficients",
                gate_norm=stats(w.norm(dim=1).detach().numpy()), bias=stats(b.detach().numpy()),
                gate_cosine=(normalized_weights @ normalized_weights.T).tolist())


def load_source(cid, allow_download):
    if not allow_download:
        local = WORK / "weights" / cid
        needed = ("hf.json", "provenance.json", "resolved.yaml", "optimizer_groups.json", "model.safetensors")
        missing = [name for name in needed if not (local / name).is_file()]
        if missing:
            raise FileNotFoundError(f"{cid} local assets missing: {', '.join(missing)}. "
                                    "Restore the local files or explicitly use --allow-download.")
        if sha(local / "model.safetensors") != MODELS[cid][4]:
            raise ValueError(f"{cid} local checkpoint SHA256 differs from the pinned weight")
    return inventory(cid, "cpu")


def cached_or_extract(cid, output, identity, rows, selected, root, folder, profile, info, model, cfg, args, progress):
    if folder is not None:
        candidate = folder / cid / "features"
        if cached_features(candidate, digest([info["file_sha"], info["config_sha"], profile]), rows):
            return candidate, True
    chosen = [rows[i] for i in selected]
    target = output / "features" / cid
    key = digest([identity, cid, info["file_sha"], info["config_sha"]])
    if cached_features(target, key, chosen):
        return target, False
    if model is None:
        _, model, cfg = load_source(cid, args.allow_download)
    model.to(args.device)
    counts = extract(model, cfg, root, chosen, target, args.device, args.batch_size,
                     lambda n, total: progress.advance(n/total, f"擷取影像 {n:,}/{total:,}"))
    model.to("cpu")
    put(target / "complete.json", dict(key=key, counts=counts,
        files={g: sha(target / f"{g}.npy") for g in GROUPS}))
    return target, False


def save_array(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    tmp.replace(path)


def compute_group(out, cache, meta, info, group, args, progress, matched_counts):
    fit = meta[:, 3] == "fit"
    full = unit(np.ascontiguousarray(cache["z"]))
    x, y = full[fit], full[~fit]
    fit_meta, held_meta = meta[fit, :3], meta[~fit, :3]
    tx, ty = (torch.as_tensor(z, device=args.device) for z in (x, y))
    blocks = Blocks(held_meta[:, 0], SEED)
    neighbors = None
    errors, eligible, runs = {}, [], {}
    out.mkdir(parents=True, exist_ok=True)
    for m in MS:
        result_path = out / f"M{m:02}.json"
        arrays = out / f"M{m:02}.npz"
        result = read(result_path)
        progress.advance((m-1)/20, f"A/B M={m}/16")
        if result is None:
            c, proof = spherical(tx, m, SEED + m)
            centers = c.cpu().numpy()
            if not np.allclose(np.linalg.norm(centers, axis=1), 1, atol=1e-5):
                raise ValueError("Non-unit spherical centers")
            if m == 1:
                d = np.square(y-centers[0]).sum(1)
                result = dict(m=m, fit=proof, geometry=dict(angular=stats(1-y@centers[0])),
                              reconstruction=dict(single_reference=True), stability=[])
            else:
                if neighbors is None:
                    neighbors = nearest(tx, ty, args.chunk)
                geom, labels = geometry(tx, ty, fit_meta, held_meta, centers, neighbors, args.chunk)
                d, details = reconstruction(y, centers, args.chunk)
                resamples, alternate = stability(tx, ty, fit_meta[:, 0], labels, m, SEED,
                    lambda note: progress.advance(detail=note))
                for row, other in zip(resamples, alternate, strict=True):
                    row["reconstruction_mean"] = float(reconstruction(y, other, args.chunk)[0].mean())
                result = dict(m=m, fit=proof, geometry=geom, reconstruction=details, stability=resamples)
            save_array(arrays, centers=centers, errors=d)
            put(result_path, result)
        with np.load(arrays) as saved:
            errors[m] = saved["errors"]
        if result["fit"]["converged"] and m > 1:
            eligible.append(m)
        runs[m] = result
    gains = capacity(errors, blocks, eligible)
    put(out / "capacity.json", gains)

    progress.advance(.8, "PCA、密度、混合與單峰參考")
    controls_path = out / "controls.json"
    if not controls_path.is_file():
        structural_path = out / "structure_pca_density_gmm.json"
        alternatives = read(structural_path)
        if alternatives is None:
            alternatives, projection = controls(x, y, SEED, out, getattr(args, "threads", 1), progress)
            save_array(out / "projection.npz", held=projection, view=held_meta[:, 2])
            put(structural_path, alternatives)
        null = []
        for seed in range(SEED+7, SEED+10):
            null_file = out / f"null_{seed}.json"
            trial = read(null_file)
            if trial is None:
                progress.advance(detail=f"單峰參考 seed={seed}")
                trial = reference(tx, ty, seed, args.chunk,
                    lambda m: progress.advance(.8 + .1*((seed-SEED-7)*5+(2,4,6,8,16).index(m))/15,
                        f"單峰參考 {seed-SEED-6}/3，M={m}"))
                put(null_file, trial)
            null.extend(trial)
        put(controls_path, dict(structure=alternatives, null=null))
    null_rows = read(controls_path)["null"]
    checks = []
    for m in MS[1:]:
        record = runs[m]
        g = record["geometry"]
        stable = [s["ari"] for s in record["stability"] if s["converged"]]
        null = [r["silhouette"]["mean"] for r in null_rows if r["m"] == m and r["converged"]
                and r["silhouette"] is not None]
        silhouette_mean = g["silhouette"]["mean"] if g["silhouette"] is not None else None
        checks.append(dict(m=m, converged=record["fit"]["converged"], silhouette=silhouette_mean,
            ari_median=float(np.median(stable)) if stable else None, stability_failures=10-len(stable),
            smallest_group_fraction=min(g["held_sizes"])/len(y), null_max=max(null) if null else None,
            null_converged=len(null)))
    scored = [r for r in checks if r["converged"] and r["silhouette"] is not None]
    best = max((r["silhouette"] for r in scored), default=0.)
    candidate = [r["m"] for r in scored if r["m"] < 16 and r["null_converged"] == 3
                 and r["silhouette"] > max(0, r["null_max"]) and r["silhouette"] >= best-.01
                 and r["ari_median"] is not None and r["ari_median"] >= .7
                 and r["smallest_group_fraction"] >= .01]
    put(out / "structure_screen.json", dict(checks=checks, candidates=candidate,
        status="EXPLORATORY_CANDIDATE" if candidate else "UNDETERMINED",
        rule="converged, exceeds all three null trials at matched M, silhouette within 0.01 of best, median ARI >= .70, min size >= 1%"))
    progress.advance(.9, "C/D 固定 Top-2 路由")
    if not (out / "original_router.json").is_file():
        replay = raw_router(cache, Path(info["weight_file"]), group)
        ids = cache["ids"].astype(np.intp)
        weights = cache["weights"]
        original = routing(ids[fit], ids[~fit], info["experts"], blocks,
                           dict(fit=weights[fit], held=weights[~fit]))
        scores = np.take_along_axis(cache["logits"], ids, 1)
        original.update(replay=replay, logit_gap={part: stats(scores[mask, 0]-scores[mask, 1])
                         for part, mask in (("fit", fit), ("held", ~fit))})
        put(out / "original_router.json", original)
    ids = cache["ids"].astype(np.intp)
    for m in MS[1:]:
        target = out / f"router_M{m:02}.json"
        if target.is_file():
            continue
        with np.load(out / f"M{m:02}.npz") as saved:
            centers = saved["centers"]
        fit_score, held_score = x @ centers.T, y @ centers.T
        fh, hh = top2(fit_score), top2(held_score)
        route = routing(fh, hh, m, blocks)
        values = np.take_along_axis(held_score, hh, 1)
        gap = values[:, 0]-values[:, 1]
        if m > 2:
            cut = -np.partition(-held_score, 2, axis=1)[:, 2]
            selection_gap = values[:, 1]-cut
        else:
            selection_gap = None
        route.update(held_ties=dict(exact_first_second=int((gap == 0).sum()),
                                   near_first_second=int((gap <= 1e-6).sum()),
                                   exact_second_third=int((selection_gap == 0).sum()) if m>2 else None,
                                   near_second_third=int((selection_gap <= 1e-6).sum()) if m>2 else None),
                     original_association={key: contingency(hh[:, 0], value)
                     for key, value in dict(first=ids[~fit, 0], second=ids[~fit, 1],
                                            pair=ids[~fit]).items()})
        put(target, route)
    balance_path = out / "sensitivity.json"
    if not balance_path.is_file():
        progress.advance(.96, "等量與 Shared 視角平衡控制")
        cases = []
        yield_cases(out, group, x, y, fit_meta, held_meta, args, cases, matched_counts, progress)
        put(balance_path, cases)
    return dict(fit=len(x), held=len(y), fit_pids=len(set(fit_meta[:, 0])), held_pids=len(set(held_meta[:, 0])),
                nonconverged_m=[m for m in MS[1:] if m not in eligible])



def yield_cases(out, group, x, y, fit_meta, held_meta, args, cases, counts, progress):
    from clustering import stratified

    def balanced_indices(meta, seed, budget):
        return stratified(meta[:, 0], np.zeros(len(meta)), budget, seed, balanced=True)

    def run(label, seed, a, b, fit_rows, held_rows):
        file = out / f"sensitivity_{label}_{seed}.json"
        record = read(file)
        if record is None:
            progress.advance(detail=f"{label} seed={seed}")
            tx = torch.as_tensor(a, device=args.device)
            rows = []
            for m in (2, 4, 6, 8, 16):
                c, proof = spherical(tx, m, seed)
                d = reconstruction(b, c.cpu().numpy(), args.chunk)[0]
                rows.append(dict(m=m, converged=proof["converged"], **stats(d)))
            record = dict(subset=label, seed=seed, fit=len(a), held=len(b), metrics=rows,
                          fit_pids=len(set(fit_rows[:, 0])), held_pids=len(set(held_rows[:, 0])))
            put(file, record)
        cases.append(record)

    for seed in range(SEED, SEED + 5):
        i = balanced_indices(fit_meta, seed, counts["fit"])
        j = balanced_indices(held_meta, seed, counts["held"])
        run("matched_images_pid_balanced", seed, x[i], y[j], fit_meta[i], held_meta[j])
        if group == "shared":
            def per_view(meta):
                return [np.flatnonzero(meta[:, 2] == view) for view in ("Aerial", "Ground")]

            a = [ids[balanced_indices(fit_meta[ids], seed, counts["fit"])] for ids in per_view(fit_meta)]
            b = [ids[balanced_indices(held_meta[ids], seed, counts["held"])] for ids in per_view(held_meta)]
            i, j = np.concatenate(a), np.concatenate(b)
            run("shared_view_balanced", seed, x[i], y[j], fit_meta[i], held_meta[j])

    if group == "shared":
        for view in ("Aerial", "Ground"):
            i, j = fit_meta[:, 2] == view, held_meta[:, 2] == view
            run(f"shared_in_{view.lower()}_refit", SEED, x[i], y[j], fit_meta[i], held_meta[j])
            rows = []
            for m in (2, 4, 6, 8, 16):
                with np.load(out / f"M{m:02}.npz") as saved:
                    d = saved["errors"][j]
                rows.append(dict(m=m, **stats(d), converged=read(out / f"M{m:02}.json")["fit"]["converged"]))
            cases.append(dict(subset=f"shared_in_{view.lower()}_common_centers", seed=SEED,
                              fit=len(x), held=int(j.sum()), fit_pids=len(set(fit_meta[:,0])),
                              held_pids=len(set(held_meta[j,0])), metrics=rows))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-run", default="4f5b20597a961c6c",
                        help="Verified legacy full feature run ID, or none to extract")
    parser.add_argument("--output", type=Path, default=WORK / "capacity-v41-c02-full")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size if feature extraction is required")
    parser.add_argument("--chunk", type=int, default=256, help="Similarity block size")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume-from", type=Path, help="Reuse compatible saved A/B results from an older run directory")
    parser.add_argument("--allow-download", action="store_true", help="Permit the pinned C02 weight/metadata fetch when missing")
    args = parser.parse_args()
    if min(args.batch_size, args.chunk, args.threads) < 1:
        parser.error("batch-size, chunk, and threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu or repair the current environment.")
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    with Progress() as progress, threadpool_limits(limits=args.threads):
        return execute(args, progress)


def execute(args, progress):
    cid = "C02"
    identity = dict(spec="v4.1 with user-approved C02-only scope", checkpoint=cid, top_k=2,
                    sample_ratio=RATIO, seed=SEED, device=args.device, batch_size=args.batch_size,
                    workers=0, chunk=args.chunk, threads=args.threads, cache_run=args.cache_run,
                    code={p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
                    reference_code={str(p.relative_to(ROOT)): sha(p) for p in (
                        HERE.parent / "inputs.py", ROOT / "fastreid/modeling/backbones/vision_transformer_multiview_ViSA.py",
                        ROOT / "fastreid/modeling/meta_arch/baseline_multi_view_ViSA.py",
                        ROOT / "fastreid/data/transforms/build.py")},
                    git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    packages={p: version(p) for p in ("torch", "numpy", "scikit-learn", "safetensors", "matplotlib", "hdbscan")},
                    gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
                    entry="entry.py", scope="C02 PV8 E120 / full official train source")
    # Keep the output stable across README-only or other unrelated Git updates.
    run_identity = {k: v for k, v in identity.items() if k != "git"}
    out = args.output / digest(run_identity)[:16]
    out.mkdir(parents=True, exist_ok=True)
    logfile = out / "logs" / "run.log"
    logfile.parent.mkdir(parents=True, exist_ok=True)

    def log(message):
        progress.message(message)
        with logfile.open("a", encoding="utf-8") as stream:
            stream.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %z')} {message}\n")

    manifest = dict(identity, run_id=out.name, status="RUNNING", stages={g: "PENDING" for g in GROUPS})
    dataset = []
    audit_row = None
    from visa_workspace.train import device_writer
    lock = out / ".active"
    try:
        stream = lock.open("x", encoding="utf-8")
    except FileExistsError:
        raise RuntimeError(f"Another writer or an interrupted process owns {lock}") from None
    with stream:
        import os
        stream.write(str(os.getpid()))
    try:
        put(out / "manifest.json", manifest)
        log("C02／PV8 E120 | 固定 Top-2 | 核對 CARGO 全量 train-only 資料")
        root, rows, split = train_data()
        selected = np.arange(len(rows))
        manifest.update(split=split, full_rows=len(rows), analysis_rows=len(selected),
                        sampled_rows_sha=digest(rows))
        dataset = coverage(rows, selected)
        put(out / "coverage_plan.json", dataset)
        source, profile, entries = sources(args, rows, split)
        info = entries.get(cid, {})
        model = cfg = None
        if info.get("features") != "DONE" or not Path(info.get("weight_file", "")).is_file():
            info, model, cfg = load_source(cid, args.allow_download)
        audit_row = audit(cid, info, split)
        put(out / "checkpoint_audit.json", audit_row)
        manifest["checkpoint_sha"] = audit_row["checkpoint_sha"]
        manifest["checkpoint_compliance"] = audit_row["compliance"]
        with (device_writer() if args.device == "cuda" else nullcontext()):
            progress.begin("特徵查核", 1, 1, cid)
            folder, old_cache = cached_or_extract(cid, out, run_identity, rows, selected, root,
                source, profile, info, model, cfg, args, progress)
            del model, cfg
            gc.collect()
            progress.finish("沿用舊快取" if old_cache else "新目錄快取就緒")
            proof = read(folder / "complete.json")
            # Cache paths stay local; the shared bundle only needs hashes and lineage.
            feature_manifest = dict(checkpoint=cid, checkpoint_sha=info["file_sha"],
                config_sha=info["config_sha"], rows_sha=manifest["sampled_rows_sha"], split_sha=split["split_sha"],
                cache_key=proof["key"], file_hashes=proof["files"], group_counts=proof["counts"],
                source_cache=args.cache_run if old_cache else None,
                hook="input to single Linear via singleton-axis squeeze in Router", dtype="float32",
                features={"shared":"post-b1 global token minus view token", "aerial":"post-b1 view token (Aerial mask)",
                          "ground":"post-b1 view token (Ground mask)"}, feature_dim=768,
                aggregate="same Router Top-2 weights in direct masked expert sum; source hash pinned")
            prior = read(out / "feature_manifest.json")
            if prior is not None and prior != feature_manifest:
                raise ValueError("Feature provenance changed during resume. Use a new --output directory.")
            put(out / "feature_manifest.json", feature_manifest)
            for g in GROUPS:
                meta_raw = [r for r in rows if g == "shared" or r[3].lower() == g]
                cache = np.load(folder / f"{g}.npy", mmap_mode="r", allow_pickle=False)
                if len(cache) != len(meta_raw):
                    raise ValueError(f"{g}: full feature count does not match the train manifest")
                norms = np.linalg.norm(cache["z"], axis=1)
                valid = np.isfinite(norms) & (norms > 1e-12)
                for record in (r for r in dataset if r["group"] == g):
                    mask = np.asarray([r[4] == record["split"] for r in meta_raw])
                    record.update(extracted=int(mask.sum()), valid=int((mask & valid).sum()),
                                  excluded=int((mask & ~valid).sum()))
                if not valid.all():
                    put(out / "excluded_private.json", dict(group=g, image_ids=[r[0]
                        for r, good in zip(meta_raw, valid, strict=True) if not good], reason="NaN/Inf/zero norm"))
                    raise ValueError(f"{g}: invalid features; see local excluded_private.json")
            matched_counts = dict.fromkeys(("fit", "held"))
            for part in matched_counts:
                matched_counts[part] = min(r["sampled"] for r in dataset if r["split"] == part and r["group"] != "shared")
            if args.resume_from is not None:
                reuse_ab(args.resume_from, out, manifest, feature_manifest, dataset, progress)
                manifest["reused_ab_from"] = args.resume_from.name
            for index, group in enumerate(GROUPS, 1):
                progress.begin("全量容量分析", index, len(GROUPS), f"{cid}/{group}")
                target = out / cid / group
                cache = np.load(folder / f"{group}.npy", mmap_mode="r", allow_pickle=False)
                context_rows = rows if old_cache else [rows[i] for i in selected]
                meta = np.asarray([context_rows[i][1:] for i in cache["row"]])
                done = target / "complete.json"
                if not done.is_file():
                    put(done, compute_group(target, cache, meta, info, group, args, progress, matched_counts))
                    progress.finish("完成")
                else:
                    progress.finish("沿用已完成結果")
                manifest["stages"][group] = "DONE"
                put(out / "manifest.json", manifest)
        manifest["nonconverged"] = {g: read(out / cid / g / "complete.json")["nonconverged_m"] for g in GROUPS}
        flagged = audit_row["compliance"] != "CHECKED" or any(manifest["nonconverged"].values())
        manifest["status"] = "DONE_WITH_WARNINGS" if flagged else "DONE"
    except KeyboardInterrupt:
        manifest.update(status="PAUSED", failure="KeyboardInterrupt")
        log("已中斷。再次執行相同指令以沿用已保存成果。")
    except Exception as err:
        manifest.update(status="FAILED", failure=type(err).__name__)
        with logfile.open("a", encoding="utf-8") as log_stream:
            traceback.print_exc(file=log_stream)
        log(f"{type(err).__name__}: {err}")
    finally:
        try:
            manifest["artifact_hashes"] = {p.relative_to(out).as_posix(): sha(p)
                for p in sorted(out.glob("C02/*/*.json"))}
            put(out / "manifest.json", manifest)
            report, bundle = publish(out, manifest, dataset, audit_row)
            log(f"{manifest['status']} | 報告 {report}")
            log(f"報告包 {bundle}")
        finally:
            lock.unlink()
    return 0 if manifest["status"].startswith("DONE") else (130 if manifest["status"] == "PAUSED" else 1)


if __name__ == "__main__":
    raise SystemExit(cli())
