"""Generate private, qualitative M14 E120 A-to-G retrieval figures."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from datetime import timedelta
from math import ceil
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from visa_workspace.console import timestamp
from visa_workspace.settings import Blocked
from visa_workspace.spec import PAPER_SPECS, ROOT, digest, put, read, sha

MODELS = {
    "CARGO": ("C-F-AFM-GRL-ALIGN", "5640da95b919460383ccde7a384cee48"),
    "LAGPeR": ("L-F-AFM-GRL-ALIGN", "033082c1f10c4e4aba64c31c05ed69bb"),
}
BUDGETS = ((32, 512), (64, 1024))
LABELS = ("Successful Retrieval", "Failed Retrieval")


def log(text):
    print(f"[{timestamp()}] {text}", flush=True)


def samples(ag, query_limit, gallery_limit):
    query, gallery = ag["query"], ag["gallery"]
    if any(row[3] != "Aerial" for row in query) or any(row[3] != "Ground" for row in gallery):
        raise Blocked("AG must contain Aerial queries and Ground gallery")
    groups = defaultdict(list)
    for i, row in enumerate(gallery):
        groups[row[1]].append(i)
    eligible = {}
    for i, row in enumerate(query):
        matches = [g for g in groups[row[1]] if gallery[g][2] != row[2]]
        if matches:
            eligible[i] = matches
    rng = Random(0)
    chosen = sorted(rng.sample(list(eligible), min(query_limit, len(eligible))))
    if not chosen:
        raise Blocked("Official AG has no eligible query")
    if gallery_limit is None:
        return [query[i] for i in chosen], gallery
    included = {rng.choice(eligible[i]) for i in chosen}
    fill = [i for i in range(len(gallery)) if i not in included]
    included.update(rng.sample(fill, min(gallery_limit-len(included), len(fill))))
    return [query[i] for i in chosen], [gallery[i] for i in sorted(included)]


def ranked_cases(query, gallery, distances):
    pids = np.asarray([row[1] for row in gallery])
    scoring_cameras = np.asarray([row[2] for row in gallery])
    cases = []
    for i, (path, pid, camera, view) in enumerate(query):
        order = np.argsort(distances[i])
        order = order[(pids[order] != pid) | (scoring_cameras[order] != camera)]
        positive = np.flatnonzero(pids[order] == pid)
        if not positive.size:
            continue
        top = [dict(rank=rank, path=gallery[index][0], pid=gallery[index][1],
                    scoring_camera=gallery[index][2], correct=bool(pids[index] == pid))
               for rank, index in enumerate(order[:5], 1)]
        first = int(positive[0])+1
        cases.append(dict(path=path, pid=pid, scoring_camera=camera, view=view, first_positive_rank=first, top=top))
    return cases


def pick_cases(query, gallery, distances):
    buckets = {True: [], False: []}
    for case in ranked_cases(query, gallery, distances):
        buckets[case["first_positive_rank"] == 1].append(case)
    rng = Random(0)
    return [rng.choice(buckets[hit]) if buckets[hit] else None for hit in (True, False)]


def formal_record(dataset):
    from visa_workspace.artifacts import locate_record

    key, run_id = MODELS[dataset]
    spec = PAPER_SPECS[key]
    record = locate_record(dataset, "M14")
    manifest = read(ROOT/"registry/paper_experiments.json")["experiments"]
    paper = next(row for row in manifest if row["experiment_id"] == key)
    run = ROOT/"results/runs"/key/run_id
    proof_path = run/"artifact_manifest.json"
    proof = read(proof_path)
    lock = record["lock"]
    if (record["experiment_id"] != key or record["run_id"] != run_id or paper["run_id"] != run_id
            or proof["lock"] != lock or lock["spec_sha"] != digest(spec)
            or paper["checkpoint_sha"] != lock["weight_sha"] or lock["step"] != 120*spec["steps_per_epoch"]
            or paper["test_split_sha"] != lock["test_split_sha"] or spec["readout"] != "pre_bn_F"
            or sha(proof_path) != paper["evidence"]["artifact_manifest.json"]["sha256"]
            or proof["sha256"]["hf.json"] != sha(run/"hf.json") or read(run/"hf.json") != record
            or any(paper["weight"][name] != record[name] for name in ("sha256","bytes","repo_id","revision","path"))):
        raise Blocked("Paper, HF and archived E120 identities disagree")
    return spec, record


def verified_cache(path, record, test=None, *, required=()):
    from visa_workspace.final_v3.operator import evaluation_identity

    receipt = read(path.with_name(f"{record['experiment_id']}_reproduce.json"), {})
    lock = record["lock"]
    expected = {
        "experiment_id": record["experiment_id"], "run_id": record["run_id"],
        "revision": record["revision"], "repo_id": record["repo_id"], "weight_sha256": record["sha256"],
        "recorded_evaluator_sha": lock["evaluator_sha"], "replay_evaluator_sha": evaluation_identity(),
    }
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise Blocked("Full cache receipt does not bind this weight and evaluator")
    with np.load(path, allow_pickle=False) as arrays:
        paths = arrays["paths"].tolist()
        if str(arrays["key"]) != f"reproduce-{record['sha256']}":
            raise Blocked("Full cache feature key differs from the official run")
        features = arrays["features"]
    if test is not None:
        expected_paths = list(dict.fromkeys(row[0] for items in test["protocols"].values()
                                           for row in items["query"] + items["gallery"]))
        if paths != expected_paths:
            raise Blocked("Full cache paths differ from the official split")
    elif len(paths) != len(set(paths)) or not set(required).issubset(paths):
        raise Blocked("Verified cache is missing fixed comparison images")
    if features.shape != (len(paths), 768) or features.dtype != np.float32 or not np.isfinite(features).all():
        raise Blocked("Full cache does not contain finite FP32 768D M14 features")
    return dict(zip(paths, features, strict=True))


def new_features(model, cfg, root, dataset, query, gallery, features, output, identity, batch, dimension=768):
    from visa_workspace.evaluation import extract

    new_query = [row for row in query if row[0] not in features]
    new_gallery = [row for row in gallery if row[0] not in features]
    amount = len({row[0] for row in new_query + new_gallery})
    if not amount:
        return 0
    total = ceil(amount/batch)
    count = 0
    start = monotonic()

    def on_batch():
        nonlocal count
        count += 1
        if count in (1, total) or count % 4 == 0:
            bar = "="*(16*count//total)
            eta = timedelta(seconds=round((monotonic()-start)*(total-count)/count))
            log(f"{dataset} [{bar:<16}] {count}/{total} batches | {min(count*batch, amount)}/{amount} new images | ETA {eta}")

    with TemporaryDirectory(dir=output) as tmp:
        values, _ = extract(model, cfg, root, dict(dataset=dataset, protocols={"AG":{
            "query":new_query, "gallery":new_gallery}}), Path(tmp)/"features.npz", identity, pulse=on_batch)
    if len(values) != amount or any(value.shape != (dimension,) for value in values.values()):
        raise Blocked(f"Expected {dimension}D embeddings")
    features.update(values)
    return amount


def scope_label(scope, size):
    return ("Full official gallery, selected queries only" if scope == "full"
            else f"Sampled gallery ({size:,} images), qualitative only")


def run_dataset(dataset, local, args, output):
    import torch
    from safetensors.torch import load_file
    from visa_workspace.artifacts import download
    from visa_workspace.datasets import test_manifest, train_manifest
    from visa_workspace.evaluation import distance
    from visa_workspace.final_v3.runtime import locked_model
    from visa_workspace.settings import dataset_inputs, inputs
    from visa_workspace.train import device_writer, require_cuda

    spec, record = formal_record(dataset)
    lock = record["lock"]
    root, steps = dataset_inputs(spec, local)
    log(f"{dataset} | check official AG metadata and split hashes")
    train = train_manifest(spec, root, steps)
    if train["sha256"] != lock["identity"]["manifest_sha"]:
        raise Blocked("Official train fingerprint differs")
    test = test_manifest(spec, root, train)
    if test["sha256"] != lock["test_split_sha"]:
        raise Blocked("Official test fingerprint differs")
    ag = test["protocols"]["AG"]
    cache_path = args.cargo_cache if dataset == "CARGO" else args.lagper_cache
    local_weight = args.cargo_weight if dataset == "CARGO" else args.lagper_weight
    output.mkdir(parents=True, exist_ok=True)
    scope, features = "sampled", {}
    if cache_path:
        try:
            features = verified_cache(cache_path, record, test)
            scope = "full"
            log(f"{dataset} | verified existing full-gallery features")
        except (Blocked, OSError, ValueError, KeyError) as exc:
            log(f"{dataset} | cache rejected, using sampled gallery: {exc}")
    meta = dict(dataset=dataset, protocol="AG", model="M14", epoch=120, run_id=record["run_id"],
                split_sha256=test["sha256"], weight_sha256=record["sha256"],
                checkpoint_sha256=lock["weight_sha"], readout=spec["readout"], gallery_scope=scope)

    def select(stage):
        nq, ng = BUDGETS[stage-1]
        query, gallery = samples(ag, nq, None if scope == "full" else ng)
        sample = dict(meta, stage=stage, seed=0, query_budget=nq, gallery_budget=None if scope=="full" else ng,
                      rule="Random without replacement from official manifest, one random eligible positive per query, "
                           "uniform gallery fill, official order; ranking never sees labels",
                      query=query, gallery=gallery)
        sample["sample_sha256"] = digest(sample)
        put(output/f"sample_stage_{stage}.json", sample)
        put(output/"sample_manifest.json", sample)
        log(f"{dataset} | stage {stage}/2 | {len(query)} queries, {len(gallery)} gallery")
        return sample

    sample = select(1)
    processed = 0
    with (device_writer() if scope=="sampled" else nullcontext()), torch.inference_mode():
        if scope == "sampled":
            require_cuda()
            _, initialization, _ = inputs(spec, local)
            weight = local_weight or download(record)
            suffix = weight.suffix.lower()
            expected_sha = record["sha256"] if suffix == ".safetensors" else lock["weight_sha"]
            if suffix not in (".safetensors",".pth") or sha(weight) != expected_sha:
                raise Blocked("Local weight does not match the locked E120")
            if suffix == ".safetensors" and weight.stat().st_size != record["bytes"]:
                raise Blocked("E120 safetensors size differs")
            model, cfg, _, _ = locked_model(spec, initialization, lock["identity"]["num_classes"], "cuda", 0)
            tensors = (load_file(str(weight)) if suffix==".safetensors"
                       else torch.load(weight, map_location="cpu", weights_only=True)["model"])
            model.load_state_dict(tensors, strict=True)
            del tensors
            model.eval()
            cfg.defrost()
            cfg.TEST.IMS_PER_BATCH = args.batch_size
            cfg.freeze()
        for stage in (1, 2):
            if stage == 2:
                sample = select(stage)
            query, gallery = sample["query"], sample["gallery"]
            if scope == "sampled":
                processed += new_features(model, cfg, root, dataset, query, gallery, features, output,
                                          sample["sample_sha256"], args.batch_size)
            values = np.stack([features[row[0]] for row in query + gallery])
            cases = pick_cases(query, gallery, distance(values, len(query), "plain"))
            if all(cases):
                break
        if scope == "sampled":
            del model
            torch.cuda.empty_cache()

    result = dict(meta, sample_sha256=sample["sample_sha256"], stage=sample["stage"],
                  gallery_size=len(gallery), query_size=len(query), new_inference_images=processed, cases=cases)
    put(output/"cases.json", result)
    make_figure([(root, result)], output/"cases")
    return root, result


def make_figure(panels, target):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image, ImageOps

    fig = plt.figure(figsize=(10, 3.7*len(panels)), facecolor="white")
    panel_h = 1/len(panels)
    for i, (root, result) in enumerate(panels):
        top = 1-i*panel_h
        scope = scope_label(result["gallery_scope"], result["gallery_size"])
        fig.text(.04, top-.073*panel_h, f"{result['dataset']} | M14 E120 | Aerial to Ground", weight="bold", fontsize=12)
        fig.text(.04, top-.136*panel_h, scope, fontsize=9)
        for j, (label, case) in enumerate(zip(LABELS, result["cases"], strict=True)):
            y = top-(.219+.374*j)*panel_h
            rank = f"  |  First correct rank: {case['first_positive_rank']}" if case else "  |  No case in this sample"
            fig.text(.04, y, label+rank, fontsize=10, weight="bold")
            if case is None:
                continue
            tiles = [(case["path"], None)] + [(hit["path"], hit["correct"]) for hit in case["top"]]
            for col, (path, correct) in enumerate(tiles):
                x = .042+.154*col
                ax = fig.add_axes((x, y-.31*panel_h, .133, .254*panel_h))
                with Image.open(root/path) as image:
                    photo = ImageOps.exif_transpose(image).convert("RGB")
                    tile = ImageOps.contain(photo, (410, 290), Image.Resampling.LANCZOS)
                bg = Image.new("RGB",(410,290),"white")
                bg.paste(tile, ((410-tile.width)//2, (290-tile.height)//2))
                ax.imshow(bg)
                ax.set_axis_off()
                color = "#22508d" if correct is None else "#157143" if correct else "#b42331"
                ax.add_patch(Rectangle((0,0),1,1,transform=ax.transAxes,fill=False,linewidth=1.4,edgecolor=color,clip_on=False))
                ax.set_title("Query" if col == 0 else f"Rank {col}  {'✓' if correct else '×'}", color=color, fontsize=9, pad=2)
        fig.text(.04, top-.958*panel_h, "Blue=Query    Green ✓=Correct ID    Red ×=Wrong ID", fontsize=8)
    try:
        if len(panels)==1:
            png = target.with_suffix(".png")
            fig.savefig(png, dpi=300)
            with Image.open(png) as image:
                image.verify()
        fig.savefig(target.with_suffix(".pdf"), dpi=300)
    finally:
        plt.close(fig)


def write_reports(output, outcomes, errors):
    summary = ["# M14 E120 qualitative retrieval", "", "Figures and cases are local course material. Public photo redistribution is unverified.", ""]
    captions = ["# Captions", ""]
    patch = ["## Retrieval Examples", "", "Fixed M14 E120 checkpoints, Aerial-to-Ground retrieval. Qualitative examples only.", ""]
    for dataset in MODELS:
        result = outcomes.get(dataset)
        patch += [f"### {dataset}", ""]
        if result is None:
            state = "Blocked" if dataset in errors else "Not run"
            patch += [state+". Local figure unavailable.", ""]
            summary += [f"- {dataset}: {state}. {errors.get(dataset, '')}"]
            continue
        label = scope_label(result["gallery_scope"], result["gallery_size"])
        status = ", ".join(f"{name.split()[0]} {'found' if case else 'missing'}"
                           for name, case in zip(LABELS, result["cases"], strict=True))
        patch += [f"{label}. {status}. Photo figures are retained for authorized local/course use.", ""]
        captions += [f"**{dataset}.** {label}. Top-5 retrieval for fixed M14 E120, AG. {status}.", ""]
        summary += [f"- {dataset}: {status}. Stage {result['stage']}; {result['query_size']} queries, "
                    f"{result['gallery_size']} gallery, {result['new_inference_images']} newly inferred images. "
                    f"Run {result['run_id']}; weight SHA256 {result['weight_sha256']}."]
    patch += ["To regenerate locally, use the authorized dataset and the retrieval examples CLI:", "",
              "    python scripts/generate_retrieval_examples_lite.py --settings local.yaml --dataset both"]
    for name, lines in (("README_patch.md", patch), ("summary.md", summary), ("captions.md", captions)):
        (output/name).write_text("\n".join(lines)+"\n", encoding="utf-8", newline="\n")


def smoke():
    from PIL import Image

    row = lambda path, pid, cam, view: [f"{path}.png", pid, cam, view]
    query = [row("q1",1,7,"Aerial"), row("q2",2,7,"Aerial"), row("invalid",3,7,"Aerial")]
    gallery = [row("excluded",1,7,"Ground"), row("p1",1,8,"Ground"),
               row("p2",2,8,"Ground"), row("same_camera_only",3,7,"Ground")]
    gallery += [row(f"other{i}",i+4,8,"Ground") for i in range(6)]
    ag = {"query":query,"gallery":gallery}
    sampled = samples(ag, 32, 5)
    assert sampled==samples(ag,32,5) and sampled[0]==query[:2] and len(sampled[1])==5
    assert all(any(g[1]==q[1] and g[2]!=q[2] for g in sampled[1]) for q in sampled[0])
    distances = np.tile(np.arange(10), (3,1))
    distances[1,2] = 99
    cases = pick_cases(query,gallery,distances)
    assert [c["path"] for c in cases]==["q1.png","q2.png"]
    assert cases[0]["first_positive_rank"]==1 and cases[0]["top"][0]["path"]=="p1.png"
    assert cases[1]["first_positive_rank"]==10 and not any(x["correct"] for x in cases[1]["top"])
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for item in query+gallery:
            Image.new("RGB",(42,95),"#dddddd").save(root/item[0])
        result = dict(dataset="Synthetic",gallery_scope="sampled",gallery_size=10,cases=cases)
        make_figure([(root,result)], root/"cases")
        make_figure([(root,result),(root,result)], root/"combined")
        with Image.open(root/"cases.png") as figure:
            assert figure.size==(3000,1110)
            figure.verify()
        for name in ("cases.pdf","combined.pdf"):
            assert (root/name).read_bytes().startswith(b"%PDF")
    log("SMOKE PASS | deterministic sample, camera exclusion, correct/wrong/invalid queries, PNG/PDF")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", default=ROOT/"local.yaml", type=Path)
    parser.add_argument("--dataset", choices=("both", *MODELS), default="both")
    parser.add_argument("--output", default=ROOT/".local"/"retrieval_examples", type=Path)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--random-five", action="store_true", help="Rank five outcome-independent queries from the saved sample")
    for ds in ("cargo", "lagper"):
        parser.add_argument(f"--{ds}-weight", type=Path, help="Locked local E120 safetensors or checkpoint")
        parser.add_argument(f"--{ds}-cache", type=Path, help="Official reproduce NPZ with its adjacent receipt")
        parser.add_argument(f"--{ds}-baseline-cache", type=Path, help="Native baseline NPZ with its adjacent evaluation identity")
    parser.add_argument("--smoke", action="store_true", help="Synthetic inputs only, no models or real data")
    args = parser.parse_args()
    if args.smoke:
        smoke()
        return 0
    if not 1 <= args.batch_size <= 128:
        parser.error("--batch-size must be in 1..128")
    output = args.output.resolve()
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT/".local"):
        parser.error("Repository outputs must be under .local")
    import yaml
    try:
        local = yaml.safe_load(args.settings.read_text(encoding="utf-8")) or {}
        output.mkdir(parents=True, exist_ok=True)
    except (OSError, yaml.YAMLError) as exc:
        log(f"BLOCKED | {exc}")
        return 2
    if args.random_five:
        from random_five_retrieval import run
        return run(local, args, output)
    panels, outcomes, errors = [], {}, {}
    for dataset in MODELS if args.dataset=="both" else (args.dataset,):
        try:
            panel = run_dataset(dataset, local, args, output/dataset)
            panels.append(panel)
            outcomes[dataset] = panel[1]
        except (Blocked, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            errors[dataset] = str(exc)
            log(f"{dataset} | BLOCKED | {exc}")
    if len(panels)==2:
        make_figure(panels, output/"qualitative_both")
    write_reports(output, outcomes, errors)
    log(f"Reports | {output}")
    return 2 if errors else int(any(not all(item["cases"]) for item in outcomes.values()))


if __name__ == "__main__":
    raise SystemExit(main())
