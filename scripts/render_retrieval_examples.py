"""Render verified local paired retrieval records in the ViSA Figure 5 layout."""
import argparse
from pathlib import Path
from random import Random
import shutil
from tempfile import TemporaryDirectory

import yaml
from PIL import Image, ImageOps

from compare_retrieval_examples import BASELINES, comparison_inputs
from generate_retrieval_examples_lite import MODELS, ROOT, log
from visa_workspace.artifacts import locate_record
from visa_workspace.settings import Blocked, dataset_inputs
from visa_workspace.spec import put, read, sha


FORMATS = (".png", ".pdf")


def locked_rows(dataset, directory):
    spec, original, sample, _ = comparison_inputs(directory, dataset)
    path = directory/"comparison.json"
    result = read(path)
    baseline_key, model_id = BASELINES[dataset]
    baseline = locate_record(dataset, model_id)
    if not result:
        raise Blocked(f"Missing {dataset}/comparison.json")
    if (any(result.get(k) != v for k, v in original.items())
            or result["dataset"] != dataset or result["protocol"] != "AG"
            or result["model"] != "M14" or result["epoch"] != 120
            or result["baseline"] != baseline_key or result["baseline_run_id"] != baseline["run_id"]
            or result["split_sha256"] != baseline["lock"]["test_split_sha"]):
        raise Blocked("Comparison differs from the saved E120 model, samples or split")
    queries = {row[0]: row for row in sample["query"]}
    gallery = {row[0]: row for row in sample["gallery"]}
    if (len(gallery) != result["gallery_size"] or len(gallery) != len(sample["gallery"])
            or len(queries) != len(sample["query"]) or queries.keys() & gallery.keys()
            or any(row[3] != "Aerial" for row in queries.values())
            or any(row[3] != "Ground" for row in gallery.values())):
        raise Blocked("Invalid AG query/gallery membership")
    inputs = {part: sha(directory/part) for part in ("cases.json", "sample_manifest.json", "comparison.json")}
    stored_pairs = (result["cases"], result["baseline_cases"])
    random_five = result.get("selection_mode") == "random_five"
    if random_five:
        candidates = sample["eligible_query_keys"]
        order = [row[0] for row in sample["query"]]
        if (len(candidates) < 5 or candidates != sorted(set(candidates)) or sample["seed"] != 0
                or order != Random(0).sample(candidates,5)
                or any([case["path"] for case in cases] != order for cases in stored_pairs)):
            raise Blocked("Expected the five locked queries in original random order")
    elif len(stored_pairs[0]) != 2 or [row["first_positive_rank"] == 1 for row in stored_pairs[0]] != [True, False]:
        raise Blocked("Expected the saved success and failure cases in order")
    extra_path = directory/"render_extra_rows.json"
    extra = None if random_five else read(extra_path)
    pairs = [stored_pairs]
    if extra:
        expected = dict(dataset=dataset, sample_sha256=result["sample_sha256"], source_sha256=inputs["comparison.json"],
                        baseline_run_id=baseline["run_id"], m14_run_id=result["run_id"])
        if any(extra.get(k) != v for k, v in expected.items()) or len(extra["cases"]) != 3:
            raise Blocked("Supplemental rows do not match the locked comparison")
        pairs.append((extra["cases"], extra["baseline_cases"]))
        inputs[extra_path.name] = sha(extra_path)
    output = []
    used = set()
    for ours, baselines in pairs:
        by_path = {case["path"]: case for case in baselines}
        if len(by_path) != len(baselines) or set(by_path) != {case["path"] for case in ours}:
            raise Blocked("Baseline and M14 queries cannot be aligned by path")
        for case in ours:
            query = queries[case["path"]]
            if query[0] in used:
                raise Blocked("Duplicate query would repeat a figure row")
            used.add(query[0])
            pid, camera = query[1:3]
            if not any(row[1] == pid and row[2] != camera for row in gallery.values()):
                raise Blocked("Query has no eligible positive in the saved gallery")
            tiles = [(query[0], None)]
            for ranks in (by_path[query[0]], case):
                if [ranks[k] for k in ("path", "pid", "scoring_camera", "view")] != query:
                    raise Blocked("Stored query metadata differs from the saved sample")
                hits = ranks["top"]
                if len(hits) != 5 or len({hit["path"] for hit in hits}) != 5:
                    raise Blocked("Each model needs five distinct gallery images")
                positives = []
                for rank, hit in enumerate(hits, 1):
                    _, subject, cam, _ = gallery[hit["path"]]
                    correct = subject == pid
                    if (hit["rank"] != rank or (subject, cam) == (pid, camera)
                            or [hit["pid"], hit["scoring_camera"]] != [subject, cam]
                            or hit["correct"] is not correct):
                        raise Blocked("Candidate rank, metadata or evaluator exclusion differs")
                    if correct:
                        positives.append(rank)
                    tiles.append((hit["path"], correct))
                first = ranks["first_positive_rank"]
                if (positives and first != positives[0]) or (not positives and first <= 5) or first > len(gallery):
                    raise Blocked("First positive rank conflicts with the saved Top-5")
            output.append(tiles)
    return spec, result, output, inputs, None if extra is None else extra["method"]


def load_photos(root, rows):
    photos, missing = {}, []
    for relative in dict.fromkeys(path for row in rows for path, _ in row):
        path = (root/relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(root):
            raise Blocked(f"Dataset path escaped its root: {relative}")
        try:
            with Image.open(path) as file:
                photos[relative] = ImageOps.exif_transpose(file).convert("RGB")
        except OSError:
            missing.append(relative)
    if missing:
        raise Blocked("Missing or unreadable images:\n" + "\n".join(missing))
    return photos


def render(rows, photos, target):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    tile, gap, group_gap, margin = .66, .075, .24, .16
    tile_height, row_gap, header = 1.32, .095, .38
    start = [margin, margin+tile+group_gap, margin+6*tile+2*group_gap+4*gap]
    columns = [start[0], *[start[1]+i*(tile+gap) for i in range(5)],
               *[start[2]+i*(tile+gap) for i in range(5)]]
    width = columns[-1]+tile+margin
    height = len(rows)*tile_height+(len(rows)-1)*row_gap+margin+header
    fig = plt.figure(figsize=(width,height),facecolor="white")
    for x, title in zip((columns[0]+tile/2, columns[3]+tile/2, columns[8]+tile/2),
                        ("Query", "Rank1 → Rank5 (Baseline)", "Rank1 → Rank5 (Ours)"), strict=True):
        fig.text(x/width, 1-.18/height, title, ha="center", va="center", fontsize=10, weight="bold")
    for i, row in enumerate(rows):
        bottom = height-header-tile_height-i*(tile_height+row_gap)
        for x, (photo, match) in zip(columns,row,strict=True):
            ax = fig.add_axes((x/width,bottom/height,tile/width,tile_height/height))
            image = photos[photo]
            scale = min(tile/image.width, tile_height/image.height)
            w, h = image.width*scale, image.height*scale
            left, lower = (tile-w)/2, (tile_height-h)/2
            ax.imshow(image,extent=(left,left+w,lower,lower+h),interpolation="none",aspect="equal")
            ax.set(xlim=(0,tile),ylim=(0,tile_height))
            ax.set_axis_off()
            color = "#b2b2b2" if match is None else "#20914C" if match else "#D43E3E"
            ax.add_patch(Rectangle((0,0),1,1,transform=ax.transAxes,fill=False,
                                   linewidth=.6,edgecolor=color,clip_on=False))
    try:
        for extension in FORMATS:
            fig.savefig(target.with_suffix(extension),dpi=300)
        with Image.open(target.with_suffix(".png")) as png:
            png.verify()
        if not target.with_suffix(".pdf").read_bytes().startswith(b"%PDF"):
            raise Blocked("PDF output is unreadable")
    finally:
        plt.close(fig)


def process(dataset, local, output):
    directory = output/dataset
    spec, result, rows, sources, extra = locked_rows(dataset, directory)
    root, _ = dataset_inputs(spec, local)
    photos = load_photos(root, rows)
    target = directory/"retrieval_photo"
    paper = output/"paper_assets"
    paper.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        draft = Path(tmp)/target.name
        render(rows,photos,draft)
        for extension in FORMATS:
            final = target.with_suffix(extension)
            draft.with_suffix(extension).replace(final)
            shutil.copyfile(final,paper/f"{dataset.lower()}_retrieval_photo{extension}")
    log(f"{dataset} | {len(rows)} rows × 11 photos | {target}.png / .pdf")
    return dict(dataset=dataset, rows=len(rows), photos_per_row=11, scope=result["gallery_scope"],
                gallery_images=result["gallery_size"], sample_sha256=result["sample_sha256"], source_sha256=sources,
                extra_selection=extra, selection_mode=result.get("selection_mode"), photos_public=False, model_run_id=result["run_id"],
                baseline_run_id=result["baseline_run_id"], status="complete",
                outputs=[f"{dataset}/{target.name}{extension}" for extension in FORMATS])


def write_receipts(output, records):
    put(output/"render_report.json",dict(renderer="Figure 5 local photo layout",gpu_used=False,datasets=records))
    lines=["# Retrieval Visualization", "",
           "ViSA (Reproduced) vs. Ours (M14), E120, Aerial-to-Ground, Plain Top-5.",
           "Green boxes indicate correct identities; red boxes indicate incorrect identities.",
           "Photo figures are available for authorized course use only.", ""]
    captions=[]
    for row in records:
        ds=row["dataset"]
        lines += [f"## {ds}",""]
        if row["status"] != "complete":
            lines += [f"Blocked: {row['reason']}",""]
            continue
        scope=(f"Sampled gallery ({row['gallery_images']:,} images)" if row["scope"]=="sampled"
               else f"Full official gallery ({row['gallery_images']:,} images)")
        lines += [f"![{ds} A-to-G retrieval visualization]({row['outputs'][0]})","",
                  f"{scope}; {row['rows']} selected queries only. Qualitative illustration.",""]
        selection = ("five randomly selected queries (seed 0), independent of retrieval outcomes"
                     if row.get("selection_mode")=="random_five" else f"{row['rows']} selected queries")
        captions.append(f"{ds}. Comparison of A-to-G Top-5 retrieval for ViSA (Reproduced) and M14 E120. "
                        f"{scope}; {selection}. Green boxes mark correct identities and red boxes mark incorrect identities.")
    (output/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
    (output/"paper_assets/CAPTIONS.md").write_text("\n\n".join(captions)+"\n",encoding="utf-8",newline="\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings",type=Path,default=ROOT/"local.yaml")
    parser.add_argument("--dataset",choices=("both",*MODELS),default="both")
    parser.add_argument("--output",type=Path,default=ROOT/".local/retrieval_examples")
    args=parser.parse_args()
    output=args.output.resolve()
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT/".local"):
        parser.error("Keep photo figures outside the Git working tree or under .local")
    local=yaml.safe_load(args.settings.read_text(encoding="utf-8-sig"))
    output.mkdir(parents=True,exist_ok=True)
    (output/"paper_assets").mkdir(exist_ok=True)
    records=[]
    for dataset in MODELS if args.dataset=="both" else (args.dataset,):
        try:
            records.append(process(dataset,local,output))
        except (Blocked,OSError,ValueError,TypeError,KeyError) as exc:
            log(f"{dataset} | BLOCKED | {exc}")
            records.append(dict(dataset=dataset,status="blocked",reason=str(exc),photos_public=False))
    if args.dataset != "both":
        latest={row["dataset"]:row for row in read(output/"render_report.json",{}).get("datasets",[])}
        latest[args.dataset]=records[0]
        write_receipts(output,[latest[ds] for ds in MODELS if ds in latest])
    else:
        write_receipts(output,records)
    return 2 if any(row["status"]!="complete" for row in records) else 0


if __name__=="__main__":
    raise SystemExit(main())
