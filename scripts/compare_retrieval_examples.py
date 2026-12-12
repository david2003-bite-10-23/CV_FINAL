"""Compare the published ViSA baseline on the same saved M14 queries and gallery."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from generate_retrieval_examples_lite import formal_record, log, np, pick_cases, ROOT, scope_label
from visa_workspace.artifacts import download, locate_record
from visa_workspace.settings import Blocked, dataset_inputs
from visa_workspace.spec import PAPER_SPECS, digest, put, read, sha


BASELINES = {"CARGO": ("C-R0", "M01"), "LAGPeR": ("L-R0-OFFICIAL", "M00")}
COLORS = {True:("#e8f6ee","#106438"), False:("#fceeed","#982624"), None:("#eef1f7","#46506b")}


def comparison_inputs(folder, dataset):
    model, record = formal_record(dataset)
    result = read(folder/"cases.json")
    sample = read(folder/"sample_manifest.json")
    if not result or not sample or not all(result["cases"]):
        raise Blocked(f"{dataset} needs the completed M14 cases and sample manifest")
    tag = sample.pop("sample_sha256")
    if (tag != digest(sample) or tag != result["sample_sha256"] or
            result["run_id"] != record["run_id"] or result["weight_sha256"] != record["sha256"]
            or sample["dataset"] != dataset or sample["protocol"] != "AG" or
            sample["split_sha256"] != record["lock"]["test_split_sha"] or
            sample["gallery_scope"] != result["gallery_scope"] or
            len(sample["gallery"]) != result["gallery_size"]):
        raise Blocked("M14 result and saved official sample disagree")
    selected = {row[0]:row for row in sample["query"]}
    return model, result, sample, [selected[case["path"]] for case in result["cases"]]


def from_cache(path, lock, key, rows):
    original = read(path.with_name("evaluation_identity.json"), {})
    required = dict(experiment_id=key, run_id=lock["run_id"], checkpoint_sha=lock["weight_sha"],
                    split="official_test", epoch=120, split_sha=lock["test_split_sha"],
                    evaluator_sha=lock["evaluator_sha"])
    if any(original.get(k) != value for k,value in required.items()):
        raise Blocked("Baseline cache identity differs from the official archive")
    with np.load(path, allow_pickle=False) as stored:
        paths = stored["paths"].tolist()
        tag = str(stored["key"])
        features = stored["features"]
    if (len(paths) != len(set(paths)) or features.shape != (len(paths),1536) or
            features.dtype != np.float32 or not np.isfinite(features).all() or
            len(tag)!=64 or any(ch not in "0123456789abcdef" for ch in tag)):
        raise Blocked("Invalid native baseline feature cache")
    lookup = {path:i for i,path in enumerate(paths)}
    if any(row[0] not in lookup for row in rows):
        raise Blocked("Baseline cache lacks part of the fixed comparison")
    return features[[lookup[row[0]] for row in rows]]


def compare(dataset, folder, local, args):
    from visa_workspace.evaluation import distance, extract, load_model

    model, result, sample, queries = comparison_inputs(folder, dataset)
    root, _ = dataset_inputs(model, local)
    key, baseline = BASELINES[dataset]
    record = locate_record(dataset, baseline)
    lock = record["lock"]
    spec = PAPER_SPECS[key]
    gallery = sample["gallery"]
    if (record["experiment_id"] != key or lock["test_split_sha"] != sample["split_sha256"] or
            digest(spec) != lock["spec_sha"] or lock["step"] // 120 != model["steps_per_epoch"]):
        raise Blocked("Baseline is incompatible with the saved M14 test split")
    if args.cache:
        features = from_cache(args.cache, lock, key, queries+gallery)
        log(f"{dataset} | baseline cache verified; rank {len(queries)} queries on {len(gallery)} gallery images")
    else:
        import torch
        from visa_workspace.train import device_writer, require_cuda

        require_cuda()
        weight = args.weight or download(record)
        if (weight.suffix != ".safetensors" or sha(weight) != record["sha256"] or
                weight.stat().st_size != record["bytes"]):
            raise Blocked("Expected the fixed baseline E120 safetensors file")
        log(f"{dataset} | extract {len(queries)} baseline queries and {len(gallery)} shared gallery images")
        with device_writer(), torch.inference_mode(), TemporaryDirectory(dir=folder) as temp:
            net, cfg = load_model(spec, lock["identity"], weight, public=True)
            cfg.defrost()
            cfg.TEST.IMS_PER_BATCH = args.batch_size
            cfg.freeze()
            batch = 0

            def pulse():
                nonlocal batch
                batch += 1
                log(f"{dataset} | Baseline {min(batch*args.batch_size,len(queries)+len(gallery))}/{len(queries)+len(gallery)} images")

            features_by_path,_ = extract(net,cfg,root,dict(dataset=dataset,protocols={"AG":{
                "query":queries,"gallery":gallery}}), Path(temp)/"features.npz", sample["split_sha256"], pulse=pulse)
            features = np.stack([features_by_path[row[0]] for row in queries+gallery])
    distances = distance(features,len(queries),"plain")
    baseline_cases = []
    for i, query in enumerate(queries):
        candidate = next((row for row in pick_cases([query],gallery,distances[i:i+1]) if row), None)
        if candidate is None:
            raise Blocked("Baseline case has no eligible positive")
        baseline_cases.append(candidate)
    result.update(baseline=key,baseline_run_id=record["run_id"],baseline_cases=baseline_cases)
    put(folder/"comparison.json",result)
    photo_figure(root,result,folder/"comparison")
    return result


def photo_figure(root, result, target):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image, ImageOps

    fig, axes = plt.subplots(2,11,figsize=(13,4),facecolor="white")
    fig.subplots_adjust(left=.03,right=.98,top=.78,bottom=.1,wspace=.14,hspace=.55)
    fig.suptitle(f"{result['dataset']} | Aerial-to-Ground Top-5",fontsize=17,y=.98)
    fig.text(.5,.88,scope_label(result["gallery_scope"],result["gallery_size"]),ha="center",fontsize=9)
    fig.text(.29,.81,f"ViSA baseline ({result['baseline']})",ha="center",weight="bold")
    fig.text(.73,.81,"Ours (M14 E120)",ha="center",weight="bold")
    for i,(ours,baseline) in enumerate(zip(result["cases"],result["baseline_cases"],strict=True)):
        tiles=[(ours["path"],None,"Query")]+[(r["path"],r["correct"],f"Rank {r['rank']}")
               for model in (baseline,ours) for r in model["top"]]
        for ax,(path,hit,label) in zip(axes[i],tiles,strict=True):
            with Image.open(root/path) as image:
                picture=ImageOps.exif_transpose(image).convert("RGB")
            ax.imshow(ImageOps.pad(picture,(150,205),color="white"))
            ax.set_axis_off()
            ax.add_patch(Rectangle((0,0),1,1,transform=ax.transAxes,fill=False,
                                   clip_on=False,edgecolor=COLORS[hit][1],linewidth=1.5))
            ax.set_title(label,fontsize=8)
    fig.text(.03,.024,"Case order: M14 success, M14 failure. Green = correct. Red = wrong.",fontsize=9)
    try:
        for suffix in (".png",".pdf"):
            fig.savefig(target.with_suffix(suffix),dpi=300)
    finally:
        plt.close(fig)


def public_svg(result, target):
    random_five = result.get("selection_mode") == "random_five"
    height = 152 + 60*len(result["cases"])
    svg=ET.Element("svg",xmlns="http://www.w3.org/2000/svg",viewBox=f"0 0 1120 {height}",role="img")
    def box(x,y,w,h,fill,stroke="none",radius=0):
        ET.SubElement(svg,"rect",x=str(x),y=str(y),width=str(w),height=str(h),rx=str(radius),fill=fill,stroke=stroke)
    def text(x,y,value,size=16,fill="#1a1f2f",weight="400",anchor="start"):
        node=ET.SubElement(svg,"text",x=str(x),y=str(y),fill=fill,attrib={"font-size":str(size),
            "font-family":"system-ui, sans-serif","font-weight":weight,"text-anchor":anchor})
        node.text=value
    box(0,0,1120,height,"#fff","#e3e7ee",12)
    text(24,34,f"{result['dataset']}  |  AERIAL → GROUND  ·  TOP-5",23,weight="700")
    text(24,59,scope_label(result["gallery_scope"],result["gallery_size"]),15,"#48536a")
    text(28,93,"QUERY",13,weight="700")
    name=result.get("baseline")
    text(286,93,f"ViSA Baseline ({name})" if name else "ViSA Baseline · pending",17,weight="700")
    text(793,93,"Ours · M14 E120",17,weight="700")
    for j,ours in enumerate(result["cases"]):
        y=121+j*60
        box(22,y,126,40,"#edf4ff","#456aad",6)
        label = f"Q{j+1}" if random_five else ("M14 success","M14 failure")[j]
        text(85,y+25,label,14,"#274b81","700","middle")
        if name:
            groups=(result["baseline_cases"][j]["top"],ours["top"])
        else:
            groups=((),ours["top"])
        for k,tiles in enumerate(groups):
            x0=(172,650)[k]
            if not tiles:
                box(x0,y,449,40,"#f3f5f8","#d4dae4",6)
                text(x0+224,y+25,"Baseline comparison pending",14,"#46506b",anchor="middle")
            for i,hit in enumerate(tiles):
                x=x0+i*91
                fill,stroke=COLORS[hit["correct"]]
                box(x,y,85,40,fill,stroke,6)
                text(x+42,y+25,f"R{hit['rank']}  {'✓' if hit['correct'] else '×'}",16,stroke,"700","middle")
    text(24,height-14,"✓ Correct identity     × Wrong identity     Anonymous rank marks · Photos retained for authorized course use.",14,"#48536a")
    ET.ElementTree(svg).write(target,encoding="utf-8",xml_declaration=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=BASELINES,required=True)
    parser.add_argument("--settings",type=Path,required=True)
    parser.add_argument("--output",default=ROOT/".local"/"retrieval_examples",type=Path)
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--weight",type=Path)
    parser.add_argument("--batch-size",type=int,choices=range(1,129),default=64,metavar="1..128")
    args=parser.parse_args()
    folder=args.output.resolve()/args.dataset
    if folder.is_relative_to(ROOT) and not folder.is_relative_to(ROOT/".local"):
        parser.error("Keep private comparison files under .local")
    import yaml
    try:
        result=compare(args.dataset,folder,yaml.safe_load(args.settings.read_text(encoding="utf-8")),args)
        public_svg(result,folder/"comparison_public.svg")
        log(f"Finished | {folder}")
    except (Blocked,OSError,ValueError,RuntimeError,KeyError) as exc:
        log(f"BLOCKED | {exc}")
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
