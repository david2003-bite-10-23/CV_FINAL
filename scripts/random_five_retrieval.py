"""Run a fixed five-query comparison and generate local photos and a publication-safe bundle."""
from collections import defaultdict
from pathlib import Path
from random import Random

import numpy as np

from compare_retrieval_examples import BASELINES, from_cache, public_svg
from generate_retrieval_examples_lite import MODELS, formal_record, log, new_features, ranked_cases, verified_cache
from render_retrieval_examples import process, write_receipts
from visa_workspace.artifacts import download, locate_record
from visa_workspace.settings import Blocked, dataset_inputs, inputs
from visa_workspace.spec import PAPER_SPECS, digest, put, read, sha

RULE = "Sort eligible queries by unique relative path; Random(0).sample without replacement; keep drawn order."


def select(dataset, root, original, folder, spec, ours, baseline):
    folder.mkdir(parents=True, exist_ok=True)
    source = original/dataset/"sample_manifest.json"
    sample = read(source)
    source_sha = sample.pop("sample_sha256")
    lock = ours["lock"]
    if (digest(sample) != source_sha or sample["dataset"] != dataset or sample["protocol"] != "AG"
            or sample["epoch"] != 120 or sample["run_id"] != ours["run_id"] or sample["weight_sha256"] != ours["sha256"]
            or sample["split_sha256"] != lock["test_split_sha"] or sample["split_sha256"] != baseline["lock"]["test_split_sha"]):
        raise Blocked("Existing AG sample does not match both fixed E120 runs")
    query, gallery = sample["query"], sample["gallery"]
    if (any(row[3] != "Aerial" for row in query) or any(row[3] != "Ground" for row in gallery)
            or len({row[0] for row in gallery}) != len(gallery)):
        raise Blocked("Invalid AG membership in the saved sample")
    cameras = defaultdict(set)
    for _, pid, cam, _ in gallery:
        cameras[pid].add(cam)
    candidates = {row[0]:row for row in query if cameras[row[1]]-{row[2]}}
    if len(candidates)<5:
        from visa_workspace.datasets import test_manifest, train_manifest
        train = train_manifest(spec,root,lock["step"]//120)
        test = test_manifest(spec,root,train)
        if train["sha256"] != lock["identity"]["manifest_sha"] or test["sha256"] != lock["test_split_sha"]:
            raise Blocked("Official metadata does not match the frozen sample")
        for row in test["protocols"]["AG"]["query"]:
            if cameras[row[1]]-{row[2]}:
                candidates.setdefault(row[0],row)
    eligible = sorted(candidates)
    if len(eligible)<5:
        raise Blocked(f"Fixed gallery has only {len(eligible)} eligible queries")
    selected = [candidates[key] for key in Random(0).sample(eligible,5)]
    keys = ("dataset","protocol","model","epoch","run_id","split_sha256","weight_sha256","checkpoint_sha256","readout","gallery_scope")
    selection = {key:sample[key] for key in keys}
    selection.update(seed=0,selection_mode="random_five",rule=RULE,source_sample_sha256=source_sha,
                     eligible_query_keys=eligible,query=selected,gallery=gallery)
    selection["sample_sha256"] = digest(selection)
    destination = folder/"sample_manifest.json"
    if destination.exists() and read(destination) != selection:
        raise Blocked("Random-five output already contains a different selection")
    put(destination,selection)
    log(f"{dataset} | fixed seed 0 selection saved | 5 of {len(eligible)} eligible | gallery {len(gallery):,}")
    return selection


def cache_paths(dataset, args, ours, baseline):
    prefix = dataset.lower()
    workspace = args.settings.resolve().parent/".local"
    key,run_id = ours["experiment_id"],ours["run_id"]
    known = [workspace/"reproduce"/f"{key}_features.npz",
             workspace/"submission-v4/.local/v4-replay"/key/f"{key}_features.npz"]
    proposed = getattr(args,f"{prefix}_cache") or next((p for p in known if p.is_file()),None)
    path = workspace/"runs"/baseline["experiment_id"]/baseline["run_id"]/"features.npz"
    return proposed, getattr(args,f"{prefix}_baseline_cache") or (path if path.is_file() else None)


def infer(root, local, record, spec, selection, folder, batch, proposed, local_weight=None):
    import torch
    from huggingface_hub import try_to_load_from_cache
    from safetensors.torch import load_file
    from visa_workspace.evaluation import load_model
    from visa_workspace.final_v3.runtime import locked_model
    from visa_workspace.train import require_cuda, device_writer

    saved = try_to_load_from_cache(record["repo_id"],record["path"],revision=record["revision"])
    weight = local_weight or (Path(saved) if isinstance(saved,str) else download(record))
    if weight.suffix!=".safetensors" or weight.stat().st_size!=record["bytes"] or sha(weight)!=record["sha256"]:
        raise Blocked("Published E120 weight failed size or SHA256 check")
    require_cuda()
    values = {}
    with device_writer(),torch.inference_mode():
        if proposed:
            _,initialization,_ = inputs(spec,local)
            model,cfg,_,_ = locked_model(spec,initialization,record["lock"]["identity"]["num_classes"],"cuda",0)
            tensors = load_file(str(weight))
            model.load_state_dict(tensors,strict=True)
            del tensors
            model.eval()
        else:
            model,cfg = load_model(spec,record["lock"]["identity"],weight,public=True)
        cfg.defrost()
        cfg.TEST.IMS_PER_BATCH=batch
        cfg.freeze()
        new_features(model,cfg,root,spec["dataset"],selection["query"],selection["gallery"],values,folder,
                     selection["sample_sha256"],batch,dimension=768 if proposed else 1536)
        del model
        torch.cuda.empty_cache()
    return np.stack([values[row[0]] for row in selection["query"]+selection["gallery"]])


def run_dataset(dataset, local, args, original, output):
    from visa_workspace.evaluation import distance

    spec, ours = formal_record(dataset)
    key, model_id = BASELINES[dataset]
    baseline = locate_record(dataset,model_id)
    baseline_spec = PAPER_SPECS[key]
    if baseline["experiment_id"] != key or baseline["lock"]["spec_sha"] != digest(baseline_spec):
        raise Blocked("Baseline differs from the locked paper spec")
    root,_ = dataset_inputs(spec,local)
    folder = output/dataset
    selection = select(dataset,root,original,folder,spec,ours,baseline)
    query, gallery = selection["query"],selection["gallery"]
    rows = query+gallery
    proposed_cache,base_cache = cache_paths(dataset,args,ours,baseline)
    extracted = {}
    rankings = []
    for record,model_spec,cache,proposed in ((ours,spec,proposed_cache,True),(baseline,baseline_spec,base_cache,False)):
        if cache:
            if proposed:
                features = verified_cache(cache,record,required=[r[0] for r in rows])
                matrix = np.stack([features[r[0]] for r in rows])
            else:
                matrix = from_cache(cache,record["lock"],key,rows)
            extracted[record["experiment_id"]] = 0
            log(f"{dataset} | {record['experiment_id']} verified existing feature cache")
        else:
            if selection["gallery_scope"]=="full":
                raise Blocked("Full gallery requires its existing official cache; provide the matching cache path")
            weight = getattr(args,f"{dataset.lower()}_weight") if proposed else None
            matrix = infer(root,local,record,model_spec,selection,folder,args.batch_size,proposed,weight)
            extracted[record["experiment_id"]] = len(rows)
        ranked = ranked_cases(query,gallery,distance(matrix,5,"plain"))
        if [case["path"] for case in ranked] != [row[0] for row in query]:
            raise Blocked("Top-5 results do not preserve all five selected queries")
        rankings.append(ranked)
    result = {k:selection[k] for k in ("dataset","protocol","model","epoch","run_id","weight_sha256","checkpoint_sha256",
                                        "readout","split_sha256","sample_sha256","gallery_scope","selection_mode")}
    result.update(query_size=5,gallery_size=len(gallery),cases=rankings[0])
    put(folder/"cases.json",result)
    paired = dict(result,baseline=key,baseline_run_id=baseline["run_id"],baseline_cases=rankings[1])
    put(folder/"comparison.json",paired)
    receipt = process(dataset,local,output)
    public = {k:result[k] for k in ("dataset","protocol","model","epoch","run_id","weight_sha256","gallery_scope","gallery_size","query_size","selection_mode")}
    successes = sum(case["first_positive_rank"]==1 for case in result["cases"])
    public.update(seed=0,candidate_count=len(selection["eligible_query_keys"]),selection_rule=RULE,
                  baseline=key,baseline_run_id=baseline["run_id"],baseline_weight_sha256=baseline["sha256"],
                  photos_public=False,comparison_status="paired",success_examples=successes,failure_examples=5-successes,
                  inferred_images=extracted,figure=f"report/figures/retrieval/{dataset.lower()}.svg")
    return receipt,public,paired


def run(local,args,original):
    output = original/"random5"
    (output/"paper_assets").mkdir(parents=True,exist_ok=True)
    bundle = output/"public"
    bundle.mkdir(exist_ok=True)
    receipts = []
    summary = read(bundle/"retrieval_examples.json",{}).get("datasets",[])
    public = {row["dataset"]:row for row in summary}
    for dataset in MODELS if args.dataset=="both" else (args.dataset,):
        try:
            receipt,row,paired = run_dataset(dataset,local,args,original,output)
            public_svg(paired,bundle/f"{dataset.lower()}.svg")
            public[dataset] = row
        except (Blocked,OSError,RuntimeError,ValueError,TypeError,KeyError) as exc:
            log(f"{dataset} | BLOCKED | {exc}")
            receipt = dict(dataset=dataset,status="blocked",reason=str(exc),photos_public=False)
            public.pop(dataset,None)
        receipts.append(receipt)
    actual = [public[name] for name in MODELS if name in public]
    put(bundle/"retrieval_examples.json",dict(purpose="Qualitative examples only",datasets=actual))
    history = {row["dataset"]:row for row in read(output/"render_report.json",{}).get("datasets",[])}
    history.update({row["dataset"]:row for row in receipts})
    write_receipts(output,[history[name] for name in MODELS if name in history])
    from visa_workspace.final_v3.dashboard import retrieval_lines
    (bundle/"README_patch.md").write_text("\n".join(retrieval_lines({"datasets":actual})).lstrip()+"\n",encoding="utf-8",newline="\n")
    log(f"Random-five outputs | {output}")
    return 2 if any(row["status"]!="complete" for row in receipts) else 0
