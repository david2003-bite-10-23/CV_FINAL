"""Build the submission inventory and course tables from the locked run evidence."""
from pathlib import Path
from statistics import mean
from urllib.parse import quote

from .spec import PAPER_SPECS, PROTOCOLS, put, read, sha

SOURCE = "https://arxiv.org/html/2605.18192v1"
COMPARISONS = {
    "CARGO": {
        "VDT": ["64.10 / 55.20", "48.12 / 42.76", "82.14 / 71.59", "82.50 / 66.83"],
        "DTST": ["64.42 / 55.73", "50.63 / 43.39", "78.57 / 72.40", "80.00 / 63.31"],
        "SeCap": ["68.59 / 60.19", "69.43 / 58.94", "86.61 / 75.42", "80.00 / 68.08"],
    },
    "LAGPeR": {
        "Explain (without attribute branch)": ["40.48 / 28.89", "32.96 / 31.91", "22.03 / 17.89", "31.82 / 26.23"],
        "VDT": ["40.15 / 28.97", "33.55 / 31.98", "19.50 / 16.45", "31.07 / 25.80"],
        "SeCap": ["41.79 / 30.37", "35.26 / 33.42", "24.39 / 19.24", "33.81 / 27.68"],
    },
}


def course_tables(score, references, benchmark):
    from .final_v3.dashboard import table

    lines = ["## Course result tables", "", "Rank-1 / mAP (%). Team results use the original official evaluator.",
             f"Published comparisons are from [ViSA Tables 1 and 4]({SOURCE}). CARGO published AG uses "
             "the paper protocol, while team AG uses aerial query → ground gallery.", ""]
    references = {row["dataset"]: row["values"] for row in references}
    for ds, control in (("CARGO", "C-R0"), ("LAGPeR", "L-R0-OFFICIAL")):
        protocols = tuple(PROTOCOLS[ds])
        rows = [(method, *values) for method, values in COMPARISONS[ds].items()]
        published = [references[ds][p] for p in protocols]
        if ds == "LAGPeR":
            published.append("34.01 / 28.11")
        rows.append(("ViSA published", *published))
        for label, key in (("ViSA reproduce", control), ("Proposed 768D (Group 2)", f"{control[0]}-F-AFM-GRL-ALIGN")):
            records = [score.get((key, p)) for p in protocols]
            metrics = ("rank1_pct", "map_pct")
            values = [" / ".join(f"{float(row[m]):.2f}" for m in metrics) if row else "—" for row in records]
            if ds == "LAGPeR":
                values.append(" / ".join(f"{mean(float(row[m]) for row in records):.2f}" for m in metrics)
                              if all(records) else "—")
            rows.append((label, *values))
        lines += [f"### {ds} paper comparison", "", table(("Method", *protocols, *(("Average",) if ds == "LAGPeR" else ())), rows), ""]
    lines += ["### CARGO paper efficiency", "",
              f"[ViSA Table 5]({SOURCE}) device and counting conventions differ from our measurements. "
              "Published mAP follows the paper AG convention. Team FPS is measured batch-64 Aerial / Ground throughput.", ""]
    rows = [["SeCap (published)", "58.94", "130.88", "38.81", "276.66", "—"],
            ["ViSA (published)", "69.00", "271.77", "37.53", "429.05", "—"]]
    for label, key in (("ViSA reproduce", "C-R0"), ("Proposed 768D (Group 2)", "C-F-AFM-GRL-ALIGN")):
        fact = benchmark["models"][key]
        view = fact["views"]
        rows.append([label, f"{float(score[key, 'AG']['map_pct']):.2f}", f"{fact['params_total']/1e6:.2f}",
                     f"{view['Aerial/B1']['gflops']:.2f}", " / ".join(f"{view[v+'/B64']['throughput']:.1f}" for v in ("Aerial","Ground")),
                     " / ".join(f"{view[v+'/B1']['median_ms']:.2f}" for v in ("Aerial","Ground"))])
    lines.append(table(("Method", "AG mAP (%)", "Params (M)", "GFLOPs", "FPS", "Median latency (ms)"), rows))
    return lines


def write_manifest(root, weights, benchmark):
    weights = {row["experiment_id"]: row for row in weights}
    rows = []
    for key, spec in sorted(PAPER_SPECS.items(), key=lambda item: (item[1]["dataset"], item[1]["model_id"])):
        record = weights.get(key, {})
        lock = record.get("lock", {})
        run = record.get("run_id")
        directory = Path("results")/"runs"/key/(run or "missing")
        evidence = {p.name: {"path": p.relative_to(root).as_posix(), "sha256": sha(p)}
                    for p in sorted((root/directory).glob("*")) if p.is_file()}
        mid = spec["model_id"]
        purpose = ("Official reproduction" if key in ("C-R0", "L-R0-OFFICIAL") else
                   "768D Proposed" if mid == "M14" else "Ablation" if mid in ("M15", "M16", "M17") else
                   "Frozen comparison" if mid in ("M18", "M19") else "Control")
        weight = {name: record[name] for name in ("repo_id", "revision", "path", "bytes", "sha256") if name in record}
        if weight:
            weight["url"] = f"https://huggingface.co/{weight['repo_id']}/resolve/{weight['revision']}/{quote(weight['path'],safe='/')}"
        rows.append(dict(experiment_id=key, dataset=spec["dataset"], model_id=mid, purpose=purpose, run_id=run,
                         config=f"registry/experiments/{key}.json", training_commit=lock.get("identity", {}).get("code_sha"),
                         train_split_sha=lock.get("identity", {}).get("manifest_sha"), test_split_sha=lock.get("test_split_sha"),
                         evaluator_sha=lock.get("evaluator_sha"), checkpoint_sha=lock.get("weight_sha"), weight=weight,
                         evidence=evidence, canonical_efficiency="results/efficiency_v3.json" if key in benchmark["models"] else None,
                         reproduce=f"python -m visa_workspace.final_v3.reproduce --id {key} --settings local.yaml"))
    put(root/"registry/paper_experiments.json", {"criteria":"E120 / official test / Plain", "experiments":rows})


FROZEN_COLUMNS = ("dataset", "experiment_id", "variant", "status", "run_id", "training", "weight",
                  "epoch", "plain", "frozen_evidence", "weight_manifest", "efficiency",
                  "protocols", "rank1_pct", "map_pct")


def frozen_report(root, planned_rows):
    """Summarize archived E120 evidence without changing registry state."""
    records = {row["experiment_id"]: row
               for row in read(root/"registry/paper_experiments.json")["experiments"]}
    for dataset, key, variant, planned_status in planned_rows:
        record = records[key]
        run_id = record["run_id"]
        source = record["evidence"].get("plain.json", {}).get("path", "")
        plain = read(root/source, []) if source else []
        evaluated = ({r["protocol"] for r in plain} == set(PROTOCOLS[dataset])
                     and all(r["epoch"] == 120 and r["run_id"] == run_id and r["postproc"] == "plain" for r in plain))
        frozen = record["evidence"].get("frozen_parameters.json", {}).get("path", "")
        published = bool(record["weight"].get("revision") and record["weight"].get("sha256"))
        yield (dataset, key, variant, "EVALUATED" if evaluated else planned_status, run_id,
               "TRAINED" if evaluated else "", "WEIGHT_PUBLISHED" if published else "",
               120 if evaluated else "", source, frozen, "weights/manifest.json" if published else "",
               record["canonical_efficiency"],
               *(";".join(str(row[field]) for row in plain) for field in ("protocol", "rank1_pct", "map_pct")))
