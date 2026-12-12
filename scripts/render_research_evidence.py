"""Verify saved aggregate inputs and regenerate research figures without images or weights."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report/evidence"
ETGM = "research/etgm_usage_allocation/data/capacity_decisions.csv"
EFFICIENCY = "results/efficiency_v3.json"
ABCD = "research/vab_only_pilot/results/abcd-e020/"
SGPS = "research/sgps_offline/results/"
DLFM = "history/local/C-P-E{}/metrics/E020_plain_by_protocol.csv"
VAB = "research/vab_only_pilot/results/vab20-vs-pv4/metrics.csv"


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def verify():
    files = read("report/evidence/manifest.json")["files"]
    for item in files:
        if item["action"] != "restore":
            continue
        path = ROOT / item["destination_path"]
        with path.open("rb") as file:
            actual = file_digest(file, "sha256").hexdigest()
        if actual != item["restored_sha256"]:
            raise ValueError(f"Evidence SHA256 differs: {path.relative_to(ROOT)}")


def collect():
    output = []

    def add(evidence, label, metric, value, dataset, epoch, split, protocol, readout, source, record, field):
        output.append(dict(evidence=evidence, label=label, metric=metric, value=value, dataset=dataset,
                           epoch=epoch, split_role=split, protocol=protocol, readout=readout,
                           source_path=source, source_record=record, source_field=field))

    for row in rows(ETGM):
        cid, rule, group = (row[k] for k in ("checkpoint_id", "rule_id", "group"))
        if cid in ("C-R0", "L-R0"):
            add("B_ETGM", f"{cid} {rule} {group} ({row['fit_m']}E)", "held_slot_pct",
                float(row["held_slot"]) * 100, row["dataset"], 120, "TRAIN_DERIVED_DIAGNOSTIC",
                "", "", ETGM, f"{cid}/{rule}/{group}", "held_slot * 100")
    model_stats = read(EFFICIENCY)["models"]
    for label, key in (("PV8", "C-F-PV8"), ("PV4", "C-F-PV4"), ("M14", "C-F-AFM-GRL-ALIGN")):
        add("A_PERSONVIT", label, "total_params", model_stats[key]["params_total"], "CARGO", 120,
            "CANONICAL_SYNTHETIC_MEASUREMENT", "", "", EFFICIENCY, key, "params_total")
    for tag in (6, 7):
        source = DLFM.format(tag)
        for row in rows(source):
            for metric in ("rank1_pct", "map_pct"):
                add("C_DLFM", f"E{tag}", metric, row[metric], "CARGO", 20, "TRAIN_DERIVED_VALIDATION",
                    row["protocol"], "historical Plain", source, row["protocol"], metric)
    for source in (SGPS+"patch-and-token-ablation/metrics.csv", SGPS+"global-token-2x2/metrics.csv"):
        for row in rows(source):
            if row["mode"] in ("A00", "GLOBAL", "LOCAL_A00", "G02") and row["protocol"]=="ALL":
                add("D_SGPS", row["mode"], "map_pct", row["map_pct"], "CARGO", 120, "TRAIN_SEEN_IN_SAMPLE",
                    "ALL", row["mode"], source, f"{row['mode']}/ALL", "map_pct")
    for row in rows(VAB):
        for metric in ("rank1_pct", "map_pct"):
            add("E_VAB", row["mode"], metric, row[metric], "CARGO", 20, "CANDIDATE_SPLIT_COMPARISON",
                row["protocol"], "pre-BN g-v", VAB, f"{row['mode']}/{row['protocol']}", metric)
    source = ABCD+"A_layer_metrics.csv"
    layers = rows(source)
    for feature in ("Pmean", "Pmax", "Patt", "G", "v"):
        valid = [row for row in layers if row["feature"]==feature and row["protocol"]=="ALL" and row["status"]=="COMPLETE"]
        if valid:
            best = max(valid, key=lambda row: float(row["mAP"]))
            add("E_ABCD", feature, "best_map_pct", best["mAP"], "CARGO", 20, "CANDIDATE_SPLIT_COMPARISON",
                "ALL", feature, source, f"{feature}/ALL/layer={best['layer']}", "mAP")
    source = ABCD+"C1_subtraction_metrics.csv"
    for row in rows(source):
        if row["protocol"]=="AG" and row["status"]=="COMPLETE":
            add("E_ABCD", row["layer"], "subtraction_delta_map_pp", row["delta_mAP_pp"], "CARGO", 20,
                "CANDIDATE_SPLIT_COMPARISON", "AG", "g-v minus g", source, f"AG/layer={row['layer']}", "delta_mAP_pp")
    return output


def write_summary(path, records):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def plot(output, records):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plots = (
        ("expert_slot_coverage", "CARGO C-R0 fixed-ranked held slot coverage (%)", [r for r in records
            if r["metric"]=="held_slot_pct" and r["label"].startswith("C-R0 R1 ")]),
        ("total_params", "Total parameters (millions)", [r for r in records if r["metric"]=="total_params"]),
        ("vab_readouts", "VAB E20 candidate split: best ALL mAP (%)", [r for r in records if r["metric"]=="best_map_pct"]),
        ("layer_subtraction", "VAB E20 candidate split: AG mAP change (pp)", [r for r in records
            if r["metric"]=="subtraction_delta_map_pp"]),
    )
    for filename, title, series in plots:
        if not series:
            raise ValueError(f"No records for {filename}")
        fig, ax = plt.subplots(figsize=(8, 4))
        labels = [r["label"] for r in series]
        values = [float(r["value"]) / (1e6 if filename=="total_params" else 1) for r in series]
        ax.bar(labels, values, color="#237a85")
        ax.set_title(title)
        ax.spines[["top","right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(output / f"{filename}.svg")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=ROOT / ".local/research-evidence", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    verify()
    records = collect()
    args.output.mkdir(parents=True, exist_ok=True)
    write_summary(args.output / "summary.csv", records)
    if not args.verify_only:
        plot(args.output, records)
    print(f"Verified archived hashes and {len(records)} aggregate points")


if __name__ == "__main__":
    main()
