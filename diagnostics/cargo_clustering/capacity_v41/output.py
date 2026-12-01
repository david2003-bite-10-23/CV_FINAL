"""Publication of local reports from the immutable per-group evidence."""
import csv
import json
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visa_workspace.spec import read
from report import table

GROUPS = ("shared", "aerial", "ground")


def csv_file(out, name, records):
    if not records:
        return
    fields = list(dict.fromkeys(k for row in records for k in row))
    with (out / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in records:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def fig_save(fig, out, name):
    destination = out / f"{name}.png"
    fig.savefig(destination, dpi=135, bbox_inches="tight")
    plt.close(fig)
    return destination


def extract_stat(record, key, field="mean"):
    nested = record.get(key)
    return None if nested is None else nested[field]


def figures(out, group, rows, gains, original, routes, sensitivity, folder, n):
    result = []
    main = [r for r in rows if r["m"] > 1]
    m = [r["m"] for r in main]
    if not main:
        return result
    heading = f"C02 PV8 E120 / {group} / full train-source held-out n={n:,}"
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0,0].plot(m, [extract_stat(r["geometry"], "angular") for r in main], "o-")
    axes[0,0].set_title("Angular loss")
    axes[0,1].plot(m, [extract_stat(r["geometry"], "silhouette") for r in main], "o-")
    axes[0,1].set_title("Cosine silhouette")
    axes[1,0].plot(m, [np.median([s["ari"] for s in r["stability"]]) for r in main], "o-", label="ARI")
    axes[1,0].plot(m, [np.median([s["ami"] for s in r["stability"]]) for r in main], "o-", label="AMI")
    axes[1,0].legend()
    axes[1,0].set_title("80% fitting PID refits")
    if gains:
        entries = [r for r in gains["rows"] if r["m"] > 1]
        grid = [r["m"] for r in entries]
        first = [r["mean"] for r in entries]
        lo, hi = np.asarray([r["ci95"] for r in entries]).T
        axes[1,1].plot(grid, first, "o-", label="Nearest-2")
        axes[1,1].fill_between(grid, lo, hi, alpha=.18, label="95% fixed-center PID bootstrap")
        axes[1,1].plot(m, [extract_stat(r["reconstruction"], "oracle") for r in main], "o-", label="Pair oracle")
        axes[1,1].legend(fontsize=7)
    axes[1,1].set_title("Squared L2 reconstruction")
    bad = [r["m"] for r in main if not r["fit"]["converged"]]
    for ax in axes.flat:
        ax.set_xlabel("M")
        for value in bad:
            ax.axvline(value, color="red", linestyle=":", alpha=.35)
    fig.suptitle(heading + "\nRed dotted: nonconverged fit")
    fig.tight_layout()
    result.append(fig_save(fig, out, f"{group}_capacity"))

    if routes:
        fig, axes = plt.subplots(3, 5, figsize=(16, 9), sharey=True)
        for ax, (count, record) in zip(axes.flat, routes.items()):
            data = sorted(record["held"]["experts"], key=lambda e: (-e["slot"], e["expert"]))
            index = np.arange(len(data))
            ax.bar(index-.18, [e["first_rate"] for e in data], width=.36, label="first")
            ax.bar(index+.18, [e["second_rate"] for e in data], width=.36, label="second")
            ax.set_title(f"M={count}" + (" *" if count in bad else ""))
            ax.set_xticks([])
        axes[0,0].legend(fontsize=8)
        fig.suptitle(heading + "\nGeometry Router, ranked by slot share (* nonconverged)")
        fig.tight_layout()
        result.append(fig_save(fig, out, f"{group}_geometry_top2"))

    if original:
        data = original["held"]["experts"]
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        index = np.arange(len(data))
        for delta, kind in zip((-.24,0,.24), ("first_rate","second_rate","weight"), strict=True):
            axes[0,0].bar(index+delta, [e[kind] for e in data], width=.24, label=kind)
        axes[0,0].legend(fontsize=8)
        axes[0,0].set_title("Original Router")
        image = axes[0,1].imshow(original["held"]["pairs"], cmap="Blues")
        fig.colorbar(image, ax=axes[0,1])
        axes[0,1].set(xlabel="Second expert", ylabel="First expert", title="Ordered pairs")
        for ax, record, label in ((axes[1,0], original, "Original"), (axes[1,1], routes.get(8), "Geometry M=8")):
            if record:
                for kind in ("slot", "pair", "any", "weight"):
                    if kind in record["coverage"][0]:
                        ax.plot([r["keep"] for r in record["coverage"]],
                                [r[kind] for r in record["coverage"]], "o-", label=kind)
                ax.legend(fontsize=8)
            ax.set(xlabel="Retained (fitting ranking)", ylabel="Held-out coverage", title=label)
        fig.suptitle(heading)
        fig.tight_layout()
        result.append(fig_save(fig, out, f"{group}_routing"))

    projection = folder / "projection.npz"
    if projection.is_file() or sensitivity:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        if projection.is_file():
            with np.load(projection, allow_pickle=False) as data:
                p, views = data["held"], data["view"]
            for view in np.unique(views):
                subset = p[views == view]
                axes[0].scatter(*subset.T, s=4, alpha=.3, label=str(view))
            axes[0].legend()
        axes[0].set_title("Fitting PCA, held-out projection")
        plotted = set()
        for case in sensitivity or []:
            kind = case["subset"]
            metric = case["metrics"]
            axes[1].plot([r["m"] for r in metric], [r["mean"] for r in metric], "o-",
                         alpha=.4, label=kind if kind not in plotted else None)
            plotted.add(kind)
        if plotted:
            axes[1].legend(fontsize=5)
        axes[1].set_title("Subset sensitivity, one line per seed")
        fig.suptitle(heading)
        fig.tight_layout()
        result.append(fig_save(fig, out, f"{group}_controls"))
    return result


def publish(out, manifest, coverage, checkpoint):
    lines = ["# CARGO ETGM v4.1 固定 Top-2 容量診斷", "",
             f"**執行狀態 {manifest['status']}**　|　**C02／PersonViT 8 Experts E120**", "",
             "本次範圍為單一權重、官方 train 來源 100%，保留 fitting／held-out PID 分割。"
             "C02 的正式 E120 權重可能已訓練過兩個子集合的身分，"
             "因此 held-out 只隔離本次中心擬合和容量診斷，不能解讀成模型未見身分或正式測試表現。"
             "幾何 Router 與實際 Router 的使用率均不直接換算 Expert 數。", "",
             f"執行範圍 {manifest['stages']}。"
             f"失敗類型 {manifest.get('failure', '無')}。"
             "未完成的階段可重跑同一命令。", ""]
    if checkpoint:
        lines += [f"權重狀態 **{checkpoint['compliance']}**，"
                  f"實際／總輪數 {checkpoint['epoch']}／{checkpoint['schedule_epochs']}，"
                  f"View Token LR {checkpoint['view_token_lr']}（{checkpoint['view_token_lr_evidence']}）。",
                  "", f"權重 SHA256 `{checkpoint['checkpoint_sha']}`。", ""]
        for note in checkpoint["warnings"] + checkpoint["missing_evidence"]:
            lines += [f"- {note}"]
        if checkpoint["warnings"] or checkpoint["missing_evidence"]:
            lines += [""]
    lines += table(["Group", "Split", "預期全量", "擷取", "有效", "排除", "PID"],
                   [(r["group"], r["split"], r["expected_population"], r.get("extracted"),
                     r.get("valid"), r.get("excluded"), r["sample_pids"]) for r in coverage])
    overview = []
    for group in GROUPS:
        capacity = read(out / "C02" / group / "capacity.json")
        if capacity:
            d = {r["m"]: r["mean"] for r in capacity["rows"]}
            shifts = {(r["start"], r["end"]): [r["delta"], r["ci95"]] for r in capacity["comparisons"]}
            overview.append((group, *(d.get(m) for m in (2,4,6,8)), shifts.get((4,6)),
                             shifts.get((6,8)), capacity["elbow_m"]))
    if overview:
        lines += table(["Group", "D(2)", "D(4)", "D(6)", "D(8)", "4→6 Δ／95% CI", "6→8 Δ／95% CI",
                        "描述性轉折 M"], overview)
    lines += ["M=1 僅作單中心誤差參考。M=2 時每筆必選兩中心，"
              "滿覆蓋屬數學定義。重建收益 CI 使用 held-out PID 配對重抽樣 1,000 次，"
              "重擬合中心的變異另列。幾何曲線依 fitting 派送次數鎖定保留順序。"
              "未收斂的 M 不用於容量閾值。E20、PV4 與跨權重比較依指定範圍未執行。", ""]
    sheets = dict(coverage_audit=coverage,
                  checkpoint_audit=[checkpoint] if checkpoint else [])
    plot_dir = out / "figures"
    plot_dir.mkdir(exist_ok=True)
    plots = []
    for group in GROUPS:
        folder = out / "C02" / group
        done = read(folder / "complete.json")
        rows = [read(p) for p in sorted(folder.glob("M[0-9][0-9].json"))]
        records = {r["m"]: r for r in rows}
        gains = read(folder / "capacity.json")
        sensitivity = read(folder / "sensitivity.json", [])
        controls = read(folder / "controls.json")
        routes = {m: read(folder / f"router_M{m:02}.json") for m in range(2,17)
                  if (folder / f"router_M{m:02}.json").is_file()}
        original = read(folder / "original_router.json")
        lines += [f"## {group}", "", f"執行狀態 **{manifest['stages'][group]}**。", ""]
        if done:
            lines += [f"Fitting {done['fit']:,} 張／{done['fit_pids']:,} PID。"
                      f"Held-out {done['held']:,} 張／{done['held_pids']:,} PID。", ""]
        n_h = next((r["sampled"] for r in coverage if r["group"]==group and r["split"]=="held"), None)
        n_pid = next((r["sample_pids"] for r in coverage if r["group"]==group and r["split"]=="held"), None)
        common = dict(checkpoint="C02", epoch=120, experts=8, group=group, split="held",
                      subset="100% train source", seed=manifest["seed"], n_images=n_h, n_pids=n_pid)
        def add(name, values, **extra):
            sheets.setdefault(name, []).append(dict(common, **extra) | values)
        recon = {r["m"]: r for r in gains["rows"]} if gains else {}
        cells = []
        for m, record in records.items():
            geom, stable = record["geometry"], record["stability"]
            score = extract_stat(geom, "silhouette")
            ari = [r["ari"] for r in stable if r["converged"]]
            median_ari = float(np.median(ari)) if ari else None
            ok = record["fit"]["converged"]
            add("clustering_metrics", geom, m=m, converged=ok, method="spherical")
            for draw in stable:
                add("cluster_stability", draw, m=m, method="80% fitting PID refit")
            add("reconstruction_metrics", dict(record["reconstruction"], **{k: v for k,v in recon.get(m,{}).items()
                if k!="m"}), m=m, converged=ok, method="fixed nearest-2" if m>1 else "single reference")
            route = routes.get(m)
            cells.append((m, ok, extract_stat(geom, "angular"), score, median_ari,
                          recon.get(m, {}).get("mean"), recon.get(m, {}).get("pid_equal"),
                          extract_stat(record["reconstruction"], "oracle"),
                          route["held"]["effective"] if route else None,
                          route["thresholds"]["slot"]["0.9"] if route else None,
                          route["thresholds"]["pair"]["0.9"] if route else None,
                          route["thresholds"]["slot"]["0.95"] if route else None,
                          route["thresholds"]["pair"]["0.95"] if route else None))
        if cells:
            lines += table(["M", "收斂", "Angular loss", "Cosine silhouette", "ARI 中位",
                            "Nearest-2 D", "PID 等權 D", "Oracle D", "幾何有效中心",
                            "90% Slot m", "90% Pair m","95% Slot m", "95% Pair m"], cells)
        if gains:
            comparisons = gains["comparisons"]
            lines += table(["起點 M", "終點 M", "D 差", "相對收益", "PID 配對 95% CI"],
                           [(r["start"], r["end"], r["delta"], r["relative"], r["ci95"]) for r in comparisons])
            for r in comparisons:
                add("capacity_gains", r, method="paired held-out PID bootstrap")
            lines += [f"收益 80／90／95% 所需 M {gains['gain_threshold']}。"
                      f"距最低 D 的容忍度敏感度 {gains['tolerance']}。"
                      f"描述性轉折 M {gains['elbow_m']}（{gains['elbow_rule']}）。"
                      f"最低有效 D 位於 M=16 上限 {gains['upper_boundary']}。", ""]
            add("capacity_candidates", {k:v for k,v in gains.items() if k not in ("rows","comparisons")},
                method="objective thresholds; no Expert recommendation")
        if controls:
            lines += ["### 結構對照", "",
                      f"PCA 解釋比例 {controls['structure']['pca_explained']}。"
                      f"HDBSCAN fitting 群數與噪點 {controls['structure']['hdbscan']}。"
                      "密度式分群未對 held-out 指派。", ""]
            lines += table(["M", "Seed", "單峰參考 Silhouette", "參考收斂"],
                           [(r["m"], r["seed"], extract_stat(r, "silhouette"), r["converged"])
                            for r in controls["null"]])
        screen = read(folder / "structure_screen.json")
        if screen:
            lines += [f"自然群探索篩查 {screen['status']}，可供比對的 M {screen['candidates']}。"
                      "篩查以 silhouette、PID 重擬合穩定性、最小群大小及單峰參考為準。", ""]
        if sensitivity:
            lines += table(["控制類型", "Seed", "Fitting／PID", "Held／PID", "D(M=2,4,6,8,16)"],
                           [(r["subset"], r["seed"], f"{r['fit']:,}／{r['fit_pids']}",
                             f"{r['held']:,}／{r['held_pids']}", [m["mean"] for m in r["metrics"]])
                            for r in sensitivity])
            for case in sensitivity:
                for row in case["metrics"]:
                    add("balanced_sensitivity", row, **{k:v for k,v in case.items() if k!="metrics"})
        if original:
            experts = original["held"]["experts"]
            lines += ["### 原始 Router", "",
                      f"Linear 重播誤差上限 {original['replay']['replay_max_abs']:.6g}，"
                      f"近 tie 樣本 {original['replay']['replay_near_tie_rows']}。"
                      f"Slot／權重有效數 {original['held']['effective']:.3f}／"
                      f"{original['held']['weight_effective']:.3f}。"
                      f"達 90／95% 所需保留數 {original['thresholds']}。", ""]
            if max(e["hit"] for e in experts) >= .99 or max(e["weight"] for e in experts) >= .90:
                lines += ["**集中警告。** 至少一個 Expert 幾乎每筆被選，或占有至少 90% 的總混合權重。", ""]
            lines += table(["Expert", "首選數", "次選數", "Hit rate", "Slot share", "混合權重占比"],
                           [(e["expert"], e["first"], e["second"], e["hit"], e["slot"], e["weight"])
                            for e in experts])
        for key, route in [("original", original), *routes.items()]:
            if not route:
                continue
            original_flag = key == "original"
            m = None if original_flag else key
            method = "original" if original_flag else "geometry"
            for split in ("fit", "held"):
                sizes = next((r for r in coverage if r["group"] == group and r["split"] == split), {})
                for e in route[split]["experts"]:
                    add(f"{method}_router_experts", e, m=m, method=method, split=split,
                        n_images=sizes.get("sampled"), n_pids=sizes.get("sample_pids"))
            for row in route["coverage"]:
                add("router_coverage", row, m=m, method=method)
            for kind, assoc in route.get("original_association",{}).items():
                add("cluster_router_association", assoc, m=m, method=kind)
        if main_plots := figures(plot_dir, group, rows, gains, original, routes, sensitivity, folder, n_h or 0):
            plots.extend(main_plots)
            lines += [" ".join(f"[{p.stem}](figures/{p.name})" for p in main_plots), ""]
    for name, records in sheets.items():
        csv_file(out, name, records)
    report = out / "report.md"
    report.write_text("\n".join(lines)+"\n", encoding="utf-8")
    bundle = out / "report_bundle.zip"
    temp = bundle.with_suffix(".tmp")
    with ZipFile(temp, "w", ZIP_DEFLATED) as zipped:
        for path in [report, *sorted(out.glob("*.csv")), *plots,
                     *[out / n for n in ("manifest.json","feature_manifest.json","checkpoint_audit.json")],
                     *sorted((out/"C02").glob("*/*.json"))]:
            if path.is_file():
                zipped.write(path, path.relative_to(out).as_posix())
    temp.replace(bundle)
    return report, bundle
