"""Render the v3 public views without rewriting the archived research package."""
import csv
from pathlib import Path
import re
from urllib.parse import quote

from ..spec import (ARCHIVED_FROM_ACTIVE, PAPER_SPECS, PROTOCOLS, ROOT, UNCLAIMABLE,
                    V3_EFFICIENCY_TASK, V3_SPECS, read)
from .efficiency import EFFICIENCY_MAIN

# Left out of the README only. Registry records, results, weights and report tables stay complete.
README_HIDDEN_MODELS = frozenset({"M04", "M05", "M10", "M12", "M13", "M20"})


EFFICIENCY_SOURCE = "results/efficiency_v3.json"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def table(fields, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in (fields, ["---"]*len(fields), *rows))


def validate_public(text):
    identifiers = "|".join(re.escape(k) for k in sorted(ARCHIVED_FROM_ACTIVE))
    if re.search(rf"\b(?:M06|M07|M09|M11|{identifiers})\b|αQE|re-ranking|MASTER_LAGPER_RETRIEVAL", text, re.I):
        raise ValueError("The v3 README contains a retired identifier or extra post-processing")


def rolling_handoff_display(state):
    if state.get("status") != "TODO" or state.get("phase") != "handoff_available" or state.get("owner"):
        return None
    offer = state.get("rolling_handoff") or {}
    epoch, target = state.get("current_epoch"), state.get("target_epoch")
    repo, revision, path = (offer.get(k) or "" for k in ("repo_id", "revision", "path"))
    if (type(epoch) is not int or type(target) is not int or not 0 < epoch < target
            or offer.get("epoch") != epoch or offer.get("resume_epoch") != epoch + 1
            or offer.get("anonymous_download_verified") is not True
            or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not re.fullmatch(r"[a-f0-9]{40}", revision)
            or not path or any(part in ("", ".", "..") for part in path.split("/"))):
        return "待核對續訓檔", "否", epoch or 0
    url = f"https://huggingface.co/{repo}/tree/{revision}/{quote(path, safe='/')}"
    return "等待他人繼續訓練", f"[接手續訓]({url})", f"{epoch}/{target}"


def retrieval_lines(retrieval):
    lines = ["", "## Retrieval Visualization", "",
             "ViSA (Reproduced) vs. Ours (M14) · E120 · Aerial-to-Ground Plain Top-5 · qualitative examples only.",
             "Five queries per dataset were randomly sampled without replacement (seed 0), independent of retrieval outcomes.",
             "Green and red indicate correct and incorrect identity matches."]
    for row in retrieval["datasets"]:
        scope = ("Full official gallery" if row["gallery_scope"]=="full" else "Sampled gallery")
        lines += ["",f"### {row['dataset']}", "",
                  f"{scope} ({row['gallery_size']:,} images); {row['query_size']} selected queries.",
                  "", f"![{row['dataset']} anonymous paired ranking]({row['figure']})"]
    lines += ["", "Photo figures are available for authorized course use only.",
              "[Run summary](report/retrieval_examples.json) · [Local generator](scripts/generate_retrieval_examples_lite.py) · "
              "[Matched-query comparison](scripts/compare_retrieval_examples.py) · "
              "[Render-only photo layout](scripts/render_retrieval_examples.py)", "",
              "    python scripts/generate_retrieval_examples_lite.py --settings local.yaml --dataset both --random-five",
              "    python scripts/render_retrieval_examples.py --settings local.yaml --dataset both --output .local/retrieval_examples/random5"]
    return lines


def render(metrics=None, efficiency=None, weights=None, root=ROOT):
    snapshot = read(root/"registry/snapshot.json", {})
    states = snapshot.get("states", {})
    staged = read(root/"registry/v3/tasks.json")
    policies = staged["models"]
    active = PAPER_SPECS
    active = dict(sorted(active.items(), key=lambda item: (item[1]["dataset"], item[1]["model_id"])))
    shown = {k for k, v in active.items() if v["model_id"] not in README_HIDDEN_MODELS}
    metrics = metrics if metrics is not None else csv_rows(root/"results/MASTER_RESULTS.csv")
    benchmark = read(root/EFFICIENCY_SOURCE)
    weights = weights if weights is not None else read(root/"weights/manifest.json", [])
    references = read(root/"results/published/reference.json", [])
    score = {(r["experiment_id"], r["protocol"]): r for r in metrics
             if r["postproc"] == "plain" and r["experiment_id"] in active}
    text = ["# ViSA Aerial–Ground Person Re-Identification", "", "Group 2 · CV Final Project", "", "## Project overview", "",
            "以 CVPR 2026 ViSA 為基礎，檢驗逐層視角去偏、對抗式視角監督與跨域對齊。"
            "保留官方復現、控制組、消融、凍結對照、共同效能及成功／失敗檢索圖。 [論文與來源](docs/SOURCES.md)",
            "", "## 正式訓練 Checklist", "",
            "M14 為正式方法，M15–M17 為消融，M18–M19 為凍結對照。Frozen 組採用[正規化 Triplet](docs/specs/FROZEN_NORMALIZED_TRIPLET.md)。",
            "", "「驗收」只在 registry 跑完 finalize（COMPLETED）時打勾。本專案各模型都只做到訓練、Plain 與發布，沒有執行 finalize（v3 的操作入口也沒有這個階段），所以目前全部是 ☐，不代表結果有問題。各模型的 Plain 成績、權重與效能見下方表格。"]
    text[4:4] = [
        '## Submission Quick Start',
        '',
        '1. 解壓 `Group2_Code.zip`，在專案根目錄依[環境說明](ENVIRONMENT.md)設定既有 requirements 與 [local.example.yaml](local.example.yaml)。CARGO 依官方來源取得，LAGPeR 由課程 Moodle 手動下載。',
        '2. 依[初始化清單](registry/research_lock.json)取得固定 JX／PersonViT Teacher E240，使用[既有轉換程式](tools/convert_personvit.py)。正式 E120 從[實驗索引](registry/paper_experiments.json)或[權重清單](weights/manifest.json)選擇。',
        '3. [重現指令](report/REPRODUCIBILITY.md)列出 E120 評估、舊版 evaluator 來源、E0 訓練、效能與檢索圖。 [正式結果與 Frozen 摘要](report/tables/) · [驗收紀錄](SUBMISSION_QA.md)',
        '',
    ]
    for ds in PROTOCOLS:
        rows = []
        for k, spec in active.items():
            if spec["dataset"] != ds or k not in shown:
                continue
            state = states.get(k, {})
            policy = policies.get(k)
            phase = state.get("status", "TODO")
            complete = state.get("current_epoch") == 120
            verified = phase == "COMPLETED"
            if policy and (not policy["can_claim"] or not state):
                phase = policy["status"]
            enabled = policy["can_claim"] if policy else k not in UNCLAIMABLE
            claim = (enabled and state.get("status", "TODO" if policy else "") == "TODO" and not state.get("owner")
                     and state.get("phase") not in ("blocked", "paused") and not state.get("handoff_to"))
            claim_label, epoch = ("是" if claim else "否"), (state.get("current_epoch") or 0)
            handoff = rolling_handoff_display(state)
            if handoff:
                phase, claim_label, epoch = handoff
            rows.append([f"{spec['model_id']} {spec['label']} (`{k}`)", claim_label,
                         state.get("owner") or "—", ("完訓" if complete or verified else phase), epoch,
                         "☑" if complete or verified else "☐"])
        text += ["", f"### {ds}", "", table(("模型／任務","是否可以認領","負責人","狀態","Epoch","完訓"), rows)]
    text += ["", "## 原始 ViSA", "",
             "VAB 產生 G 與 V，ETGM 路由 Shared／Aerial／Ground Experts，DLFM 聚合局部資訊。"
             "原生特徵串接後以 cosine 排名。CARGO 論文 A↔G 與原始程式單向 A→G 分列。 [官方版本與差異](docs/SOURCES.md)",
             "", "## 資料集與受控 Baseline", "",
             "CARGO 官方 ALL／AG／GG／AA，LAGPeR 官方 AG／GA／GAG。LAGPeR 的官方 JX8 Top-3 與團隊 Top-2 使用各自的既有 run。"
             "兩組 PersonViT 控制沿用 E240 和各資料集原生網格。",
             "", "**研究動機與佐證：** 本研究由 PersonViT 預訓練與 ETGM 容量分析出發，經局部特徵與 Patch 選取診斷，轉向 VAB 全域特徵精煉。相關原始數據、分析程式、來源及限制見 [Research Evidence](report/RESEARCH_MOTIVATION.md)。",
             "", "[Validation and model-selection provenance](docs/VALIDATION_PROVENANCE.md)",
             "", "## Proposed 方法", "",
             "```mermaid", "flowchart LR", " I[影像] --> E[PersonViT 與 VAB]", ' E --> A["12 次共享 V-only AFM"]',
             ' A --> H["H：最後 AFM 後的 G′"]', " H --> M[跨域 Mapper]",
             ' M --> F["F：pre-BN 768d"]', " H --> D[Intra Loss]", " H --> R[GRL 與 View CE]",
             " F --> C[跨域 GCPA]", " F --> P[Plain cosine]", "```", "",
             "最終 V 保留一般 View CE。移除 AFM 的組別恢復原版固定減法，移除 Alignment 的組別以 H 檢索。",
             "", "## 固定訓練條件", "",
             "120 epochs，SGD，cosine，warmup 2,000，seed 0，AC 與 AMP 強制開啟。CARGO B256／200 steps，LAGPeR B128／318 steps。"
             "可訓練的 PersonViT encoder 與 View Tokens 用 0.0016，AFM、GRL、Mapper 與 ReID heads 用 0.008。"
             "固定 E120 後評估完整官方測試集。新方法輸出 pre-BN 768d，原 ViSA 沿用 native readout。",
             "", "## Main results", "", "每格為 Rank-1 / mAP（%）。"]
    historical_rows, plain_rows, ablation_rows, frozen_rows = [], [], [], []
    historical_table, new_table = [], []
    columns = tuple(dict.fromkeys(p for protocols in PROTOCOLS.values() for p in protocols))

    def scores(ds, key, records):
        values = {}
        for protocol in PROTOCOLS[ds]:
            fact = score.get((key, protocol))
            if fact:
                values[protocol] = f"{float(fact['rank1_pct']):.2f} / {float(fact['map_pct']):.2f}"
                records.append((ds, key, protocol, fact["rank1_pct"], fact["map_pct"], fact["run_id"]))
            elif key in V3_SPECS:
                records.append((ds, key, protocol, "", "", ""))
        return [ds, f"{active[key]['model_id']} {active[key]['label']}", *[values.get(p, "—") for p in columns]]

    for ds in PROTOCOLS:
        ids = [k for k in V3_SPECS if active[k]["dataset"] == ds]
        history_ids = [k for k in active
                       if k not in V3_SPECS and active[k]["dataset"] == ds
                       and any((k, p) in score for p in PROTOCOLS[ds])]
        historical_table.extend([ds, f"[{r['label']}]({r['source']})", *[r["values"].get(p, "—") for p in columns]]
                                for r in references if r["dataset"] == ds)
        for k in history_ids:
            row = scores(ds, k, historical_rows)
            if k in shown:
                historical_table.append(row)
        new_table.extend(scores(ds, k, plain_rows) for k in ids)
        ablation_rows.extend((ds,k,active[k]["label"],policies[k]["status"]) for k in ids if not active[k]["frozen"])
        frozen_rows.extend((ds,k,active[k]["label"],policies[k]["status"]) for k in ids if active[k]["frozen"])
    text += ["", "### 歷史 Plain", "", table(("資料集", "模型", *columns), historical_table),
             "", "### 新版正式 Plain", "", "固定 E120 後填入官方測試結果。— 代表尚無結果或該資料集無此協議。",
             "", table(("資料集", "模型", *columns), new_table),
             "", "## 三模組消融", "",
             table(("資料集","實驗","變體"), [row[:3] for row in ablation_rows]),
             "", "## Frozen 比較", "", table(("資料集","實驗","變體"), [row[:3] for row in frozen_rows]),
             "", "## 獨立 Efficiency Table", "",
             f"`{V3_EFFICIENCY_TASK}`，{benchmark['gpu']} 單機集中量測，FP32、256×128。"
             "參數單位為百萬，推論參數只計前向實際用到的部分。GFLOPs 為單張影像，MAC×2。"
             "延遲為單張中位數，吞吐與峰值顯存為 batch 64。A／G 為 Aerial／Ground。",
             "", f"單張延遲波動較大，速度比較以 batch 64 吞吐為準。 [量測數據]({EFFICIENCY_SOURCE})"]
    eff_rows = []
    for ds in PROTOCOLS:
        rows = []
        for k, spec in active.items():
            if spec["dataset"] != ds or k not in EFFICIENCY_MAIN:
                continue
            fact = benchmark["models"].get(k)
            label = f"{spec['model_id']} {spec['label']}"
            if not fact:
                rows.append([label, *["—"]*7])
                continue
            views = fact["views"]
            one, many = ([views[f"{view}/B{n}"] for view in ("Aerial", "Ground")] for n in (1, 64))
            rows.append([label, *[f"{fact[f'params_{name}']/1e6:.2f}" for name in ("total", "trainable", "inference_active")],
                         f"{one[0]['gflops']:.2f}", " / ".join(f"{v['median_ms']:.2f}" for v in one),
                         " / ".join(f"{v['throughput']:.1f}" for v in many),
                         f"{max(v['peak_allocated'] for v in many)/2**20:.0f}"])
            eff_rows.extend((ds, k, fact["run_id"], name, fact["params_total"], fact["params_trainable"],
                             fact["params_inference_active"], v["gflops"], v["median_ms"], v["throughput"],
                             v["peak_allocated"]) for name, v in views.items())
        text += ["", f"### {ds} 效能", "", table(("模型", "總參數", "可訓練", "推論參數", "GFLOPs",
                 "延遲 ms（A / G）", "吞吐 img/s（A / G）", "峰值顯存 MiB"), rows)]
    retrieval_source = "report/retrieval_examples.json"
    retrieval = read(root/retrieval_source)
    if retrieval:
        text += retrieval_lines(retrieval)
    text += ["", "## 可重現性與限制", "",
             "單一 seed。基準組與新方法可能有 readout 與來源差異。新版一般組啟動時仍會檢查資料、初始化權重與 CUDA。",
             "", "從公開權重重測任一 v3 模型的 Plain 成績並和記錄比對：`python -m visa_workspace.final_v3.reproduce --id <實驗 ID> --settings local.yaml`。 [重現說明](report/REPRODUCIBILITY.md)",
             "[v3 規格](docs/specs/ViSA_Final_Locked_Implementation_Spec_v3.md) · "
             "[環境](ENVIRONMENT.md) · [操作入口](docs/FINAL_V3_MIGRATION.md) · [正式報告索引](report/FINAL_V3.md)",
             "", "### 權重", ""]
    from urllib.parse import quote
    text += [table(("實驗","E120"), [[r["experiment_id"], f'[固定版本](https://huggingface.co/{r["repo_id"]}/resolve/'
                      f'{r["revision"]}/{quote(r["path"], safe="/")})'] for r in sorted((w for w in weights if w["experiment_id"] in shown),
                                      key=lambda w: list(active).index(w["experiment_id"]))])]
    from ..submission import FROZEN_COLUMNS, course_tables, frozen_report, write_manifest
    text += ["", *course_tables(score, references, benchmark), "", "## Quick Start", "",
             "[Environment and dataset setup](ENVIRONMENT.md) · [Reproduction commands](report/REPRODUCIBILITY.md) · "
             "[Experiment manifest](docs/PAPER_EXPERIMENTS.md) · [Submission QA](SUBMISSION_QA.md)", ""]
    write_manifest(root, weights, benchmark)
    output = "\n".join(text)
    validate_public(output)
    (root/"README.md").write_text(output, encoding="utf-8", newline="\n")
    for name, header, rows in (
        ("FINAL_PLAIN_RESULTS", ("dataset", "experiment_id", "protocol", "rank1_pct", "map_pct", "run_id"), plain_rows),
        ("FINAL_HISTORICAL_PLAIN_RESULTS", ("dataset", "experiment_id", "protocol", "rank1_pct", "map_pct", "run_id"), historical_rows),
        ("FINAL_ABLATIONS", ("dataset","experiment_id","variant","status"), ablation_rows),
        ("FINAL_FROZEN", FROZEN_COLUMNS, frozen_report(root, frozen_rows)),
        ("FINAL_EFFICIENCY", ("dataset","experiment_id","run_id","view_batch","params_total","params_trainable",
                              "params_inference_active","gflops","latency_median_ms","throughput_img_s","peak_allocated_bytes"), eff_rows)):
        with (root/"report/tables"/f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
    from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
    from ..spec import put, sha

    sources = ["README.md", EFFICIENCY_SOURCE, "report/FINAL_V3.md", "docs/FINAL_V3_SOURCE_AUDIT.md",
               "docs/FINAL_V3_ACCEPTANCE.md", "docs/FINAL_V3_B2_ACCEPTANCE.md", "docs/FROZEN_PV8_ANOMALY_AUDIT.md",
               "docs/FINAL_V3_MIGRATION.md", "docs/specs/FROZEN_NORMALIZED_TRIPLET.md", "registry/v3/resolved_method.json",
               "registry/v3/tasks.json", "docs/specs/ViSA_Final_Locked_Implementation_Spec_v3.md"]
    if retrieval:
        sources.append(retrieval_source)
        sources += [item["figure"] for item in retrieval["datasets"] if item.get("figure")]
    sources += [p.relative_to(root).as_posix() for p in sorted((root/"report/tables").glob("FINAL_*.csv"))]
    provenance = root/"report/FINAL_V3_PROVENANCE.json"
    put(provenance, {"sources":[{"file": file, "sha256": sha(root/file)} for file in sources]})
    sources += [provenance.relative_to(root).as_posix()]
    local = root/".local"
    local.mkdir(exist_ok=True)
    package = local/"FINAL_V3_REPORT_PACKAGE.zip"
    with ZipFile(package, "w", compression=ZIP_DEFLATED) as archive:
        for name in sources:
            entry = ZipInfo(name)
            entry.compress_type = ZIP_DEFLATED
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, (root/name).read_bytes())
