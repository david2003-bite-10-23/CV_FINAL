"""Render the v3 public views without rewriting the archived research package."""
import csv
from pathlib import Path
import re

from ..spec import (ARCHIVED_FROM_ACTIVE, CONCAT_SPECS, FORMAL_MAIN, FORMAL_SPECS, PROTOCOLS,
                    ROOT, SPECS, UNCLAIMABLE, V3_BASELINES, V3_EFFICIENCY_TASK, V3_SPECS, read)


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


def render(metrics=None, efficiency=None, weights=None, root=ROOT):
    snapshot = read(root/"registry/snapshot.json", {})
    states = snapshot.get("states", {})
    staged = read(root/"registry/v3/tasks.json")
    concat_policy = read(root/"registry/concat1536/tasks.json")
    policies = staged["models"] | concat_policy["models"]
    active = {**{k: v for k,v in SPECS.items() if k not in ARCHIVED_FROM_ACTIVE}, **FORMAL_SPECS}
    metrics = metrics if metrics is not None else csv_rows(root/"results/MASTER_RESULTS.csv")
    efficiency = efficiency if efficiency is not None else csv_rows(root/"results/MASTER_EFFICIENCY.csv")
    weights = weights if weights is not None else read(root/"weights/manifest.json", [])
    references = read(root/"results/published/reference.json", [])
    score = {(r["experiment_id"], r["protocol"]): r for r in metrics
             if r["postproc"] == "plain" and r["experiment_id"] in active}
    efficiency = [r for r in efficiency if r["experiment_id"] in active
                  and str(r["canonical"]).lower() == "true"]
    pilot_source = "results/historical/v3_validation_pilots.json"
    pilot_protocols = PROTOCOLS["CARGO"]
    pilots = read(root/pilot_source)["rows"]
    pilot_rows = [(row["pilot"], row["formal_variants"], *[
        " / ".join(f"{value:.2f}" for value in row["scores"][protocol]) for protocol in pilot_protocols])
        for row in pilots]
    text = ["# ViSA 空地行人重辨識", "", "## 題目與課程目標", "",
            "以 CVPR 2026 ViSA 為基礎，檢驗逐層視角去偏、對抗式視角監督與跨域對齊。"
            "保留官方復現、控制組、消融、凍結對照、共同效能及成功／失敗檢索圖。 [論文與來源](docs/SOURCES.md)",
            "", "## 正式訓練 Checklist", "",
            "沿用既有認領與訓練進度。新版可認領條件見下節；歷史 Frozen ViSA 仍遵循[正規化 Triplet 修訂](docs/specs/FROZEN_NORMALIZED_TRIPLET.md)。"]
    text += ["", "### 正式 1536D 訓練認領", "",
             "本版採用 Global／Local post-BN 1536D 串接。開放狀態由已審核的實體 batch 證據與遠端 registry 決定。",
             "[設定、認領、前置驗收與續訓指令](docs/FINAL_1536_OPERATIONS.md)", ""]
    new_claims = []
    for key,spec in CONCAT_SPECS.items():
        policy,state = policies[key],states.get(key,{})
        open_now = (policy["can_claim"] and state.get("status","TODO")=="TODO" and not state.get("owner")
                    and state.get("phase") not in ("blocked","paused") and not state.get("handoff_to"))
        status = state.get("status") or ("AVAILABLE" if open_now else policy["status"])
        new_claims.append((spec["dataset"],key,spec["label"],state.get("owner") or "—",status,
                           f"{state.get('current_epoch') or 0}/120 · 1536D", "main / 固定 training commit",
                           f"`claim --id {key}`" if open_now else "—",
                           "已入庫" if any((key,p) in score for p in spec["protocols"]) else "—"))
    text += [table(("資料集","實驗 ID","方法","負責人","狀態","Epoch／維度","Code ref","認領入口","正式結果"),new_claims)]
    for ds in PROTOCOLS:
        rows = []
        for k, spec in active.items():
            if spec["dataset"] != ds:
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
            rows.append([f"{spec['model_id']} {spec['label']} (`{k}`)", "是" if claim else "否",
                         state.get("owner") or "—", phase, state.get("current_epoch") or 0,
                         "☑" if complete or verified else "☐", "☑" if verified else "☐"])
        text += ["", f"### {ds}", "", table(("模型／任務","是否可以認領","負責人","狀態","Epoch","完訓","驗收"), rows)]
    text += ["", "## 原始 ViSA", "",
             "VAB 產生 G 與 V，ETGM 路由 Shared／Aerial／Ground Experts，DLFM 聚合局部資訊。"
             "原生特徵串接後以 cosine 排名。CARGO 論文 A↔G 與原始程式單向 A→G 分列。 [官方版本與差異](docs/SOURCES.md)",
             "", "## 資料集與受控 Baseline", "",
             "CARGO 官方 ALL／AG／GG／AA，LAGPeR 官方 AG／GA／GAG。LAGPeR 的官方 JX8 Top-3 與團隊 Top-2 使用各自的既有 run。"
             "兩組 PersonViT 控制沿用 E240 和各資料集原生網格。",
             "", "## 正式實驗的驗證集 Pilot", "",
             "CARGO train 切出的驗證集，E20 Plain Rank-1 / mAP（%）。PV4／PV4 + GRL 使用原生讀出，其餘使用 pre-BN。"
             f"對應欄標示設計關聯。 [數據與來源]({pilot_source})",
             "", table(("Pilot", "對應正式組", *pilot_protocols), pilot_rows),
             "", "## Proposed 方法", "",
             "```mermaid", "flowchart LR", " I[影像] --> E[PersonViT 與 VAB]", ' E --> A["12 次共享 V-only AFM"]',
             ' A --> H["H：最後 AFM 後的 G′"]', " H --> M[跨域 Mapper]",
             ' M --> F["F：pre-BN 768d"]', " H --> D[Intra Loss]", " H --> R[GRL]", " A --> V[View CE]",
             " F --> C[跨域 GCPA]", " H --> L[原版 PV8 ETGM 與 DLFM]", " F --> B[Global BNNeck]",
             " L --> N[Local BNNeck]", " B --> J[1536D 串接與 L2]", " N --> J", " J --> P[Plain cosine]", "```", "",
             "CARGO 與 LAGPeR 使用同一套完整方法，各自使用本資料集的原生配置。D2 Pilot 的 pair loss 不納入正式方法。",
             "", "## 固定訓練條件", "",
             "120 epochs，SGD，cosine，warmup 2,000，seed 0，AC 與 AMP 強制開啟。CARGO B256／200 steps，LAGPeR B128／318 steps。"
             "可訓練的 PersonViT encoder 與 View Tokens 用 0.0016，AFM、GRL、Mapper 與 ReID heads 用 0.008。"
             "固定 E120 後評估完整官方測試集。正式方法的檢索輸出為 1536D post-BN concat。",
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
            elif key in FORMAL_SPECS:
                records.append((ds, key, protocol, "", "", ""))
        return [ds, f"{active[key]['model_id']} {active[key]['label']}", *[values.get(p, "—") for p in columns]]

    for ds in PROTOCOLS:
        ids = [k for k in CONCAT_SPECS if active[k]["dataset"] == ds]
        history_ids = [k for k in dict.fromkeys((*V3_BASELINES, *active))
                       if k not in CONCAT_SPECS and active[k]["dataset"] == ds
                       and any((k, p) in score for p in PROTOCOLS[ds])]
        historical_table.extend([ds, f"[{r['label']}]({r['source']})", *[r["values"].get(p, "—") for p in columns]]
                                for r in references if r["dataset"] == ds)
        historical_table.extend(scores(ds, k, historical_rows) for k in history_ids)
        new_table.extend(scores(ds, k, plain_rows) for k in ids)
        history=[k for k,s in V3_SPECS.items() if s["dataset"]==ds]
        ablation_rows.extend((ds,k,active[k]["label"],policies[k]["status"]) for k in history if not active[k]["frozen"])
        frozen_rows.extend((ds,k,active[k]["label"],policies[k]["status"]) for k in history if active[k]["frozen"])
    text += ["", "### 歷史 Plain", "", table(("資料集", "模型", *columns), historical_table),
             "", "### 新版正式 Plain", "", "固定 E120 後填入官方測試結果。— 代表尚無結果或該資料集無此協議。",
             "", table(("資料集", "模型", *columns), new_table),
             "", "## 三模組消融", "", "歷史 v3 實驗。1536D 本次只發布 Full。", "",
             table(("資料集","實驗","變體","驗收"), ablation_rows),
             "", "## Frozen 比較", "", "歷史 v3 實驗。", "", table(("資料集","實驗","變體","驗收"), frozen_rows),
             "", "## 機制診斷與成功／失敗檢索圖", "",
             "保留原生 cosine 的圖像展示。前期資料見上方來源，正式新方法圖與機制診斷待 E120。",
             "", "## 獨立 Efficiency Table", "",
             f"沿用 `{V3_EFFICIENCY_TASK}` 的既有負責人和共用硬體設定。",
             "集中測量 Params／GFLOPs／Latency，分列 trainable、inference-active、throughput 與峰值顯存。"]
    eff_rows = []
    for ds in PROTOCOLS:
        rows = []
        for k, spec in active.items():
            if spec["dataset"] != ds:
                continue
            measured = [r for r in efficiency if r["experiment_id"] == k]
            if not measured and k not in FORMAL_MAIN:
                continue
            rows.extend((ds,k,r.get("view","—"),r.get("params_total","—"),r.get("gflops","—"),
                         r.get("latency_median_ms","—")) for r in (measured or [{}]))
        text += ["", f"### {ds} 效能", "", table(("資料集","實驗","視角","Params","GFLOPs","Latency ms"), rows)]
        eff_rows.extend(rows)
    text += ["", "## 可重現性與限制", "",
             "單一 seed。基準組與新方法可能有 readout 與來源差異。新版一般組啟動時仍會檢查資料、初始化權重與 CUDA。",
             "[1536D 定案](docs/specs/ViSA_Final_1536D_GitHub_Release_Codex.md) · "
             "[環境](ENVIRONMENT.md) · [操作入口](docs/FINAL_1536_OPERATIONS.md) · [歷史 v3 報告](report/FINAL_V3.md)",
             "", "### 權重", ""]
    from urllib.parse import quote
    text += [table(("實驗","E120"), [[r["experiment_id"], f'[固定版本](https://huggingface.co/{r["repo_id"]}/resolve/'
                      f'{r["revision"]}/{quote(r["path"], safe="/")})'] for r in weights if r["experiment_id"] in active])]
    text += ["", "### 可直接複製的 Prompt", "", "```text",
             "閱讀 README、正式報告與來源紀錄。依資料集整理原版 ViSA、Proposed、消融和 Frozen 的 Plain 結果，保留原始協議並標註缺項。",
             "```", ""]
    output = "\n".join(text)
    validate_public(output)
    (root/"README.md").write_text(output, encoding="utf-8", newline="\n")
    for name, header, rows in (
        ("FINAL_PLAIN_RESULTS", ("dataset", "experiment_id", "protocol", "rank1_pct", "map_pct", "run_id"), plain_rows),
        ("FINAL_HISTORICAL_PLAIN_RESULTS", ("dataset", "experiment_id", "protocol", "rank1_pct", "map_pct", "run_id"), historical_rows),
        ("FINAL_ABLATIONS", ("dataset","experiment_id","variant","status"), ablation_rows),
        ("FINAL_FROZEN", ("dataset","experiment_id","variant","status"), frozen_rows),
        ("FINAL_EFFICIENCY", ("dataset","experiment_id","view","params","gflops","latency_ms"), eff_rows)):
        with (root/"report/tables"/f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
    from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
    from ..spec import put, sha

    sources = ["README.md", pilot_source, "report/FINAL_V3.md", "docs/FINAL_V3_SOURCE_AUDIT.md",
               "docs/FINAL_V3_ACCEPTANCE.md", "docs/FINAL_V3_B2_ACCEPTANCE.md", "docs/FROZEN_PV8_ANOMALY_AUDIT.md",
               "docs/FINAL_V3_MIGRATION.md", "docs/specs/FROZEN_NORMALIZED_TRIPLET.md", "registry/v3/resolved_method.json",
               "registry/v3/tasks.json", "docs/specs/ViSA_Final_Locked_Implementation_Spec_v3.md"]
    sources += [p.relative_to(root).as_posix() for p in sorted((root/"report/tables").glob("FINAL_*.csv"))]
    sources += ["docs/FINAL_1536_OPERATIONS.md", "docs/FINAL_1536_ACCEPTANCE.md",
                "docs/specs/ViSA_Final_1536D_GitHub_Release_Codex.md", "registry/concat1536/tasks.json",
                "registry/concat1536/resolved_method.json", "registry/concat1536/release_evidence.json"]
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
