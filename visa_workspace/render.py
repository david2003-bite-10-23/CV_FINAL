"""Generate human Dashboard and the standalone GPT fact pack from canonical data."""
import csv
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from .spec import EFFICIENCY_MODELS, UNCLAIMABLE, METHODS, OFFICIAL, OFFICIAL_TOP3, PEER, PROTOCOLS, ROOT, SPEC_SHA, SPECS, put, read, sha

def make(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.rstrip()+"\n", encoding="utf-8", newline="\n")

def expert_setting(spec, key):
    """The parts branch builds the Expert banks but never routes to them."""
    return "—" if spec.get("local_branch") == "parts" else spec[key]

def section(title, content):
    return f"## {title}\n\n{content}\n"

def training_checklist(states):
    from .results import markdown_table as table
    from .workspace import claimable

    output = ["表格顯示最近一次同步的進度。☑ 完訓表示已回報 E120，正式驗收另列。更新中的任務可查 [即時認領與進度](https://github.com/david2003-bite-10-23/CV_FINAL/tree/registry-state/states)。"]
    for dataset in PROTOCOLS:
        rows = []
        for spec in SPECS.values():
            if spec["dataset"] != dataset:
                continue
            state = states.get(spec["id"], {})
            epoch, total = state.get("current_epoch"), spec["epochs"]
            status, phase = state.get("status", "TODO"), state.get("phase")
            owner = state.get("owner") if status == "RUNNING" else None
            verified = status == "COMPLETED"
            finished = verified or epoch == total
            if verified:
                label = "已驗收"
            elif finished:
                label = "已完訓・待驗收"
            elif phase in ("paused", "blocked"):
                label = "已暫停" if phase == "paused" else "受阻"
            elif status == "RUNNING" and state.get("stale"):
                label = "心跳逾時"
            elif status == "RUNNING" and phase == "training":
                label = "訓練中"
            elif status == "RUNNING":
                label = "已認領・訓練前檢查" if phase == "preflight" else "已認領"
            elif state.get("training_started") or epoch:
                label = "未認領・待續訓"
            else:
                label = "未認領・未開始"
            available = claimable(dict(state, id=spec["id"]), state.get("last_owner")) if state else False
            claim_status = "否・停用" if spec["id"] in UNCLAIMABLE else ("是" if available else "否")
            rows.append([f"{spec['model_id']} {spec['label']}（`{spec['id']}`）", expert_setting(spec, "expert_top_k"), claim_status,
                         owner or (state.get("owner") if verified else None) or "—", label,
                         f"{total if finished else epoch or 0}/{total}",
                         "☑" if finished else "☐", "☑" if verified else "☐"])
        output.append(f"### {dataset}\n\n" + table(
            ["模型／任務", "Expert Top-K", "是否可以認領", "負責人", "訓練狀態", "已回報 Epoch", "完訓", "驗收"], rows))
    return section("正式訓練 Checklist", "\n\n".join(output))

def pilot_summary(history):
    from .results import markdown_table as table

    comparisons = (
        ("JX8（seed 0）", "C-P-JX8", "run_id", "baseline", "plain"),
        ("PV8", "C-P-PV8", "run_id", "personvit_baseline", "plain"),
        ("PV4", "C-P-PV4", "evidence", "results/val/posthoc_variants_personvit_experts4.json", "base"),
        ("PV4 + E6", "C-P-E6", "source", "local", "plain"),
        ("PV4 + E7", "C-P-E7", "source", "local", "plain"),
    )
    protocols = ("ALL", "AG", "AA", "GG")
    peer_protocols = {"CARGO_VAL": "ALL", **{f"CARGO_VAL_{key}": key for key in protocols[1:]}}
    output = []
    for label, key, field, match, method in comparisons:
        rows = {
            peer_protocols.get(row["protocol"], row["protocol"]): row
            for row in history
            if row["experiment_id"] == key and row.get(field) == match and row.get("postproc") == method
        }
        reference = rows.get("ALL")
        if not reference:
            continue
        prefix = f"history/local/{key}" if reference["source"] == "local" else "history/peer"
        evidence = "上游摘要" if reference["verification_level"] == "REPORTED_ONLY" else "結果檔"
        scores = []
        for protocol in protocols:
            row = rows.get(protocol, {})
            r1, ap = row.get("rank1_pct"), row.get("map_pct")
            scores.append(f"{r1:.2f} / {ap:.2f}" if r1 is not None and ap is not None else "—")
        output.append([label, *scores, f"[{evidence}]({prefix}/{reference['evidence']})"])
    return table(["模型", *protocols, "來源"], output or [["—"] * 6])

def lagper_retrieval_appendix():
    from .lagper_retrieval_results import appendix
    from .results import csv_file, markdown_table as table

    rows = appendix(ROOT)
    if not rows:
        return ""
    fields = ["experiment_id", "run_id", "protocol", "method", "rank1_pct", "map_pct"]
    csv_file(ROOT/"results/MASTER_LAGPER_RETRIEVAL.csv", rows, fields)
    summary = [[r["experiment_id"], r["expert_top_k"], r["protocol"],
                "αQE" if r["method"] == "alpha_qe" else "Re-ranking",
                f"{r['rank1_pct']:.2f} / {r['map_pct']:.2f}",
                f"{r['delta_pp']['rank1_pct']:+.2f} / {r['delta_pp']['map_pct']:+.2f}",
                f"[JSON]({r['evidence']})"] for r in rows]
    intro = ("固定 E20 驗證集選參版。αQE 使用 k=3、α=3，Re-ranking 使用 "
             "k1=20、k2=6、λ=0.15。下表使用 LAGPeR 官方測試集。"
             "差值以同一 E120 權重的原版後處理為基準。"
             "[共用設定與重現指令](docs/LAGPER_RETRIEVAL_E20.md) · "
             "[完整 CSV](results/MASTER_LAGPER_RETRIEVAL.csv)")
    return section("LAGPeR E20 選參版後處理", intro + "\n\n" + table(
        ["模型", "Expert Top-K", "協議", "方法", "Rank-1 / mAP", "相對原版差值（pp）", "證據"], summary))


def render(metrics, efficiency, training, weights, history):
    from .final_v3.dashboard import render as render_final
    return render_final(metrics, efficiency, weights, history)


def render_legacy(metrics, efficiency, training, weights, history):
    from .results import markdown_table as table
    snapshot = read(ROOT/"registry/snapshot.json", {})
    states = snapshot.get("states", {})
    candidates = read(ROOT/"registry/inventory.json", {})
    refs = read(ROOT/"results/published/reference.json", [])
    index = {(r["experiment_id"], r["protocol"], r["postproc"]): r for r in metrics}
    costmap = {}
    for manifest in sorted((ROOT/"results/runs").glob("*/*/postproc_cost.json")):
        for name, value in read(manifest, {}).items():
            costmap[(manifest.parent.parent.name, manifest.parent.name, name)] = value
    count = [sum(states.get(k,{}).get("status","TODO") == stage for k in SPECS)
             for stage in ("TODO","RUNNING","COMPLETED")]
    total = len(SPECS)
    progress = f"完成 **{count[2]}/{total}（{100*count[2]/total:.0f}%）**。TODO {count[0]} · RUNNING {count[1]} · COMPLETED {count[2]}。"
    progress += f"\n\n狀態來源 {snapshot.get('commit', '本機初始化盤點')}，同步時間 {snapshot.get('captured_at', '待首次遠端同步')}。"
    def value(key, protocol, method="plain"):
        row = index.get((key,protocol,method))
        return "—" if not row else f"{row['rank1_pct']:.2f} / {row['map_pct']:.2f}"
    def delta(metric, protocol, terms):
        values = [(index.get((key,protocol,"plain")), sign) for key, sign in terms]
        if not all(row for row,_ in values):
            return "—"
        return f"{sum(row[metric]*sign for row,sign in values):+.2f}"
    result, status, comparisons = [], [], []
    post_scores = {"alpha_qe": [], "reranking": []}
    for dataset, protocols in PROTOCOLS.items():
        models = [r for r in SPECS.values() if r["dataset"] == dataset]
        rows = []
        for spec in models:
            key = spec["id"]
            stage = states.get(key,{})
            checks = stage.get("completion_checks",{})
            rows.append([spec["model_id"],spec["label"],stage.get("owner") or "—",
                         stage.get("current_epoch") or "—",
                         *["✓" if checks.get(m) else "—" for m in (*METHODS,"efficiency_canonical","hf_weights")],
                         stage.get("status","TODO"),
                         "stale · "+ (stage.get("blocked_reason") or "等待原持有人確認") if stage.get("stale")
                         else stage.get("blocked_reason") or candidates.get(key,{}).get("blocker") or "—"])
        status.append(section(dataset+" 進度", table(
            ["模型","方法","負責人","Epoch /120","Plain","QE","RR","效率","HF","狀態","缺口"],rows)))
        ref_rows = [r for r in refs if r["dataset"] == dataset]
        external = [m for m in models if candidates.get(m["id"],{}).get("disposition") == "verified_external"]
        note = "" if not external else "\n\n† 外部訓練：" + "；".join(
            f"{m['model_id']} 來自 `{candidates[m['id']]['external']['repository']}@"
            f"{candidates[m['id']]['external']['commit'][:7]}`，與鎖定規格的差異見該 run 的 provenance.json"
            for m in external) + "。"
        model_labels = [m["model_id"]+" "+m["label"]+(" †" if m in external else "") for m in models]
        result.append(section(dataset+" 正式 Plain 主表",table(
            ["模型",*protocols],[
            *[[r["label"],*[r["values"].get(p,"—") for p in protocols]] for r in ref_rows],
            *[[label, *[value(m["id"],p) for p in protocols]]
              for m, label in zip(models, model_labels)]]) + note))
        for method, tables in post_scores.items():
            scores = [[label, *[value(m["id"], p, method) for p in protocols]]
                      for m, label in zip(models, model_labels)]
            tables.append(f"### {dataset}\n\n" + table(["模型", *protocols], scores))
        ids = {r["model_id"]:r["id"] for r in models}
        contrasts = (("預訓練組合與 LR",(("M02",1),("M01",-1))),("4 vs 8 Experts",(("M03",1),("M02",-1))),
                     ("E6−PV4",(("M04",1),("M03",-1))),("E7−PV4",(("M05",1),("M03",-1))),
                     ("Full−E7",(("M06",1),("M05",-1))),("Full−E6",(("M06",1),("M04",-1))),
                     ("交互作用",(("M06",1),("M04",-1),("M05",-1),("M03",1))),
                     ("Frozen Full−Frozen PV8",(("M09",1),("M07",-1))),
                     ("Frozen PV8−PV8",(("M07",1),("M02",-1))),
                     ("Frozen Full−Full",(("M09",1),("M06",-1))))
        if OFFICIAL_TOP3 in {model["id"] for model in models}:
            contrasts = (("Top-2 − Top-3（L-R0 − L-R0-OFFICIAL）", (("M01",1),("M00",-1))), *contrasts)
        comparisons.append(section(dataset+" 消融差值（R1 / mAP 百分點）",table(["比較",*protocols],
            [[label,*[" / ".join(delta(m,p,[(ids[k],s) for k,s in terms])
                                 for m in ("rank1_pct","map_pct")) for p in protocols]] for label,terms in contrasts])))
    experiment = table(["資料集","ID","模型","E6","E7","Frozen","預訓練","Experts／組","Expert Top-K","LR 倍率"],
                       [[r["dataset"],r["id"],r["model_id"]+" "+r["label"],r["e6"],r["e7"],r["frozen"],
                         r["initialization"],"/".join(map(str,r["experts_per_group"])) if "experts_per_group" in r else expert_setting(r,"experts"),expert_setting(r,"expert_top_k"),r["pretrained_lr_factor"]] for r in SPECS.values()])
    def methods_cost(spec, method):
        vals = []
        for protocol in spec["protocols"]:
            row = index.get((spec["id"],protocol,method))
            text = value(spec["id"],protocol,method)
            if row:
                key = spec["id"],row["run_id"]
                entry = costmap.get((*key,f"{method}/{protocol}"),{})
                baseline = costmap.get((*key,f"plain/{protocol}"),{})
                base_row = index.get((spec["id"],protocol,"plain"))
                if entry and baseline and base_row:
                    text += (f" (Δ {row['rank1_pct']-base_row['rank1_pct']:+.2f}/{row['map_pct']-base_row['map_pct']:+.2f} pp, "
                             f"{entry['median_seconds']:.3f}s, Δ {entry['median_seconds']-baseline['median_seconds']:+.3f}s)")
            vals.append(f"{protocol} {text}")
        return " · ".join(vals)
    post = table(["模型","方法","每協議 Rank-1 / mAP 與檢索時間"],
                 [[r["id"],m,methods_cost(r,m)] for r in SPECS.values() for m in METHODS])
    hardware = table(["模型","共同硬體","視角","Total","Trainable","GFLOPs","Latency (ms)","GPU"],
                     [[r["experiment_id"],r["canonical"],r["view"],r["params_total"],r["params_trainable"],
                       f"{r['gflops']:.3f}",f"{r['latency_median_ms']:.3f}",r["hardware"]["gpu"]] for r in efficiency]
                     or [["—"]*8])
    measured = {(r["experiment_id"],r["view"]):r for r in efficiency if r["canonical"]}
    differences = []
    for view in ("Aerial", "Ground"):
        two, three = measured.get(("L-R0",view)), measured.get((OFFICIAL_TOP3,view))
        comparable = two and three and two["hardware"] == three["hardware"]
        differences.append([view, *[f"{two[key]-three[key]:+.3f}" if comparable else "—"
                                     for key in ("params_total", "gflops", "latency_median_ms")]])
    hardware += "\n\nLAGPeR 共用硬體效率差值（Top-2 − Top-3）\n\n" + table(
        ["視角","參數量差","GFLOPs 差","Latency 差 (ms)"], differences)
    historical = table(["模型","來源","協議","方法","R1","mAP","證據"],
        [[r["experiment_id"],r["source"],r.get("protocol","—"),r.get("postproc","—"),
          "—" if r.get("rank1_pct") is None else f"{r['rank1_pct']:.2f}",
          "—" if r.get("map_pct") is None else f"{r['map_pct']:.2f}",r["verification_level"]] for r in history]
        or [["—"]*7])
    def download(spec):
        row = next((r for r in weights if r["experiment_id"]==spec["id"]),None)
        if not row:
            return ["Pending","—","—"]
        url = f"https://huggingface.co/{quote(row['repo_id'],safe='/')}/resolve/{row['revision']}/{quote(row['path'],safe='/')}"
        return [f"[E120]({url})", f"{row['bytes']/2**20:.1f} MiB", f"`{row['sha256'][:12]}`"]
    zoo = table(["模型","權重","大小","SHA256"],[[r["id"],*download(r)] for r in SPECS.values()])
    projects = read(ROOT/"registry/project_checks/checklist.json", {})
    completed = table(["項目","狀態"],projects.items())
    overview = (ROOT/"docs/DASHBOARD_INTRO.md").read_text(encoding="utf-8")
    overview = overview.replace("<!-- progress -->", progress)
    overview = overview.replace("<!-- training-checklist -->", training_checklist(states))
    from .registry import EFFICIENCY_TASK, efficiency_inputs
    task = snapshot.get("project_tasks", {}).get(EFFICIENCY_TASK, {})
    ready = task.get("e120_ready", len(efficiency_inputs(states)))
    scope_total = len(EFFICIENCY_MODELS)
    phase = {"RUNNING": "已認領・集中測量", "COMPLETED": "已完成"}.get(task.get("status"),
            "等待 E120" if ready < scope_total else "未認領・待核對全部權重與共同硬體")
    shared = section("共同效能 Checklist", table(
        ["任務", "負責人", "狀態", "可用 E120 鎖", "驗證量測"],
        [[EFFICIENCY_TASK, task.get("owner") or "—", phase, f"{ready}/{scope_total}",
          f"{len(task.get('measured', []))}/{scope_total}"]]))
    overview = overview.replace("<!-- shared-efficiency -->", shared)
    overview = overview.replace("<!-- pilot -->", pilot_summary(history))
    details = "\n".join([*status, section("實驗矩陣",experiment), *comparisons,
                         section("檢索時間與相對 Plain 差值",post), section("效率",hardware),
                         section("Model Zoo",zoo), section("專案完整性",completed)])
    overview = overview.replace("<!-- dashboard -->", "\n".join([
        *result,
        section("αQE 結果", "\n\n".join(post_scores["alpha_qe"])),
        section("Re-ranking 結果", "\n\n".join(post_scores["reranking"])),
        *filter(None, [lagper_retrieval_appendix()]),
        "<details>\n<summary>展開進度、完整矩陣、消融、效率與下載</summary>\n\n" + details + "\n</details>\n",
    ]))
    make(ROOT/"README.md",overview)
    report = ROOT/"report"
    notes = read(ROOT/"docs/report_sections.json", {})
    sections = {
        "MAIN_RESULTS": "\n".join(result),
        "ABLATION_ANALYSIS": "\n".join(comparisons),
        "EFFICIENCY_ANALYSIS": hardware,
        "POSTPROCESSING": post,
        "HISTORICAL_RESEARCH": historical,
    }
    for name, static in notes.items():
        make(report/f"{name}.md", static+"\n\n"+sections.get(name,""))
    head = "# ViSA 期末研究資料包\n\n" + (
           f"v1.5 SHA256 `{SPEC_SHA}`\n\n官方來源 `{OFFICIAL}`。團隊來源 `{PEER}`。"
           f"狀態快照 `{snapshot.get('commit','Pending')}`。\n\n")
    head += progress + "\n\n" + shared + "\n\n" + "\n\n".join(notes[name]+"\n\n"+sections.get(name,"") for name in notes)
    head += "\n\n## 待補項目\n\n" + completed
    make(report/"REPORT_DATA.md",head)
    figures = report/"figures"
    captions = {
        "model_flow.svg": "M06 Full 方法資料流",
        "personvit-flow.svg": "PersonViT 初始化與 VAB 特徵輸出",
        "four-experts-flow.svg": "4 Experts 與 E7 視角路由",
        "retrieval-flow.svg": "Query、Gallery 與 Plain 檢索排名",
    }
    manifest = [dict(path=f"figures/{f.name}",sha256=sha(f),caption=captions.get(f.name, f.stem),
                     rights="Team-authored schematic",source_runs=[]) for f in sorted(figures.glob("*.svg"))]
    put(report/"figure_manifest.json",manifest)
    tables = sorted((ROOT/"results").glob("*MASTER*.csv"), key=lambda path: path.name)
    put(report/"provenance_index.json", dict(spec_sha=SPEC_SHA,official=OFFICIAL,peer=PEER,
                                           registry=snapshot.get("commit"), generated_at=snapshot.get("captured_at"),
                                           sources=[dict(file=f.relative_to(ROOT).as_posix(),sha256=sha(f))
                                                    for f in tables]))
    for source in tables:
        make(report/"tables"/source.name,source.read_text(encoding="utf-8"))
    put(report/"tables"/"config_summary.json",SPECS)
    make(report/"tables"/"README.md","CSV 欄位與中央結果一致，空值顯示 Pending。正式 LaTeX 數值由完整原始資料生成。")
    tex_rows = ["\\begin{tabular}{lllrr}", "Dataset & Model & Protocol & R1 & mAP \\\\"]
    tex_rows.extend(f"{r['dataset']} & {r['model_id']} & {r['protocol']} & {r['rank1_pct']:.2f} & {r['map_pct']:.2f} " + chr(92)*2
                    for r in metrics if r["postproc"]=="plain")
    tex_rows.append("\\end{tabular}")
    make(report/"tables"/"plain.tex","\n".join(tex_rows))
    out = ROOT/".local"/"REPORT_PACKAGE.zip"
    out.parent.mkdir(exist_ok=True)
    with ZipFile(out,"w",compression=ZIP_DEFLATED) as archive:
        for file in sorted(report.rglob("*"), key=lambda path: path.as_posix()):
            if file.is_file() and "private" not in file.relative_to(report).parts:
                zi = ZipInfo(file.relative_to(report).as_posix())
                zi.create_system = 3
                zi.external_attr = 0o100644 << 16
                archive.writestr(zi,file.read_bytes(),compress_type=ZIP_DEFLATED)
    make(out.with_suffix(".sha256"),sha(out)+"  REPORT_PACKAGE.zip")
