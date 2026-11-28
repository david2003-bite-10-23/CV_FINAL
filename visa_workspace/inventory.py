"""Read-only source inventory with private raw evidence and redacted Git copies."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from .spec import PEER, ROOT, SPECS, put, read, sha

LOCAL = {"E3_depth_b3":"C-P-E3","E4_token_mask":"C-P-E4","E5_lightweight_expert":"C-P-E5",
         "E6_srcps":"C-P-E6","E7_mlp_switch_router":"C-P-E7",
         "E6_human_part_guided_patch":"legacy-E6-parser","E6_balanced_patch":"legacy-E6-regions",
         "E7_actual_load_balance":"legacy-E7-balance"}
EVIDENCE = {".md",".json",".jsonl",".csv",".yaml",".yml",".log",".txt",".py"}
EXCLUDED = {"center_bias_audit","m2fp","overlays","sdk","sheets","__pycache__","features"}
MAX = 8*1024*1024

def sanitize(blob):
    text = blob.decode("utf-8-sig", errors="replace")
    text = re.sub(r"(?i)(?<![\w])[A-Z]:[\\/]+[^\r\n'\">]+", "<private-path>", text)
    text = re.sub(r"(?i)/(?:home|Users)/[^\s'\";]+", "<private-path>", text)
    if re.search(r"gh[pousr]_[A-Za-z0-9]{24,}|github_pat_[A-Za-z0-9_]{24,}|hf_[A-Za-z0-9]{25,}",text):
        return None
    if blob.startswith((b"\xff\xfe",b"\xfe\xff")):
        return None
    return text

def local_inventory(root, hash_weights):
    home = root/"experiments/visa_personvit4_pilot"
    artifacts, metrics = [], []
    source_roots = {"C-P-E3": "upstream", "C-P-E4": "upstream", "C-P-E5": "shared_e5_e6_e7/source",
                    "C-P-E6": "shared_e6_srcps/source", "C-P-E7": "shared_e6_e7_revised/source"}
    for folder, key in LOCAL.items():
        origin = home/folder
        if not origin.is_dir():
            artifacts.append(dict(experiment_id=key, source=folder, status="MISSING"))
            continue
        records = []
        paths = [(file,file.relative_to(origin)) for file in origin.rglob("*") if file.is_file()]
        if key in source_roots:
            source = home/source_roots[key]
            tracked = subprocess.run(["git","diff","--name-only","HEAD"],cwd=source,
                                     capture_output=True,text=True,encoding="utf-8",check=True).stdout.splitlines()
            source_files = {file for file in source.glob("pilot_*.py")} | {source/"run_pilot.py"}
            source_files.update(source/name for name in tracked)
            paths.extend((file,Path("source")/file.relative_to(source)) for file in sorted(source_files) if file.is_file())
            for name in ("split_manifest.json","shared_resolved.yaml","source_audit.md"):
                if (home/name).is_file():
                    paths.append((home/name, Path("shared")/name))
        for file, relative in paths:
            if EXCLUDED.intersection(relative.parts):
                continue
            if file.suffix.lower() in (".pth",".safetensors"):
                records.append(dict(path=relative.as_posix(), kind="local_weight", bytes=file.stat().st_size,
                                    sha256=sha(file) if hash_weights else None))
                continue
            if file.suffix.lower() not in EVIDENCE or file.stat().st_size > MAX:
                continue
            raw = file.read_bytes()
            tracked = ROOT/"history/local"/key/relative
            private = ROOT/".local/evidence/local"/key/relative
            private.parent.mkdir(parents=True,exist_ok=True)
            private.write_bytes(raw)
            filtered = sanitize(raw)
            if filtered is not None and (relative.suffix != ".json" or valid_json(filtered)):
                tracked.parent.mkdir(parents=True,exist_ok=True)
                tracked.write_text(filtered,encoding="utf-8")
            records.append(dict(path=relative.as_posix(), kind="raw_evidence", sha256=sha(file),
                                indexed_copy=tracked.relative_to(ROOT).as_posix() if tracked.exists() else None))
        for file in sorted((origin/"val").glob("E020_*.json")):
            row = read(file,{})
            if row.get("status") != "ok":
                continue
            metrics.append(dict(source="local", experiment_id=key, evidence=file.relative_to(origin).as_posix(),
                                source_sha=sha(file), verification_level="IMPORTED",
                                steps_per_epoch=181, **{k:row.get(k) for k in
                                ("epoch","protocol","postproc","rank1_pct","map_pct","split_hash","checkpoint_hash")}))
        artifacts.append(dict(experiment_id=key, source=folder, status="IMPORTED" if records else "MISSING",
                              evidence=records))
    return artifacts, metrics

def valid_json(text):
    try:
        json.loads(text)
        return True
    except ValueError:
        return False

def peer_inventory():
    peer = ROOT/".local/sources/peer"
    git = lambda *args: subprocess.run(["git",*args],cwd=peer,capture_output=True,check=True).stdout
    files = git("ls-tree","-r","--name-only",PEER).decode().splitlines()
    records = []
    for name in files:
        rel = Path(name)
        # All refs remain in the read-only clone. Index binary/restricted files
        # without copying them into the future public working tree.
        if rel.suffix.lower() not in EVIDENCE or rel.parts[0] in ("fastreid",".idea"):
            records.append(dict(path=name, kind="source_reference"))
            continue
        raw = git("show",f"{PEER}:{name}")
        filtered = sanitize(raw) if len(raw) <= MAX else None
        output = ROOT/"history/peer"/rel
        # Per-query data can contain identifying file names and is kept private.
        if "per_query" not in name and filtered is not None and (rel.suffix != ".json" or valid_json(filtered)):
            output.parent.mkdir(parents=True,exist_ok=True)
            output.write_text(filtered,encoding="utf-8")
        records.append(dict(path=name, kind="raw_evidence", git_commit=PEER,
                            indexed_copy=output.relative_to(ROOT).as_posix() if output.exists() else None))
    import hashlib
    for record in records:
        if record["kind"] == "raw_evidence":
            record["sha256"] = hashlib.sha256(git("show",f"{PEER}:{record['path']}")).hexdigest()
    metrics = []
    for peerfile, label, split in (
            ("results/val/posthoc_variants_personvit_experts4.json","C-P-PV4","train_validation"),
            ("results/val/posthoc_rerank_personvit_experts4.json","C-P-PV4","train_validation")):
        path = ROOT/"history/peer"/peerfile
        if not path.exists():
            continue
        for protocol, methods in read(path,{}).items():
            if not isinstance(methods,dict):
                continue
            for method, values in methods.items():
                if isinstance(values,dict) and isinstance(values.get("R1"),(int,float)) and isinstance(values.get("mAP"),(int,float)):
                    metrics.append(dict(source="peer", experiment_id=label, split=split, protocol=protocol,
                                        postproc=method, rank1_pct=values["R1"], map_pct=values["mAP"],
                                        verification_level="IMPORTED", source_sha=sha(path), evidence=peerfile))
    summary = "results/val/pilot_ep20_summary.md"
    paper = ROOT/"history/peer"/summary
    run_ids = {"baseline":"C-P-JX8","baseline_seed1":"C-P-JX8","jx_lr02":"C-P-JX8-LR02",
               "personvit_baseline":"C-P-PV8","personvit_experts4":"C-P-PV4"}
    seen_runs = set()
    if paper.is_file():
        for line in paper.read_text(encoding="utf-8").splitlines():
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if len(cells)!=6 or not cells[1].startswith("`"):
                continue
            run = cells[1].strip("`")
            if run in seen_runs or (run=="personvit_experts4" and any(row.get("postproc")=="base" for row in metrics)):
                continue
            scores = [re.fullmatch(r"(\d+(?:\.\d+)?)\s*\((\d+(?:\.\d+)?)\)",cell) for cell in cells[2:]]
            if not all(scores):
                continue
            seen_runs.add(run)
            for protocol,match in zip(("ALL","AG","AA","GG"),scores,strict=True):
                metrics.append(dict(source="peer",experiment_id=run_ids.get(run,run),run_id=run,
                    split="train_validation",protocol=protocol,postproc="plain",epoch=20,
                    map_pct=float(match[1]),rank1_pct=float(match[2]),verification_level="REPORTED_ONLY",
                    source_sha=sha(paper),evidence=summary))
    return records, metrics

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("--hash-weights", action="store_true")
    cli = parser.parse_args()
    artifacts, metrics = local_inventory(cli.legacy.resolve(), cli.hash_weights)
    peer, other = peer_inventory()
    put(ROOT/"history/local/index.json",artifacts)
    put(ROOT/"history/peer/index.json",dict(commit=PEER,files=peer))
    put(ROOT/"results/historical/index.json",metrics+other)
    path = ROOT/"registry/inventory.json"
    old = read(path,{})
    candidates = {"C-R0":("baseline_120ep","evaluation_results.json"),
                  "C-F-PV4":("final_personvit_experts4_120ep","metrics.json")}
    for key,spec in SPECS.items():
        if key in old:
            continue
        row = dict(experiment_id=key, disposition="archive_pending", owner=None,
                   evidence={name:None for name in ("code","config","train","E120","plain","alpha_qe","reranking",
                                                  "efficiency","diagnostics","hf","repro")},
                   blocker="Verify both owners' inventory before starting a duplicate training run")
        if key in candidates:
            run, data = candidates[key]
            root = f"history/peer/results/runs/{run}"
            row["evidence"].update(config=f"{root}/config.yaml", raw=f"{root}/{data}")
            row["blocker"] = "Peer E120 checkpoint and last training hook need verification"
        elif spec["dataset"] == "LAGPeR":
            row["blocker"] = "Local dataset and approved effective baseline evidence are absent"
        old[key] = row
    put(path,old)
    print(f"Indexed {len(artifacts)} local runs, {len(peer)} peer paths and {len(metrics+other)} historical metric rows")

if __name__ == "__main__":
    main()
