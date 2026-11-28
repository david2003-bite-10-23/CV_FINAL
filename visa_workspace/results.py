"""Evidence validation, synchronization, and deterministic research exports."""
import csv
import json
import math
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from .registry import process
from .settings import Blocked
from .spec import CHECKS, METHODS, ROOT, SPECS, digest, put, read, sha

RESULTS = ROOT/"results"
FILES = ("resolved.yaml", "provenance.json", "commands.md", "train.jsonl", "train.log", "plain.json", "alpha_qe.json",
         "reranking.json", "efficiency.json", "efficiency_canonical.json", "postproc_cost.json", "hf.json",
         "verification.json", "evaluation_identity.json", "reproducibility.json", "diagnostics.json")

def destination(spec, lock):
    return RESULTS/"runs"/spec["id"]/lock["run_id"]

def metrics_valid(rows, spec, lock, method):
    if not isinstance(rows,list) or len(rows) != len(spec["protocols"]):
        return False
    return set(spec["protocols"]) == {r.get("protocol") for r in rows} and all(
        r.get("epoch") == 120 and r.get("global_step") == lock["step"]
        and r.get("experiment_id") == spec["id"] and r.get("run_id") == lock["run_id"]
        and r.get("dataset") == spec["dataset"] and r.get("split") == "official_test"
        and r.get("postproc") == method and r.get("evaluator_sha") == lock["evaluator_sha"]
        and r.get("resolved_config_sha") == lock["identity"]["resolved_config_sha"]
        and r.get("checkpoint_sha") == lock["weight_sha"]
        and isinstance(r.get("split_sha"),str) and len(r["split_sha"]) == 64
        and 0 < r.get("n_valid_query", 0) <= r.get("n_query", 0) and r.get("n_gallery", 0) > 0
        and all(isinstance(r.get(k), (int,float)) and math.isfinite(r[k]) and 0 <= r[k] <= 100
                for k in ("rank1_pct", "map_pct")) for r in rows)

def artifact_paths(spec, lock):
    dest = destination(spec, lock)
    return [dest/name for name in FILES if (dest/name).is_file()]

def verified_remote(spec, lock):
    manifest_path = destination(spec, lock)/"artifact_manifest.json"
    path = manifest_path.relative_to(ROOT).as_posix()
    fetch = process(ROOT, "fetch", "-q", "origin", "main", check=False)
    if fetch.returncode:
        return False
    present = process(ROOT, "show", f"FETCH_HEAD:{path}", check=False)
    if present.returncode:
        return False
    document = json.loads(present.stdout)
    expected = read(manifest_path, {})
    return document == expected and document.get("lock") == lock and all(
        p.name in document["sha256"] and sha(p) == document["sha256"][p.name] for p in artifact_paths(spec, lock))

def validate_run(spec, folder, lock, train, public=False):
    evaluation = read(folder/"evaluation_identity.json", {})
    cost = read(folder/"postproc_cost.json", {})
    methods = {}
    for method in METHODS:
        rows = read(folder/f"{method}.json", [])
        methods[method] = metrics_valid(rows, spec, lock, method) and all(
            row["split_sha"] == evaluation.get("test_manifest_sha") and
            cost.get(f"{method}/{row['protocol']}", {}).get("checkpoint_sha") == lock["weight_sha"] and
            len(cost[f"{method}/{row['protocol']}"]["samples_seconds"]) >= 3 for row in rows)
    efficiency = read(folder/"efficiency.json", {})
    canonical = read(folder/"efficiency_canonical.json", {})
    hf = read(folder/"hf.json", {})
    if public and not hf:
        from .artifacts import WEIGHTS
        hf = next((r for r in read(WEIGHTS, []) if r.get("lock") == lock),{})
    hf_ok = (hf.get("lock") == lock and all(
        hf.get(key) is True for key in ("anonymous_download_verified","strict_load_verified","forward_equivalence_verified")))
    if hf_ok:
        from .artifacts import download
        download(hf)
    repro = read(folder/"reproducibility.json", {})
    diag = read(folder/"diagnostics.json", {})
    checks = dict(code_config=lock["identity"]["spec_sha"] == digest(spec),
                  training=lock["step"] == 120*train["steps_per_epoch"], **methods,
                  efficiency_local=efficiency.get("weights_sha") == lock["weight_sha"] and
                  set(efficiency.get("view", {})) == {"Aerial", "Ground"},
                  efficiency_canonical=canonical.get("weights_sha") == lock["weight_sha"] and
                  canonical.get("canonical") is True and canonical.get("reversed_order") is True,
                  diagnostics_applicable=(not (spec["e6"] or spec["e7"])) or
                  (diag.get("checkpoint_sha") == lock["weight_sha"] and diag.get("status") == "verified"),
                  hf_weights=hf_ok, reproducibility=repro.get("checkpoint_sha") == lock["weight_sha"]
                  and repro.get("anonymous_download_verified") is True and repro.get("strict_load_verified") is True)
    checks["synced"] = verified_remote(spec, lock)
    checks["verified"] = all(checks.values())
    return checks

def sync_run(session):
    from .inventory import sanitize
    from .workspace import official_weight
    spec, folder = session.spec, session.directory
    if not session.local.get("publication_approved"):
        raise Blocked("Public source and artifact redistribution has not been approved")
    _, lock, _, _ = official_weight(session)
    session.confirm()
    dest = destination(spec, lock)
    dest.mkdir(parents=True, exist_ok=True)
    existing = read(dest/"artifact_manifest.json", {})
    if existing and existing.get("lock") != lock:
        raise Blocked("Central artifact directory has a different lock")
    for name in FILES:
        old, new = folder/name, dest/name
        if not old.is_file():
            continue
        data = old.read_bytes()
        if name == "train.log":
            redacted = sanitize(data)
            if redacted is None:
                raise Blocked("Training log needs manual credential redaction")
            data = redacted.encode("utf-8")
        if new.exists() and new.read_bytes() != data:
            if name != "verification.json":
                # Partial evaluations may add protocol rows, never change a prior row.
                if name in METHODS_JSON and all(row in read(old, []) for row in read(new, [])):
                    pass
                elif name == "postproc_cost.json" and all(read(old,{}).get(k)==v for k,v in read(new,{}).items()):
                    pass
                elif name == "hf.json":
                    prior, updated = read(new,{}), read(old,{})
                    if any(prior.get(key)!=updated.get(key) for key in ("lock","sha256","bytes")):
                        raise Blocked("HF storage migration must preserve model identity and export bytes")
                    archived = ROOT/"weights/history"/spec["id"]/lock["run_id"]/f"{prior['revision']}.json"
                    if archived.exists() and read(archived)!=prior:
                        raise Blocked("Prior HF revision already has a conflicting record")
                    put(archived,prior)
                else:
                    raise Blocked(f"Refusing to replace a different artifact: {name}")
        if name != "verification.json":
            new.write_bytes(data)
    put(dest/"artifact_manifest.json", dict(lock=lock, sha256={p.name:sha(p) for p in artifact_paths(spec, lock)}))
    collect()
    paths = [dest.relative_to(ROOT).as_posix(), "results/MASTER_RESULTS.csv", "results/MASTER_EFFICIENCY.csv",
             "results/MASTER_TRAINING.csv", "results/PILOT_MASTER_RESULTS.csv", "weights",
             "README.md", "report"]
    if process(ROOT, "diff", "--cached", "--name-only").stdout.strip():
        raise Blocked("Finish unrelated staged changes before synchronization")
    process(ROOT, "add", "--", *paths)
    if process(ROOT, "diff", "--cached", "--name-only").stdout.strip():
        process(ROOT, "commit", "-m", f"Record verified artifacts for {spec['id']}")
    branch = f"refs/heads/results/{spec['id']}/{lock['run_id']}"
    session.confirm()
    from .publication import audit_staged
    audit_staged(all_tracked=True)
    process(ROOT, "push", "origin", f"HEAD:{branch}")
    if not verified_remote(spec, lock):
        raise Blocked(f"Merge the result branch through the protected-main PR before finalize: {branch}")

METHODS_JSON = {f"{name}.json" for name in METHODS}

def csv_file(path, rows, empty_header):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys([*empty_header, *(key for row in rows for key in row)]))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key:json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value,(list,dict))
                             else value for key,value in row.items()})

def aggregate():
    metrics, efficiency, training, weights = [], [], [], []
    formal = RESULTS/"runs"
    seen = set()
    snapshot = read(ROOT/"registry/snapshot.json", {}).get("states", {})
    for key, spec in SPECS.items():
        if not (formal/key).exists():
            continue
        dirs = sorted((formal/key).iterdir())
        selected = snapshot.get(key, {}).get("run_id")
        if len(dirs) > 1 and not selected:
            raise Blocked(f"No canonical run selected for {key}")
        for folder in dirs:
            if selected and folder.name != selected:
                continue
            proof = read(folder/"artifact_manifest.json", {})
            lock = proof.get("lock")
            if not lock:
                continue
            for file, checksum in proof["sha256"].items():
                if not (folder/file).is_file() or sha(folder/file) != checksum:
                    raise Blocked(f"Central result checksum differs: {folder.name}/{file}")
            for method in METHODS:
                rows = read(folder/f"{method}.json", [])
                if not metrics_valid(rows, spec, lock, method):
                    continue
                for row in rows:
                    index = tuple(row[key] for key in ("experiment_id","run_id","split","protocol","epoch","postproc"))
                    if index in seen:
                        raise Blocked(f"Duplicate metric key: {index}")
                    seen.add(index)
                    metrics.append(row)
            for flavor in ("efficiency", "efficiency_canonical"):
                row = read(folder/f"{flavor}.json")
                if row and row.get("weights_sha") == lock["weight_sha"]:
                    for view, values in row["view"].items():
                        efficiency.append(dict(experiment_id=key, **{k:v for k,v in row.items() if k!="view"},
                                               view=view, **values))
            if (folder/"train.jsonl").exists():
                training.extend(dict(experiment_id=key, run_id=folder.name, **json.loads(line))
                                for line in (folder/"train.jsonl").read_text(encoding="utf-8").splitlines())
            entry = read(folder/"hf.json", {})
            if entry.get("lock") == lock and entry.get("anonymous_download_verified"):
                weights.append(entry)
    return metrics, efficiency, training, weights

def markdown_table(columns, rows):
    header = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    return "\n".join(header + ["| " + " | ".join(str(c).replace("|","\\|").replace("\n"," ") for c in row) + " |"
                               for row in rows])

def collect():
    metrics, efficiency, training, weights = aggregate()
    historical = read(RESULTS/"historical/index.json", [])
    csv_file(RESULTS/"MASTER_RESULTS.csv", metrics, ["experiment_id","run_id","protocol","postproc","rank1_pct","map_pct"])
    csv_file(RESULTS/"MASTER_EFFICIENCY.csv", efficiency, ["experiment_id","run_id","view","canonical"])
    csv_file(RESULTS/"MASTER_TRAINING.csv", training, ["experiment_id","run_id","epoch","step"])
    csv_file(RESULTS/"PILOT_MASTER_RESULTS.csv", historical, ["source","experiment_id","protocol","rank1_pct","map_pct"])
    put(ROOT/"weights/manifest.json", weights)
    from .render import render
    render(metrics, efficiency, training, weights, historical)
