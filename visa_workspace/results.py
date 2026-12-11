"""Evidence validation, synchronization, and deterministic research exports."""
import csv
import hashlib
import json
import math
import re
import subprocess
from statistics import mean, median, stdev
from pathlib import Path
from urllib.parse import quote

from .registry import process
from .settings import Blocked
from .spec import FORMAL_SPECS, METHODS, REPRO_MODELS, ROOT, SPECS, digest, put, read, sha

RESULTS = ROOT/"results"
TRAIN_FILES = ("resolved.yaml", "provenance.json", "commands.md", "train.jsonl", "optimizer_groups.json")
FILES = (*TRAIN_FILES, "frozen_parameters.json", "train.log", "plain.json", "alpha_qe.json", "test_summary.json",
         "reranking.json", "efficiency.json", "efficiency_canonical.json", "postproc_cost.json", "hf.json",
         "verification.json", "evaluation_identity.json", "reproducibility.json", "diagnostics.json", "test_depth_cache.json",
         "visualization_receipt.json")

def destination(spec, lock):
    return RESULTS/"runs"/spec["id"]/lock["run_id"]

def main_commit():
    remote = process(ROOT, "ls-remote", "--exit-code", "origin", "refs/heads/main")
    revision = remote.stdout.split()[0]
    process(ROOT, "fetch", "--no-tags", "origin", revision)
    return revision

def metrics_valid(rows, spec, lock, method):
    if not isinstance(rows,list) or len(rows) != len(spec["protocols"]):
        return False
    return set(spec["protocols"]) == {r.get("protocol") for r in rows} and all(
        r.get("epoch") == 120 and r.get("global_step") == lock["step"]
        and r.get("experiment_id") == spec["id"] and r.get("run_id") == lock["run_id"]
        and r.get("model_id") == spec["model_id"] and r.get("group_ids") == [spec["group"]]
        and r.get("seed") == spec["seed"] and r.get("code_sha") == lock["identity"]["code_sha"]
        and r.get("dataset") == spec["dataset"] and r.get("split") == "official_test"
        and r.get("source_kind") == "official" and r.get("verification_level") == "raw"
        and isinstance(r.get("timestamp"), str) and bool(r.get("timestamp"))
        and bool(re.fullmatch(r"[0-9a-f]{64}", str(r.get("hardware_id", ""))))
          and r.get("postproc") == method and r.get("evaluator_sha") == lock["evaluator_sha"]
          and ("feature_dim" not in spec or r.get("feature_dim")==spec["feature_dim"] and r.get("readout")==spec["readout"])
        and r.get("resolved_config_sha") == lock["identity"]["resolved_config_sha"]
        and r.get("checkpoint_sha") == lock["weight_sha"]
        and r.get("split_sha") == lock.get("test_split_sha") and bool(lock.get("test_split_sha"))
        and 0 < r.get("n_valid_query", 0) <= r.get("n_query", 0) and r.get("n_gallery", 0) > 0
        and all(isinstance(r.get(k), (int,float)) and math.isfinite(r[k]) and 0 <= r[k] <= 100
                for k in ("rank1_pct", "map_pct")) for r in rows)

def remote_bundle(spec, lock, ref=None):
    from .run_identity import git_blob
    directory = destination(spec, lock).relative_to(ROOT).as_posix()
    if ref is None:
        ref = main_commit()
    present = process(ROOT, "show", f"{ref}:{directory}/artifact_manifest.json", check=False)
    if present.returncode:
        return {}
    document = json.loads(present.stdout)
    if document.get("lock") != lock or not set(document.get("sha256", {})) <= set(FILES):
        raise Blocked("Central run manifest differs from the original lock")
    files = {}
    for name, expected in document["sha256"].items():
        data = git_blob(f"{directory}/{name}", ref)
        if hashlib.sha256(data).hexdigest() != expected:
            raise Blocked(f"Central run artifact checksum differs: {name}")
        files[name] = data
    return files

def hydrate_remote(spec, folder, lock):
    files = remote_bundle(spec, lock)
    needed = {*TRAIN_FILES, "hf.json"}
    if spec["frozen"]:
        needed.add("frozen_parameters.json")
    if not needed <= files.keys():
        raise Blocked("Remote handoff bundle lacks original training and HF evidence")
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        target = folder/name
        if target.exists():
            if target.read_bytes() != data:
                raise Blocked(f"Local handoff artifact conflicts with approved evidence: {name}")
        else:
            with target.open("xb") as stream:
                stream.write(data)

def hf_valid(record, lock):
    if (record.get("lock") != lock or record.get("format") != "safetensors"
        or record.get("checkpoint_sha") != lock["weight_sha"]
        or not re.fullmatch(r"[0-9a-f]{64}", record.get("sha256", ""))
        or not all(record.get(key) is True for key in (
            "anonymous_download_verified", "strict_load_verified", "forward_equivalence_verified"
        ))):
        return False
    from .artifacts import download
    download(record)
    return True

def verified_remote(spec, lock, folder=None, handoff=False):
    files = remote_bundle(spec, lock)
    needed = {*TRAIN_FILES, "hf.json"}
    if spec["frozen"]:
        needed.add("frozen_parameters.json")
    if not handoff:
        if spec.get("schema")=="v1.7-concat1536":
            needed.update(("plain.json","efficiency_canonical.json","reproducibility.json","visualization_receipt.json"))
        else:
            needed.update("plain.json alpha_qe.json reranking.json evaluation_identity.json test_summary.json postproc_cost.json efficiency_canonical.json reproducibility.json".split())
        if spec["e6"] or spec["e7"]:
            needed.add("diagnostics.json")
    if not needed <= files.keys():
        return False
    if handoff:
        return hf_valid(json.loads(files["hf.json"]), lock)
    return folder is not None and all((folder/name).is_file() and (folder/name).read_bytes() == files[name] for name in needed)

def timings(values, count):
    return isinstance(values, list) and len(values) == count and all(
        type(value) in (int, float) and math.isfinite(value) and value > 0 for value in values
    )

def efficiency_valid(row, lock, canonical=False):
    from .benchmarking import benchmark_workers_valid
    if row.get("record_schema")=="canonical-1536-v1":
        return efficiency_1536_valid(row,lock,canonical)
    if (not benchmark_workers_valid(row)
        or row.get("weights_sha") != lock["weight_sha"] or row.get("run_id") != lock["run_id"]
        or set(row.get("view", {})) != {"Aerial", "Ground"} or row.get("batch") != 1
        or row.get("dtype") != "FP32" or row.get("resolution") != [256, 128]
        or row.get("warmup") != 50 or row.get("n_timed") != 200 or row.get("repeats") != 2
        or not re.fullmatch(r"[0-9a-f]{64}", row.get("measurement_code_sha", ""))
        or not 0 < row.get("params_inference", 0) <= row.get("params_total", 0)
        or not 0 < row.get("params_trainable", 0) <= row.get("params_total", 0)):
        return False
    if canonical:
        from .benchmarking import hardware_lock
        profile = hardware_lock()
        scope = row.get("scope", [])
        key = lock["identity"]["id"]
        if (not profile or row.get("hardware") != profile["hardware"]
            or row.get("profile_sha256") != digest(profile)
            or len(row.get("conditions", [])) != 2
            or not row.get("session") or not scope or scope != sorted(set(scope))
            or not set(scope) <= SPECS.keys() or key not in scope
            or row.get("orders") != [[1, scope.index(key)], [2, len(scope)-1-scope.index(key)]]):
            return False
    for view in row["view"].values():
        raw = view.get("samples_ms")
        if not timings(raw, 400):
            return False
        expected = dict(latency_mean_ms=mean(raw), latency_median_ms=median(raw),
                        latency_stdev_ms=stdev(raw), latency_p95_ms=sorted(raw)[int(.95*(len(raw)-1))])
        if any(view.get(key) != value for key,value in expected.items()) or not 0 < view.get("gmacs", 0) == view.get("gflops", 0)/2:
            return False
    return True


def efficiency_1536_valid(row,lock,canonical):
    from .benchmarking import hardware_lock
    from .spec import CONCAT_SPECS, V3_EFFICIENCY_TASK
    profile=hardware_lock()
    keys={f"{v}/B{n}" for v in ("Aerial","Ground") for n in (1,64)}
    if not (canonical and profile and row.get("hardware")==profile and row.get("profile_sha256")==digest(profile)
            and lock["experiment_id"] in CONCAT_SPECS and row.get("project_task")==V3_EFFICIENCY_TASK
            and row.get("weights_sha")==lock["weight_sha"] and row.get("run_id")==lock["run_id"]
            and row.get("feature_dim")==1536 and row.get("dtype")=="FP32" and type(row.get("num_workers")) is int
            and row["num_workers"]==0 and row.get("warmup")==100 and row.get("samples")==500 and row.get("rounds")==5
            and set(row.get("view",{}))==keys and row.get("unsupported_ops")
            and re.fullmatch(r"[0-9a-f]{64}",row.get("measurement_code_sha",""))
            and 0<row.get("params_inference_active",0)<=row.get("params_total",0)
            and 0<row.get("params_trainable",0)<=row.get("params_total",0)):
        return False
    for view in row["view"].values():
        runs=view.get("raw_ms",[])
        if len(runs)!=5 or not all(timings(batch,500) for batch in runs) or len(view.get("telemetry",[]))!=5:
            return False
        if view.get("latency_median_ms")!=median(t for batch in runs for t in batch) or not (
                math.isfinite(view.get("gflops",0)) and view["gflops"]>0):
            return False
    return True

def training_valid(spec, folder, lock, train):
    import yaml

    cfg = folder/"resolved.yaml"
    identity = lock["identity"]
    provenance = read(folder/"provenance.json", {})
    log = folder/"train.jsonl"
    groups = read(folder/"optimizer_groups.json", [])
    if not cfg.is_file() or not log.is_file() or not isinstance(groups, list) or not groups:
        return False
    names = [name for group in groups for name in group.get("names", [])]
    if not names or len(names) != len(set(names)) or any(
        type(group.get("lr")) not in (float, int) or group["lr"] <= 0 for group in groups
    ):
        return False
    resolved_config = cfg.read_text(encoding="utf-8")
    try:
        config = yaml.safe_load(resolved_config)
    except yaml.YAMLError:
        return False
    if not isinstance(config, dict) or not isinstance(config.get("SOLVER", {}), dict):
        return False
    solver = config.get("SOLVER", {})
    recorded_factor = "VIEW_TOKEN_LR_FACTOR" in solver
    if spec["frozen"] or recorded_factor:
        from .model import VIEW_TOKENS
        factor = 0.2 if recorded_factor and spec["initialization"] == "E240" else 1.0
        if solver.get("VIEW_TOKEN_LR_FACTOR", 1.0) != factor:
            return False
        rates = {name: group["lr"] for group in groups for name in group["names"]}
        if any(rates.get(name) != .008 * factor for name in VIEW_TOKENS):
            return False
    if spec["frozen"]:
        frozen = read(folder/"frozen_parameters.json", {})
        parameters = frozen.get("parameters", {})
        if (not parameters or set(parameters) & rates.keys()
            or not re.fullmatch(r"[0-9a-f]{64}", frozen.get("sha256", ""))
            or frozen.get("excluded_from_optimizer") is not True):
            return False
    if (digest(resolved_config) != identity["resolved_config_sha"]
        or provenance.get("identity") != identity or train.get("sha256") != identity["manifest_sha"]
        or provenance.get("total_steps") != lock["step"] or lock["step"] != 120*train["steps_per_epoch"]):
        return False
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    return [row.get("epoch") for row in rows] == list(range(1, 121)) and all(
        row.get("global_step", row.get("step")) == row["epoch"]*train["steps_per_epoch"]
        and type(row.get("loss")) in (int,float) and math.isfinite(row["loss"]) for row in rows)

def validate_run(spec, folder, lock, train, public=False, official=None):
    evaluation = read(folder/"evaluation_identity.json", {})
    summary = read(folder/"test_summary.json", {})
    cost = read(folder/"postproc_cost.json", {})
    methods = {}
    raw_metrics = {}
    for method in METHODS:
        rows = read(folder/f"{method}.json", [])
        raw_metrics[method] = {row["protocol"]: row for row in rows}
        methods[method] = metrics_valid(rows, spec, lock, method) and all(
            row["split_sha"] == evaluation.get("test_manifest_sha") == summary.get("split_sha") and
            {key: row[key] for key in ("n_query", "n_gallery", "n_valid_query")} ==
            summary.get("protocols", {}).get(row["protocol"]) and
            cost.get(f"{method}/{row['protocol']}", {}).get("checkpoint_sha") == lock["weight_sha"] and
            timings(cost[f"{method}/{row['protocol']}"].get("samples_seconds"), 3) for row in rows)
    official_counts = {protocol: dict(n_query=len(rows["query"]), n_gallery=len(rows["gallery"]),
                        n_valid_query=rows["valid_queries"])
                       for protocol, rows in (official or {}).get("protocols", {}).items()}
    if spec.get("dmgf"):
        depth = read(folder/"test_depth_cache.json", {})
        if (not re.fullmatch(r"[0-9a-f]{64}", depth.get("sha256", ""))
            or depth.get("sha256") != evaluation.get("test_depth_sha")
            or depth.get("split_sha") != lock["test_split_sha"]
            or not re.fullmatch(r"[0-9a-f]{64}", lock["identity"].get("train_depth_sha", ""))):
            methods = dict.fromkeys(METHODS, False)
    if (not official_counts or official["sha256"] != lock["test_split_sha"]
        or official_counts != summary.get("protocols")):
        methods = dict.fromkeys(METHODS, False)
    efficiency = read(folder/"efficiency.json", {})
    canonical = read(folder/"efficiency_canonical.json", {})
    hf = read(folder/"hf.json", {})
    if public and not hf:
        from .artifacts import WEIGHTS
        hf = next((r for r in read(WEIGHTS, []) if r.get("lock") == lock),{})
    hf_ok = hf_valid(hf, lock)
    repro = read(folder/"reproducibility.json", {})
    diag = read(folder/"diagnostics.json", {})
    external = lock["identity"].get("source") == "external"
    deviations = read(folder/"provenance.json", {}).get("external", {}).get("config_deviations")
    shared_efficiency = efficiency_valid(canonical, lock, canonical=True)
    checks = dict(code_config=lock["identity"]["spec_sha"] == digest(spec)
                  and (not external or isinstance(deviations, list)),
                  training=training_valid(spec, folder, lock, train), **methods,
                  # Preserve the legacy check key without requiring another GPU measurement.
                  efficiency_local=efficiency_valid(efficiency, lock) or shared_efficiency,
                  efficiency_canonical=shared_efficiency,
                  diagnostics_applicable=(not (spec["e6"] or spec["e7"])) or
                  (diag.get("checkpoint_sha") == lock["weight_sha"] and diagnostics_valid(spec, diag)),
                  hf_weights=hf_ok, reproducibility=repro.get("checkpoint_sha") == lock["weight_sha"]
                  and repro.get("revision") == hf.get("revision") and repro.get("export_sha256") == hf.get("sha256")
                  and repro.get("strict_load_verified") is True and repro.get("anonymous_download_verified") is True
                  and repro.get("test_split_sha") == lock["test_split_sha"]
                  and reproducibility_valid(spec, lock, repro, raw_metrics))
    checks["synced"] = verified_remote(spec, lock, folder)
    checks["verified"] = all(checks.values())
    return checks

def reproducibility_valid(spec, lock, repro, expected):
    if spec["model_id"] not in REPRO_MODELS:
        return repro.get("recomputed_metrics") == {}
    for method in METHODS:
        rows = repro.get("recomputed_metrics", {}).get(method, [])
        if not metrics_valid(rows, spec, lock, method) or any(
            row["protocol"] not in expected[method] or any(
                abs(row[key] - expected[method][row["protocol"]][key]) > .01
                for key in ("rank1_pct", "map_pct")
            ) for row in rows
        ):
            return False
    return True

def diagnostics_valid(spec, diag):
    selection = diag.get("selection", [])
    routing = diag.get("routing", {})
    return (
        not spec["e6"] or bool(selection) and all(
            len(set(row[branch]["selected"])) == 64 and row[branch]["top48_preserved"] is True
            for row in selection for branch in ("INV", "SPE")
        )
    ) and (
        not spec["e7"] or set(routing) == {"shared", "aerial", "ground"} and all(
            [row.get("epoch") for row in rows] == list(range(1, 121)) and all(
                row["items"] > 0 and len(row["selected"]) == spec["experts"]
                and sum(row["selected"]) == 2*row["items"] for row in rows
            ) for rows in routing.values()
        )
    )

def retired_runs(root, key):
    return read(root/"registry/retired_runs.json", {}).get(key, {})


def stage_artifacts(root, spec, folder, lock):
    from .inventory import sanitize
    if lock["run_id"] in retired_runs(root, spec["id"]):
        raise Blocked("This run was retired from the official results")
    dest = root/"results"/"runs"/spec["id"]/lock["run_id"]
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
                elif (name == "efficiency_canonical.json" and not efficiency_valid(read(new),lock,canonical=True)
                      and efficiency_valid(read(old),lock,canonical=True)):
                    archived = dest/"efficiency_history"/f"{sha(new)}.json"
                    archived.parent.mkdir(exist_ok=True)
                    if not archived.exists():
                        archived.write_bytes(new.read_bytes())
                elif name == "hf.json":
                    prior, updated = read(new,{}), read(old,{})
                    if any(prior.get(key)!=updated.get(key) for key in ("lock","sha256","bytes")):
                        raise Blocked("HF storage migration must preserve model identity and export bytes")
                    archived = root/"weights/history"/spec["id"]/lock["run_id"]/f"{prior['revision']}.json"
                    if archived.exists() and read(archived)!=prior:
                        raise Blocked("Prior HF revision already has a conflicting record")
                    put(archived,prior)
                else:
                    raise Blocked(f"Refusing to replace a different artifact: {name}")
        if name != "verification.json":
            new.write_bytes(data)
    put(dest/"artifact_manifest.json", dict(lock=lock, sha256={name:sha(dest/name) for name in FILES if (dest/name).is_file()}))


GENERATED = {"README.md", "registry/snapshot.json", "weights/manifest.json",
             "results/MASTER_RESULTS.csv", "results/MASTER_EFFICIENCY.csv", "results/MASTER_TRAINING.csv",
             "results/PILOT_MASTER_RESULTS.csv"}


def sync_run(session):
    import sys
    from tempfile import TemporaryDirectory
    from .workspace import official_weight, write_snapshot
    from .benchmarking import import_measurement
    spec, folder = session.spec, session.directory
    if not session.local.get("publication_approved"):
        raise Blocked("Public source and artifact redistribution has not been approved")
    _, lock, _, _ = official_weight(session, verify_evaluator=False)
    if session.confirm().get("final_allowlist") != lock:
        raise Blocked("Synchronization requires a committed E120 evaluation lock")
    import_measurement(spec, folder, lock)
    if bundle_matches_local(spec, lock, folder):
        return
    branch = f"results/{spec['id']}/{lock['run_id']}"
    ref = f"refs/heads/{branch}"
    main = main_commit()
    tip = process(ROOT, "ls-remote", "origin", ref).stdout.split()
    if tip:
        process(ROOT, "fetch", "--no-tags", "origin", tip[0])
    with TemporaryDirectory() as tmp:
        root = Path(tmp)/"result"
        process(ROOT, "worktree", "add", "--detach", str(root), tip[0] if tip else main)
        try:
            if tip:
                merge = process(root, "-c", f"user.name={session.owner}", "-c",
                                f"user.email={session.owner}@users.noreply.github.com",
                                "merge", "--no-commit", "--no-ff", main, check=False)
                conflicts = process(root, "diff", "--name-only", "--diff-filter=U").stdout.splitlines()
                if merge.returncode and (not conflicts or any(
                    name not in GENERATED and not name.startswith("report/") for name in conflicts
                )):
                    raise Blocked("Resolve raw result conflicts in the result PR; no raw evidence was replaced")
                for name in conflicts:
                    if (root/name).exists():
                        process(root, "checkout", "--ours", "--", name)
                        process(root, "add", "--", name)
                    else:
                        process(root, "rm", "--", name)
            stage_artifacts(root, spec, folder, lock)
            write_snapshot(root, session.registry)
            subprocess.run([sys.executable, "scripts/workspace.py", "collect"], cwd=root, check=True)
            process(root, "add", "--", "results", "weights", "README.md", "report", "registry/snapshot.json")
            subprocess.run([sys.executable, "-c",
                "from visa_workspace.publication import audit_staged; audit_staged(all_tracked=True)"],
                cwd=root, check=True)
            merging = process(root, "rev-parse", "--verify", "MERGE_HEAD", check=False).returncode == 0
            if merging or process(root, "diff", "--cached", "--name-only").stdout.strip():
                process(root, "-c", f"user.name={session.owner}", "-c",
                        f"user.email={session.owner}@users.noreply.github.com",
                        "commit", "-m", f"Record verified artifacts for {spec['id']}")
            session.confirm()
            process(root, "push", "origin", f"HEAD:{ref}")
        finally:
            process(ROOT, "worktree", "remove", "--force", str(root))
    if not bundle_matches_local(spec, lock, folder):
        url = open_results_pr(branch, spec["id"])
        raise Blocked(f"Merge the results PR before finalize: {url}")


def bundle_matches_local(spec, lock, folder):
    files = remote_bundle(spec, lock)
    wanted = {name for name in FILES if name not in ("train.log", "verification.json") and (folder/name).is_file()}
    return bool(wanted) and all(files.get(name) == (folder/name).read_bytes() for name in wanted)


def publish_snapshot(registry):
    import sys
    from tempfile import TemporaryDirectory
    from .workspace import write_snapshot
    main = main_commit()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)/"snapshot"
        process(ROOT, "worktree", "add", "--detach", str(root), main)
        try:
            write_snapshot(root, registry)
            snapshot = read(root/"registry/snapshot.json")
            branch = f"registry/snapshot-{snapshot['commit']}"
            ref = f"refs/heads/{branch}"
            if not process(ROOT, "ls-remote", "origin", ref).stdout.strip():
                subprocess.run([sys.executable, "scripts/workspace.py", "collect"], cwd=root, check=True)
                process(root, "add", "--", "registry/snapshot.json", "README.md", "report", "weights", "results")
                subprocess.run([sys.executable, "-c",
                    "from visa_workspace.publication import audit_staged; audit_staged()"],
                    cwd=root, check=True)
                process(root, "-c", "user.name=ViSA registry", "-c",
                        "user.email=visa-registry@users.noreply.github.com",
                        "commit", "-m", f"Refresh canonical registry snapshot {snapshot['commit'][:12]}")
                process(root, "push", "origin", f"HEAD:{ref}")
        finally:
            process(ROOT, "worktree", "remove", "--force", str(root))
    return open_results_pr(branch, "registry snapshot")

def open_results_pr(branch, key):
    from .registry import TARGET_REPOSITORY
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen
    from urllib.parse import urlencode
    # Git supplies the credential directly to the API client without displaying it.
    import os
    repository = TARGET_REPOSITORY.removeprefix("https://github.com/")
    credential = subprocess.run(["git", "credential", "fill"], cwd=ROOT, capture_output=True,
        text=True, input=f"protocol=https\nhost=github.com\npath={repository}.git\n\n",
        env=dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="Never"), timeout=20)
    token = dict(line.split("=", 1) for line in credential.stdout.splitlines() if "=" in line).get("password")
    fallback = f"{TARGET_REPOSITORY}/compare/main...{quote(branch, safe='/')}?expand=1"
    if not token:
        return fallback
    endpoint = f"https://api.github.com/repos/{repository}/pulls"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
               "User-Agent": "ViSA-Workspace", "Content-Type": "application/json"}
    try:
        query = urlencode(dict(head=f"{repository.split('/')[0]}:{branch}", base="main", state="open"))
        with urlopen(Request(f"{endpoint}?{query}", headers=headers), timeout=20) as response:
            existing = json.load(response)
        if existing:
            return existing[0]["html_url"]
        payload = json.dumps(dict(title=f"Record {key} verified evidence", head=branch, base="main",
                                 body="Review raw evidence and generated central tables.")).encode()
        with urlopen(Request(endpoint, headers=headers, data=payload), timeout=20) as response:
            return json.load(response)["html_url"]
    except (HTTPError, OSError, ValueError):
        return fallback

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
    for key, spec in (SPECS | FORMAL_SPECS).items():
        if not (formal/key).exists():
            continue
        retired = retired_runs(ROOT, key)
        dirs = sorted(folder for folder in (formal/key).iterdir() if folder.name not in retired)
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
            for method in spec.get("methods", METHODS):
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
