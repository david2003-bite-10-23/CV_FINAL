"""ViSA v1.5 operator interface."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

from .registry import Registry, initial, now, process, stale, target
from .settings import Blocked, inputs, local_settings
from .spec import METHODS, ROOT, SPECS, digest, put, read, sha

AUDIT = ROOT / "registry" / "inventory.json"
PIPELINE = ("train", "final-eval", "efficiency", "diagnostics", "upload", "repro-check", "verify", "sync", "finalize")

def folder_for(local, key, run_id):
    base = Path(local.get("artifact_workspace", ".local/runs"))
    directory = base if base.is_absolute() else ROOT/base
    if not run_id or not all(c.isalnum() or c in "-_" for c in run_id):
        raise Blocked("Missing or unsafe canonical run ID")
    return directory / key / run_id

def readiness(spec, local):
    inventory = read(AUDIT, {}).get(spec["id"], {})
    if inventory.get("disposition") not in ("approved_new", "verified_reuse"):
        return inventory.get("blocker", "Existing-result inventory awaits sign-off")
    try:
        inputs(spec, local)
    except Blocked as exc:
        return str(exc)
    return None

class Session:
    def __init__(self, local, key):
        url, self.owner = target(local)
        self.registry = Registry(url)
        self.local, self.spec, self.key = local, SPECS[key], key
        self.row = self.registry.snapshot()[1][key]
        if self.row["status"] != "RUNNING" or self.row["owner"] != self.owner:
            raise Blocked("This operation requires the confirmed lease")
        self.token = self.row["lease_id"]
        self.directory = folder_for(local, key, self.row["run_id"])
        self.next_pulse = 0

    def update(self, **fields):
        self.row = self.registry.owned_update(self.key, self.owner, self.token, **fields)
        return self.row

    def confirm(self):
        self.row = self.registry.lease(self.key, self.owner, self.token)
        return self.row

    def pulse(self, force=False, **fields):
        if force or time.monotonic() >= self.next_pulse:
            self.update(**fields)
            self.next_pulse = time.monotonic()+900

def e120(session):
    from .evaluation import checkpoint_proof
    return checkpoint_proof(session.directory, session.spec, session.row["run_id"])

def claim(local, key=None):
    url, owner = target(local)
    registry = Registry(url)
    _, records = registry.snapshot()
    for spec in sorted(SPECS.values(), key=lambda item: item["priority"]):
        candidate = spec["id"]
        if key and candidate != key:
            continue
        reason = readiness(spec, local)
        if reason or records[candidate]["status"] != "TODO":
            if key:
                raise Blocked(reason or f"{key} is not TODO")
            continue
        try:
            return registry.claim(candidate, owner)
        except Blocked:
            if key or registry.snapshot()[1][candidate]["status"] == "TODO":
                raise
    return None

def heartbeat_fields(session, phase, epoch=None):
    fields = {"phase": phase}
    if epoch is not None:
        fields["current_epoch"] = epoch
    session.pulse(force=True, **fields)

def official_weight(session):
    from .artifacts import download, WEIGHTS
    from .datasets import train_manifest
    from .evaluation import evaluator_sha
    directory = session.directory
    if (directory/"E120.pth").is_file():
        path, lock, train = e120(session)
        fixed = session.row.get("final_allowlist")
        if fixed and {k:v for k,v in fixed.items() if k!="test_split_sha"} != lock:
            raise Blocked("Local E120 differs from the committed evaluation allowlist")
        lock = fixed or lock
        return path, lock, train, False
    record = next((r for r in read(WEIGHTS, []) if r.get("experiment_id") == session.key
                   and r.get("run_id") == session.row["run_id"]), None)
    if not record:
        raise Blocked("Missing local E120 and a verified, public HF artifact for this run")
    lock = record["lock"]
    if lock != session.row.get("final_allowlist") or lock["evaluator_sha"] != evaluator_sha():
        raise Blocked("Public weight does not match the published E120 evaluation lock")
    root, _, steps = inputs(session.spec, session.local)
    train = train_manifest(session.spec, root, steps)
    if train["sha256"] != lock["identity"]["manifest_sha"]:
        raise Blocked("Cross-machine training split fingerprint differs")
    return download(record), lock, train, True

def run_stage(session, stage):
    spec, local, directory = session.spec, session.local, session.directory
    session.confirm()
    if stage in ("train", "resume", "preflight"):
        if stage != "preflight" and readiness(spec, local):
            raise Blocked(readiness(spec, local))
        if stage == "resume" and not list(directory.glob("E[0-9][0-9][0-9].pth")):
            raise Blocked("No resume checkpoint found")
        if stage != "preflight" and (directory/"E120.pth").exists():
            e120(session)
            return
        script = ROOT/"scripts/workspace.py"
        session.update(phase="preflight")
        directory.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-X", "utf8", "-u", str(script), "_train_worker", "--id", session.key,
                   *([] if stage != "preflight" else ["--smoke"])]
        log_name = "preflight.log" if stage == "preflight" else "train.log"
        with (directory/log_name).open("a", encoding="utf-8") as log, subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace"
        ) as child:
            for line in child.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            if child.wait():
                raise subprocess.CalledProcessError(child.returncode, command)
        return
    if stage == "sync":
        from .results import sync_run
        sync_run(session)
        return
    if stage in ("verify", "finalize"):
        from .results import validate_run
        checkpoint, lock, train, public = official_weight(session)
        checks = validate_run(spec, directory, lock, train, public=public)
        if stage == "verify":
            put(directory/"verification.json", dict(checks=checks, timestamp=now(), lock=lock))
            session.update(phase="verifying", completion_checks=checks)
        elif all(checks.values()):
            session.update(status="COMPLETED", phase="verified", current_epoch=120,
                           completion_checks=checks, lease_id=None)
        else:
            raise Blocked("Cannot finalize: " + ", ".join(k for k,v in checks.items() if not v))
        return
    checkpoint, lock, train, public = official_weight(session)
    root, _, _ = inputs(spec, local)
    if stage == "final-eval":
        from .evaluation import evaluate
        if session.row.get("final_allowlist") is None and not public:
            from .datasets import test_manifest
            lock["test_split_sha"] = test_manifest(spec, root, train)["sha256"]
            session.update(phase="retrieval", final_allowlist=lock, current_epoch=120,
                           code_commit=lock["identity"]["code_sha"],
                           config_sha256=lock["identity"]["resolved_config_sha"],
                           split_sha256=train["sha256"])
        if session.confirm().get("final_allowlist") != lock:
            raise Blocked("Official test allowlist is absent or differs")
        directory.mkdir(parents=True, exist_ok=True)
        evaluate(spec, directory, root, checkpoint, lock, train, public=public,
                 pulse=lambda: session.pulse(phase="retrieval"))
    elif stage == "efficiency":
        from .artifacts import benchmark
        existing = read(directory/"efficiency.json", {})
        if existing.get("weights_sha") != lock["weight_sha"]:
            session.update(phase="efficiency")
            benchmark(spec, directory, checkpoint, lock, lambda: session.pulse(phase="efficiency"),public=public)
    elif stage == "upload":
        if session.row.get("final_allowlist") != lock:
            raise Blocked("Publish only an E120 that matches the committed final evaluation lock")
        from .artifacts import upload
        if public:
            return
        session.update(phase="uploading")
        upload(spec, local, directory, checkpoint, lock, session.pulse)
    elif stage == "diagnostics":
        from .diagnostics import save_diagnostics
        save_diagnostics(spec, directory, root, checkpoint, lock, train, public)
    elif stage == "repro-check":
        from .diagnostics import verify_export
        verify_export(spec, directory, root, lock, train, session.pulse)

def run_pipeline(session, repair=False):
    has_e120 = (session.directory/"E120.pth").exists()
    has_locked_run = bool(session.row.get("final_allowlist"))
    if repair and not (has_e120 or has_locked_run):
        raise Blocked("Repair will not retrain an unlocated E120 checkpoint")
    failures = {}
    for stage in PIPELINE:
        if stage == "train" and (repair or has_e120 or has_locked_run):
            continue
        try:
            run_stage(session, stage)
        except (Blocked, RuntimeError, subprocess.CalledProcessError) as exc:
            failures[stage] = str(exc)
            print(f"{session.key} {stage} blocked: {exc}", file=sys.stderr, flush=True)
            if stage == "train":
                break
    if failures:
        session.directory.mkdir(parents=True, exist_ok=True)
        put(session.directory/"blockers.json", dict(timestamp=now(), stages=failures))
        session.update(phase="blocked", blocked_reason="; ".join(f"{k}: {v}" for k,v in failures.items()))
        raise Blocked(f"{session.key} still has pending checks")

def reproduce(args):
    from .artifacts import download, locate_record
    from .datasets import train_manifest
    from .evaluation import evaluate, evaluator_sha
    spec = SPECS[args.id]
    record = locate_record(spec["dataset"], spec["model_id"])
    lock = record["lock"]
    if lock["evaluator_sha"] != evaluator_sha() or lock["spec_sha"] != digest(spec):
        raise Blocked("Checkout evaluator/spec differs from the published lock")
    data = Path(args.dataset_root).resolve()
    steps = lock["step"]//120
    manifest = train_manifest(spec, data, steps)
    if manifest["sha256"] != lock["identity"]["manifest_sha"]:
        raise Blocked("Local dataset train split has the wrong fingerprint")
    output = Path(args.output).resolve()
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT/".local"):
        raise Blocked("Choose an output directory outside the tracked workspace")
    output.mkdir(parents=True, exist_ok=True)
    evaluate(spec, output, data, download(record), lock, manifest, public=True)

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="command", required=True)
    ids = ("run", "repair", "resume", "heartbeat", "release-claim", "preflight", "train", "final-eval",
           "efficiency", "diagnostics", "upload", "download", "repro-check", "verify", "sync", "finalize",
           "reproduce", "_train_worker")
    for command in (*ids, "claim", "run-next", "list", "collect", "report", "init-registry", "snapshot"):
        sub = commands.add_parser(command)
        sub.add_argument("--dry-run", action="store_true")
        if command in ids or command == "claim":
            sub.add_argument("--id", choices=SPECS, required=command in ids)
        if command == "claim":
            sub.add_argument("--auto", action="store_true")
        if command == "list":
            sub.add_argument("--ready", action="store_true")
            sub.add_argument("--remote", action="store_true")
        if command == "preflight":
            sub.add_argument("--local", action="store_true", help="Only train-data GPU smoke, no remote or formal run")
        if command == "_train_worker":
            sub.add_argument("--smoke", action="store_true")
        if command == "reproduce":
            sub.add_argument("--dataset-root", required=True)
            sub.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    if args.dry_run:
        print(json.dumps(dict(action=args.command, model=SPECS.get(getattr(args,"id",None))), ensure_ascii=False, indent=2))
        return 0
    local, command = local_settings(), args.command
    try:
        if command == "list":
            rows = Registry(target(local)[0]).snapshot()[1] if args.remote else {
                key: initial(spec) for key,spec in SPECS.items()}
            for key, row in rows.items():
                reason = readiness(SPECS[key], local)
                if not args.ready or (not reason and row["status"] == "TODO"):
                    print(f"{key:10} {row['status']:10} {row['phase']:15} {reason or ''}")
        elif command in ("collect", "report"):
            from .results import collect
            collect()
        elif command == "snapshot":
            head, rows = Registry(target(local)[0]).snapshot()
            timestamp = now()
            put(ROOT/"registry/snapshot.json", dict(commit=head, captured_at=timestamp,
                states={key:dict(row, stale=stale(row,timestamp)) for key,row in rows.items()}))
        elif command == "init-registry":
            Registry(target(local)[0]).initialize()
        elif command == "download":
            from .artifacts import download, locate_record
            spec = SPECS[args.id]
            print(download(locate_record(spec["dataset"], spec["model_id"])))
        elif command == "reproduce":
            reproduce(args)
        elif command == "preflight" and args.local:
            from .train import execute
            revision = process(ROOT, "rev-parse", "HEAD").stdout.strip()
            folder = ROOT/".local/preflight"/args.id/f"{revision[:12]}-{uuid4().hex[:8]}"
            print(f"Local preflight evidence: {folder}", flush=True)
            try:
                execute(SPECS[args.id], local, folder, smoke=True)
            except (Blocked, RuntimeError, OSError, ValueError) as exc:
                put(folder/"failure.json", dict(status="blocked", timestamp=now(), error=str(exc)))
                raise
        elif command == "claim":
            if bool(args.id) == args.auto:
                ap.error("claim requires a single --id or --auto")
            row = claim(local, args.id)
            if not row:
                raise Blocked("No ready unclaimed model")
            print(json.dumps(row, ensure_ascii=False))
        elif command == "run-next":
            failures = False
            while row := claim(local):
                try:
                    run_pipeline(Session(local, row["id"]))
                except Blocked as exc:
                    print(exc, file=sys.stderr)
                    failures = True
            return 2 if failures else 0
        else:
            if command == "run":
                url, owner = target(local)
                existing = Registry(url).snapshot()[1][args.id]
                if existing["status"] == "TODO":
                    claim(local, args.id)
            session = Session(local, args.id)
            if command == "_train_worker":
                if not args.smoke and readiness(session.spec, local):
                    raise Blocked(readiness(session.spec, local))
                from .train import execute
                execute(session.spec, local, session.directory, smoke=args.smoke,
                        heartbeat=lambda e,phase: heartbeat_fields(session, phase, e))
            elif command in ("run", "repair"):
                run_pipeline(session, repair=command == "repair")
            elif command == "heartbeat":
                session.pulse(force=True)
            elif command == "release-claim":
                if (ROOT/".local/gpu_writer.lock").exists():
                    raise Blocked("Wait until the local GPU writer exits before releasing a lease")
                session.update(status="TODO", phase="retry_pending", owner=None, lease_id=None)
            else:
                run_stage(session, command)
        return 0
    except (Blocked, OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
