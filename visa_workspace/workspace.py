"""ViSA v1.5 operator interface."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

from .registry import EFFICIENCY_TASK, Registry, efficiency_inputs, initial, now, process, stale, target
from .run_identity import import_verified_run, machine_id, training_revision
from .settings import Blocked, inputs, local_settings
from .spec import ARCHIVED_FROM_ACTIVE, EFFICIENCY_MODELS, UNCLAIMABLE, METHODS, OFFICIAL_TOP3, ROOT, SPECS, digest, put, read, sha

AUDIT = ROOT / "registry" / "inventory.json"
PIPELINE = ("train", "final-eval", "diagnostics", "upload", "repro-check", "verify", "sync", "finalize")
READY_DISPOSITIONS = ("approved_new", "verified_reuse", "verified_external")

def approval_for(key):
    return read(AUDIT, {}).get(key, {})

def folder_for(local, key, run_id):
    base = Path(local.get("artifact_workspace", ".local/runs"))
    directory = base if base.is_absolute() else ROOT/base
    if not run_id or not all(c.isalnum() or c in "-_" for c in run_id):
        raise Blocked("Missing or unsafe canonical run ID")
    return directory / key / run_id

def readiness(spec, local):
    inventory = approval_for(spec["id"])
    if inventory.get("disposition") not in READY_DISPOSITIONS:
        return inventory.get("blocker") or "Review existing E120 evidence before starting training"
    if inventory["disposition"] == "verified_reuse":
        if not inventory.get("run_id") or not inventory.get("checkpoint_sha"):
            return "Verified reuse requires its approved original run ID and checkpoint hash"
        return None
    if inventory["disposition"] == "verified_external":
        external = inventory.get("external", {})
        if spec["frozen"] or not inventory.get("checkpoint_sha") or not external.get("repository") \
                or not external.get("commit"):
            return "Verified external run requires its checkpoint hash, repository and commit"
    try:
        inputs(spec, local)
    except Blocked as exc:
        return str(exc)
    return None

def check_claim_local(spec, local, disposition):
    from .datasets import train_manifest
    from .settings import dataset_inputs
    if process(ROOT, "status", "--porcelain", "--untracked-files=normal").stdout.strip():
        raise Blocked("認領前須使用乾淨的 workspace Git 工作目錄")
    root, steps = dataset_inputs(spec, local)
    manifest = train_manifest(spec, root, steps)
    if disposition == "approved_new":
        import torch
        if not torch.cuda.is_available():
            raise Blocked("本機 CUDA 不可用，無法認領新的訓練工作")
    return manifest

class Session:
    def __init__(self, local, key):
        url, self.owner = target(local)
        self.registry = Registry(url)
        self.local, self.spec, self.key = local, SPECS[key], key
        self.row = self.registry.snapshot()[1][key]
        if self.row["status"] != "RUNNING" or self.row["owner"] != self.owner:
            raise Blocked("This operation requires the confirmed lease")
        self.token = self.row["lease_id"]
        self.next_pulse = 0

    @property
    def directory(self):
        if not self.row.get("run_id"):
            raise Blocked("Task is reserved. Complete the existing-result inventory before starting a run.")
        return folder_for(self.local, self.key, self.row["run_id"])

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

def claimable(row, owner):
    return (row.get("id") not in (UNCLAIMABLE | ARCHIVED_FROM_ACTIVE) and row.get("registered") is not False
            and row["status"] == "TODO" and row.get("owner") is None
            and row["phase"] not in ("blocked", "paused") and not row.get("handoff_to")
            and row.get("last_owner") in (None, owner))

def claim(local, key=None):
    url, owner = target(local)
    registry = Registry(url)
    _, records = registry.snapshot()
    for spec in sorted(SPECS.values(), key=lambda item: item["priority"]):
        candidate = spec["id"]
        if key and candidate != key:
            continue
        if not claimable(records[candidate], owner):
            if key:
                registry.require_claim_enabled(key)
                raise Blocked(f"{key} requires registration, retry, handoff, or its current owner")
            continue
        approval = approval_for(candidate)
        disposition = approval.get("disposition")
        if not key:
            try:
                if readiness(spec, local):
                    continue
                check_claim_local(spec, local, disposition)
            except (Blocked, OSError, RuntimeError) as exc:
                print(f"{candidate} 本機檢查未通過：{exc}", file=sys.stderr)
                continue
        try:
            original = approval.get("run_id") if disposition == "verified_reuse" else None
            return registry.claim(candidate, owner, approved_run=original, defer_run=disposition not in READY_DISPOSITIONS)
        except Blocked:
            if key or registry.snapshot()[1][candidate]["status"] == "TODO":
                raise
    return None

def heartbeat_fields(session, phase, epoch=None):
    fields = {"phase": phase}
    if phase == "training":
        fields["training_started"] = True
    if epoch is not None:
        fields["current_epoch"] = epoch
    session.pulse(force=True, **fields)

def official_weight(session, verify_evaluator=True):
    return locked_weight(session.spec, session.directory, session.row, session.local,
                         verify_evaluator=verify_evaluator)

def locked_weight(spec, directory, row, local, verify_train_split=True, verify_evaluator=True):
    from .artifacts import download, WEIGHTS
    from .datasets import train_manifest
    from .evaluation import checkpoint_proof, evaluator_sha
    from .settings import dataset_inputs
    current_train = None
    if verify_train_split:
        root, steps = dataset_inputs(spec, local)
        current_train = train_manifest(spec, root, steps)
    elif not row.get("final_allowlist"):
        raise Blocked("Synthetic-only use requires a published evaluation lock")
    if (directory/"E120.pth").is_file():
        path, lock, train = checkpoint_proof(directory, spec, row["run_id"])
        if spec.get("schema") == "v1.6-v3":
            from .final_v3.operator import evaluation_identity
            lock.update(methods=["plain"], evaluator_sha=evaluation_identity())
        elif spec.get("schema") == "v1.7-concat1536":
            from .final_1536.operator import evaluation_identity
            lock.update(methods=["plain"], evaluator_sha=evaluation_identity())
        if current_train and train["sha256"] != current_train["sha256"]:
            raise Blocked("Local dataset differs from the original E120 training split")
        fixed = row.get("final_allowlist")
        if fixed:
            ignored = {"test_split_sha"}
            if not verify_evaluator:
                ignored.add("evaluator_sha")
            if {k:v for k,v in fixed.items() if k not in ignored} != {k:v for k,v in lock.items() if k not in ignored}:
                raise Blocked("Local E120 differs from the committed evaluation allowlist")
        lock = fixed or lock
        return path, lock, train, False
    record = read(directory/"hf.json") or next((r for r in read(WEIGHTS, [])
                   if r.get("experiment_id") == spec["id"] and r.get("run_id") == row["run_id"]), None)
    if not record and row.get("final_allowlist"):
        from .results import remote_bundle
        bundled = remote_bundle(spec, row["final_allowlist"]).get("hf.json")
        record = json.loads(bundled) if bundled else None
    if not record:
        raise Blocked("Missing local E120 and a verified, public HF artifact for this run")
    lock = record["lock"]
    expected_evaluator=evaluator_sha()
    if spec.get("schema")=="v1.7-concat1536" and verify_evaluator:
        from .final_1536.operator import evaluation_identity
        expected_evaluator=evaluation_identity()
    if lock != row.get("final_allowlist") or (verify_evaluator and lock["evaluator_sha"] != expected_evaluator):
        raise Blocked("Public weight does not match the published E120 evaluation lock")
    if current_train and current_train["sha256"] != lock["identity"]["manifest_sha"]:
        raise Blocked("Cross-machine training split fingerprint differs")
    return download(record), lock, current_train, True

def prepare_reuse(session):
    approval = approval_for(session.key)
    disposition = approval.get("disposition")
    if disposition not in ("verified_reuse", "verified_external"):
        return False
    if session.row.get("final_allowlist") and not (session.directory/"E120.pth").is_file():
        if not session.local.get("reuse_runs", {}).get(session.key):
            official_weight(session)
            return True
    if not (session.directory/"E120.pth").is_file():
        if disposition == "verified_external":
            from .external import import_external_run
            import_external_run(session.spec, session.row["run_id"], approval, session.local, session.directory)
        else:
            import_verified_run(session.spec, session.row["run_id"], approval, session.local, session.directory)
    _, lock, _ = e120(session)
    if disposition == "verified_external":
        if lock["identity"].get("source_checkpoint_sha256") != approval.get("checkpoint_sha"):
            raise Blocked("Local E120 is not derived from the approved external checkpoint")
    elif lock["weight_sha"] != approval.get("checkpoint_sha") or lock["run_id"] != approval.get("run_id"):
        raise Blocked("Local checkpoint is not the approved reuse artifact")
    return True

def run_stage(session, stage):
    spec, local, directory = session.spec, session.local, session.directory
    session.confirm()
    if stage == "efficiency":
        raise Blocked("Per-model GPU measurements are closed; use the PROJECT-EFFICIENCY lease")
    if stage in ("train", "resume", "preflight"):
        if stage != "preflight" and (prepare_reuse(session) or session.row.get("final_allowlist")):
            official_weight(session)
            return
        if stage != "preflight" and readiness(spec, local):
            raise Blocked(readiness(spec, local))
        if stage == "resume" and not list(directory.glob("E[0-9][0-9][0-9].pth")):
            raise Blocked("No resume checkpoint found")
        if stage != "preflight" and (directory/"E120.pth").exists():
            e120(session)
            return
        script = ROOT/"scripts/workspace.py"
        if stage != "preflight":
            head = process(ROOT, "rev-parse", "HEAD").stdout.strip()
            previous = session.row.get("training_head")
            pinned, _ = training_revision(directory, head, expected=previous)
            machine = machine_id()
            if session.row.get("training_machine") not in (None, machine):
                raise Blocked("Incomplete training can resume only on the original machine")
            if session.row.get("training_started") and not list(directory.glob("E[0-9][0-9][0-9].pth")):
                if session.row.get("current_epoch", 0):
                    raise Blocked("Previously started training has no local checkpoint; recover the original run")
            session.update(phase="preflight", training_head=previous or pinned, training_machine=machine)
        else:
            session.update(phase="preflight")
        directory.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-X", "utf8", "-u", str(script), "_train_worker", "--id", session.key,
                   *([] if stage != "preflight" else ["--smoke"])]
        log_name = "preflight.log" if stage == "preflight" else "train.log"
        from .console import TrainingConsole
        log_path = directory/log_name
        console = TrainingConsole()
        console.message(f"{session.key} | 完整日誌 {log_path}")
        with log_path.open("a", encoding="utf-8") as log, subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace"
        ) as child:
            try:
                for line in child.stdout:
                    if console.handle(line):
                        log.write(line)
                        log.flush()
            finally:
                console.finish()
            if child.wait():
                reason = console.error or f"訓練程序結束，代碼 {child.returncode}"
                raise Blocked(f"{reason}。詳見 {log_path}")
        return
    if stage == "sync":
        from .results import sync_run
        sync_run(session)
        return
    if stage in ("verify", "finalize"):
        from .benchmarking import import_measurement
        from .results import validate_run
        checkpoint, lock, train, public = official_weight(session, verify_evaluator=False)
        if session.row.get("final_allowlist") != lock or not lock.get("test_split_sha"):
            raise Blocked("Verification requires the committed official test allowlist")
        import_measurement(spec, directory, lock)
        from .datasets import test_manifest
        from .settings import dataset_inputs
        root, _ = dataset_inputs(spec, local)
        official = test_manifest(spec, root, train)
        if official["sha256"] != lock["test_split_sha"]:
            raise Blocked("Official test parser produced a different split")
        checks = validate_run(spec, directory, lock, train, public=public, official=official)
        if stage == "verify":
            put(directory/"verification.json", dict(checks=checks, timestamp=now(), lock=lock))
            session.update(phase="verifying", completion_checks=checks)
        elif all(checks.values()):
            session.update(status="COMPLETED", phase="verified", current_epoch=120,
                           completion_checks=checks, lease_id=None)
            from .results import publish_snapshot
            try:
                print(publish_snapshot(session.registry), flush=True)
            except (Blocked, OSError, RuntimeError, subprocess.SubprocessError) as exc:
                print(f"Snapshot publication pending; retry snapshot-publish: {exc}", file=sys.stderr)
        elif not checks["efficiency_canonical"]:
            session.update(phase="awaiting_efficiency", completion_checks=checks, blocked_reason=None)
            print(f"{session.key}: E120 saved; waiting for PROJECT-EFFICIENCY", flush=True)
        else:
            raise Blocked("Cannot finalize: " + ", ".join(k for k,v in checks.items() if not v))
        return
    checkpoint, lock, train, public = official_weight(session)
    from .settings import dataset_inputs
    root, _ = dataset_inputs(spec, local)
    if stage in ("final-eval", "upload") and (stage == "final-eval" or session.key == OFFICIAL_TOP3):
        if stage == "final-eval" and session.key == OFFICIAL_TOP3:
            from .results import hf_valid
            record = read(directory/"hf.json", {})
            if not record and public:
                from .artifacts import locate_record
                record = locate_record(spec["dataset"], spec["model_id"])
            if not hf_valid(record, lock):
                raise Blocked("Top-3 official evaluation requires verified anonymous E120 publication first")
        if session.row.get("final_allowlist") is None and not public:
            from .datasets import test_manifest
            lock["test_split_sha"] = test_manifest(spec, root, train)["sha256"]
            session.update(phase="uploading" if stage == "upload" else "retrieval",
                           final_allowlist=lock, current_epoch=120,
                           code_commit=lock["identity"]["code_sha"],
                           config_sha256=lock["identity"]["resolved_config_sha"],
                           split_sha256=train["sha256"])
        if session.confirm().get("final_allowlist") != lock:
            raise Blocked("Official test allowlist is absent or differs")

    if stage == "final-eval":
        from .evaluation_console import evaluate
        directory.mkdir(parents=True, exist_ok=True)
        evaluate(spec, directory, root, checkpoint, lock, train, public=public,
                 pulse=lambda: session.pulse(phase="retrieval"))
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
    failures = {}
    try:
        reused = prepare_reuse(session)
        if repair and not (has_e120 or has_locked_run or reused):
            raise Blocked("Repair will not retrain an unlocated E120 checkpoint")
    except (Blocked, RuntimeError, OSError) as exc:
        session.update(phase="blocked", blocked_reason=str(exc))
        raise
    pipeline = PIPELINE
    if session.key == OFFICIAL_TOP3:
        pipeline = ("train", "upload", *(stage for stage in PIPELINE if stage not in ("train", "upload")))
    for stage in pipeline:
        if stage == "train" and (repair or reused or has_e120 or has_locked_run):
            continue
        if stage == "finalize" and failures:
            break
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

def stopped(session=None):
    if (ROOT/".local/gpu_writer.lock").exists():
        raise Blocked("Wait until the local GPU writer exits before changing ownership or pausing")
    if (session and not session.row.get("final_allowlist")
        and session.row.get("training_machine") not in (None, machine_id())):
        raise Blocked("Only the original training machine can change ownership of an incomplete run")

def handoff(session, recipient):
    import re
    from .results import verified_remote
    if recipient == session.owner or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}", recipient):
        raise Blocked("Handoff requires the other collaborator's GitHub login")
    stopped(session)
    lock = session.row.get("final_allowlist")
    if not lock or not verified_remote(session.spec, lock, handoff=True):
        raise Blocked("Merge the original run evidence and publish its immutable E120 before handoff")
    session.update(status="TODO", phase="paused", owner=None, lease_id=None,
                   last_owner=session.owner, handoff_to=recipient)

def accept_handoff(local, key):
    from .results import hydrate_remote
    url, owner = target(local)
    registry = Registry(url)
    offer = registry.snapshot()[1][key]
    if offer.get("handoff_to") != owner or offer["status"] != "TODO":
        raise Blocked("No handoff offered to this operator")
    folder = folder_for(local, key, offer["run_id"])
    local_checkpoint = folder/"E120.pth"
    if local_checkpoint.exists():
        raise Blocked("Use an empty receiving workspace for the immutable public checkpoint")
    hydrate_remote(SPECS[key], folder, offer["final_allowlist"])
    from .evaluation import load_model
    checkpoint, lock, _, public = locked_weight(SPECS[key], folder, offer, local)
    load_model(SPECS[key], lock["identity"], checkpoint, public=public, device="cpu")
    return registry.accept_handoff(key, owner, offer)

def write_snapshot(root, registry):
    head, rows = registry.snapshot(include_project=True, include_v3=True)
    project = rows.pop(EFFICIENCY_TASK)
    project_summary = {key: project[key] for key in ("id", "status", "owner", "phase", "measured")}
    project_summary["e120_ready"] = len(efficiency_inputs(rows))
    timestamp = now()
    put(root/"registry/snapshot.json", dict(commit=head, captured_at=timestamp,
        states={key:dict(row, stale=stale(row,timestamp)) for key,row in rows.items()},
        project_tasks={EFFICIENCY_TASK:project_summary}))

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
    from .spec import PAPER_LEGACY

    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="command", required=True)
    ids = ("run", "repair", "resume", "heartbeat", "release", "release-claim", "pause", "block", "retry",
           "handoff-offer", "handoff-accept", "preflight", "train", "final-eval",
           "efficiency", "diagnostics", "upload", "download", "repro-check", "verify", "sync", "finalize",
           "reproduce", "_train_worker")
    for command in (*ids, "claim", "run-next", "list", "collect", "report", "init-registry", "snapshot",
                    "snapshot-publish", "register-official-top3"):
        sub = commands.add_parser(command)
        sub.add_argument("--dry-run", action="store_true")
        if command in ids or command == "claim":
            sub.add_argument("--id", choices=tuple(key for key in SPECS if key in PAPER_LEGACY), required=command in ids)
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
        if command == "block":
            sub.add_argument("--reason", required=True)
        if command == "handoff-offer":
            sub.add_argument("--to", required=True)
    args = ap.parse_args(argv)
    if args.dry_run:
        print(json.dumps(dict(action=args.command, model=SPECS.get(getattr(args,"id",None))), ensure_ascii=False, indent=2))
        return 0
    local, command = local_settings(), args.command
    try:
        if command == "list":
            rows = Registry(target(local)[0]).snapshot(include_project=True)[1] if args.remote else {
                key: initial(spec) for key,spec in SPECS.items()}
            shared = rows.pop(EFFICIENCY_TASK, None)
            for key, row in rows.items():
                if key not in PAPER_LEGACY:
                    continue
                reason = readiness(SPECS[key], local)
                if not args.ready or (not reason and claimable(row, local.get("owner"))):
                    print(f"{key:10} {row['status']:10} {row['phase']:15} {reason or ''}")
            if shared:
                ready = len(efficiency_inputs(rows))
                if not args.ready or (shared["status"] == "TODO" and ready == len(EFFICIENCY_MODELS)):
                    print(f"{EFFICIENCY_TASK} {shared['status']} {shared['owner'] or '—'} "
                          f"E120 {ready}/{len(EFFICIENCY_MODELS)}")
        elif command in ("collect", "report"):
            from .results import collect
            collect()
        elif command == "snapshot":
            write_snapshot(ROOT, Registry(target(local)[0]))
        elif command == "snapshot-publish":
            from .results import publish_snapshot
            print(publish_snapshot(Registry(target(local)[0])))
        elif command == "init-registry":
            Registry(target(local)[0]).initialize()
        elif command == "register-official-top3":
            from .results import main_commit
            main = main_commit()
            official = process(ROOT, "show", f"{main}:registry/experiments/{OFFICIAL_TOP3}.json", check=False)
            if official.returncode or json.loads(official.stdout) != SPECS[OFFICIAL_TOP3]:
                raise Blocked("Merge the approved Top-3 specification before registering the task")
            print(json.dumps(Registry(target(local)[0]).register_top3(), ensure_ascii=False))
        elif command == "download":
            from .artifacts import download, locate_record
            spec = SPECS[args.id]
            print(download(locate_record(spec["dataset"], spec["model_id"])))
        elif command == "reproduce":
            reproduce(args)
        elif command == "retry":
            stopped()
            url, owner = target(local)
            row = Registry(url).snapshot()[1][args.id]
            if row["status"] == "RUNNING":
                session = Session(local, args.id)
                if session.row["phase"] not in ("blocked", "paused"):
                    raise Blocked("Owned retry requires a blocked or paused stage")
                session.update(phase="retry_pending", blocked_reason=None)
            else:
                Registry(url).retry(args.id, owner)
        elif command == "handoff-accept":
            accept_handoff(local, args.id)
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
            if session.row["phase"] in ("blocked", "paused") and command not in (
                "heartbeat", "release", "release-claim", "block", "pause", "handoff-offer"
            ):
                raise Blocked("Use retry before running stages of a blocked or paused task")
            if not session.row.get("run_id") and command in ("train", "preflight", "run", "repair"):
                reason = readiness(session.spec, local)
                if reason:
                    raise Blocked(reason)
                approval = approval_for(session.key)
                if command == "repair" and approval["disposition"] == "approved_new":
                    raise Blocked("Repair requires an existing run")
                original = approval.get("run_id") if approval["disposition"] == "verified_reuse" else None
                session.update(run_id=original or uuid4().hex, phase="preflight")
            if command == "_train_worker":
                if not args.smoke:
                    if (approval_for(session.key).get("disposition") != "approved_new"
                        or session.row.get("final_allowlist") or (session.directory/"E120.pth").exists()
                        or not session.row.get("training_head")
                        or session.row.get("training_machine") != machine_id()):
                        raise Blocked("Formal worker requires a pinned, locally owned new training run")
                from .train import execute
                from .console import emit
                execute(session.spec, local, session.directory, smoke=args.smoke,
                        heartbeat=lambda e,phase: heartbeat_fields(session, phase, e),
                        training_head=session.row.get("training_head"), run_id=session.row["run_id"], progress=emit)
            elif command in ("run", "repair"):
                run_pipeline(session, repair=command == "repair")
            elif command == "heartbeat":
                session.pulse(force=True)
            elif command in ("release", "release-claim", "pause", "block"):
                stopped(session)
                if command in ("release", "release-claim"):
                    phase = session.row["phase"] if session.row["phase"] in ("blocked", "paused") else "paused"
                    if not session.row.get("run_id") and session.row["phase"] == "archive_pending":
                        session.update(status="TODO", phase="archive_pending", owner=None, lease_id=None, last_owner=None)
                    else:
                        session.update(status="TODO", phase=phase, owner=None, lease_id=None, last_owner=session.owner)
                else:
                    session.update(phase="paused" if command == "pause" else "blocked",
                                   blocked_reason=None if command == "pause" else args.reason)
            elif command == "handoff-offer":
                handoff(session, args.to)
            elif command == "final-eval":
                import warnings
                from .evaluation_console import EvaluationConsole, quiet_known_warnings
                console = EvaluationConsole()
                console.message(f"{session.key} | 檢查 E120、評估鎖與資料切分")
                try:
                    with warnings.catch_warnings():
                        quiet_known_warnings()
                        run_stage(session, command)
                except KeyboardInterrupt:
                    console.message("已中止。可重跑同一指令，沿用已完成的評估成果。")
                    return 130
            else:
                run_stage(session, command)
        return 0
    except (Blocked, OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
