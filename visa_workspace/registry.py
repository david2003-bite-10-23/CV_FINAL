"""Remote registry transactions using ordinary non-force Git updates."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4

from .settings import Blocked
from .spec import ARCHIVED_FROM_ACTIVE, CONCAT_SPECS, EFFICIENCY_MODELS, FORMAL_SPECS, JX747, LAGPER_PARTS, OFFICIAL_TOP3, PARTS, PV622, PV747, ROOT, SPECS, UNCLAIMABLE, V3_SPECS, digest, put, read

BRANCH = "refs/heads/registry-state"
EFFICIENCY_TASK = "PROJECT-EFFICIENCY"
TARGET_REPOSITORY = "https://github.com/david2003-bite-10-23/CV_FINAL"

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def stale(row, observed_at):
    heartbeat = row.get("heartbeat_at")
    if row.get("status") != "RUNNING" or not heartbeat:
        return False
    return datetime.fromisoformat(observed_at) - datetime.fromisoformat(heartbeat) >= timedelta(hours=24)

def initial(spec):
    return dict(id=spec["id"], model_id=spec["model_id"], status="TODO", phase="paused" if spec["id"] in UNCLAIMABLE else "archive_pending",
                priority=spec["priority"], owner=None, lease_id=None, run_id=None, heartbeat_at=None,
                current_epoch=None, target_epoch=120, blocked_reason=None,
                config_sha256=None, split_sha256=None, code_commit=None,
                completion_checks={key: None if key == "diagnostics_applicable" else False
                                   for key in spec["required_checks"]})

def initial_efficiency():
    return dict(id=EFFICIENCY_TASK, status="TODO", owner=None, lease_id=None,
                phase="awaiting_e120", heartbeat_at=None, measured=[])

def efficiency_inputs(records):
    """Only immutable E120s count. Model finalization can depend on this task."""
    locks = {}
    for key in sorted(EFFICIENCY_MODELS):
        spec = SPECS[key]
        row = records.get(key, {})
        lock = row.get("final_allowlist") or {}
        identity = lock.get("identity") or {}
        if (row.get("current_epoch") == spec["epochs"] == lock.get("epoch")
            and row.get("run_id") and lock.get("run_id") == row["run_id"]
            and lock.get("experiment_id") == identity.get("id") == key
            and identity.get("spec_sha") == digest(spec)
            and re.fullmatch(r"[0-9a-f]{64}", lock.get("weight_sha") or "")
            and lock.get("test_split_sha")):
            locks[key] = lock
    return locks

def process(directory, *args, check=True):
    result = subprocess.run(["git", *args], cwd=directory, capture_output=True, text=True, encoding="utf-8",
                            errors="replace")
    if check and result.returncode:
        raise Blocked(f"Git {args[0]} failed: {result.stderr.strip()}")
    return result

def target(local):
    url = local.get("github_target", "")
    owner = local.get("owner", "")
    if url.removesuffix(".git").lower() != TARGET_REPOSITORY.lower():
        raise Blocked(f"Configure the confirmed new GitHub target: {TARGET_REPOSITORY}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}", owner):
        raise Blocked("Configure your verified GitHub login")
    origin = process(ROOT, "remote", "get-url", "origin", check=False).stdout.strip()
    if origin.removesuffix(".git").lower() != url.removesuffix(".git").lower():
        raise Blocked("The workspace origin differs from the confirmed GitHub target")
    return url, owner

class Registry:
    def __init__(self, url, branch=BRANCH):
        self.url = url
        self.branch = branch

    def fetch(self, directory):
        process(directory, "fetch", "-q", "--depth=1", self.url, self.branch)
        process(directory, "checkout", "-q", "--detach", "FETCH_HEAD")

    def state(self, directory, key):
        return Path(directory) / "states" / f"{key}.json"

    def initialize(self):
        with TemporaryDirectory() as directory:
            process(directory, "init", "-q")
            if process(directory, "ls-remote", self.url, self.branch).stdout.strip():
                raise Blocked("Registry branch already exists")
            for key, spec in SPECS.items():
                put(self.state(directory, key), initial(spec))
            put(self.state(directory, EFFICIENCY_TASK), initial_efficiency())
            self.commit(directory, "Initialize v1.5 registry")
            process(directory, "push", self.url, f"HEAD:{self.branch}")

    def commit(self, directory, message):
        process(directory, "add", "--", "states")
        process(directory, "-c", "user.name=ViSA registry", "-c", "user.email=visa-registry@users.noreply.github.com",
                "commit", "-qm", message)

    def snapshot(self, include_project=False, include_v3=False):
        with TemporaryDirectory() as directory:
            process(directory, "init", "-q")
            self.fetch(directory)
            head = process(directory, "rev-parse", "HEAD").stdout.strip()
            records = {key: read(self.state(directory, key)) for key in SPECS}
            for key in (OFFICIAL_TOP3, PV622, JX747, PV747, PARTS, LAGPER_PARTS):
                if records[key] is None:
                    records[key] = dict(initial(SPECS[key]), registered=False)
            if any(value is None for value in records.values()):
                raise Blocked("Incomplete canonical registry")
            if include_project:
                records[EFFICIENCY_TASK] = read(self.state(directory, EFFICIENCY_TASK), initial_efficiency())
            if include_v3:
                records.update({key: row for key in FORMAL_SPECS if (row := read(self.state(directory, key))) is not None})
            return head, records

    def update(self, key, change, confirmed, create=False, require=None):
        # Cherry picking or retrying the old mutation would bypass the CAS predicate.
        for _ in range(4):
            with TemporaryDirectory() as directory:
                process(directory, "init", "-q")
                self.fetch(directory)
                path = self.state(directory, key)
                old = read(path)
                if old is None and not create:
                    raise Blocked(f"Unknown canonical task: {key}")
                if require:
                    require(directory)
                updated = change(old)
                if updated == old:
                    return old
                put(path, updated)
                self.commit(directory, f"Registry {key} {updated['status']}/{updated['phase']}")
                result = process(directory, "push", self.url, f"HEAD:{self.branch}", check=False)
                if result.returncode:
                    if any(word in result.stderr.lower() for word in ("non-fast-forward", "fetch first", "cannot lock ref")):
                        continue
                    raise Blocked(f"Registry push failed: {result.stderr.strip()}")
                self.fetch(directory)
                actual = read(path)
                if not confirmed(actual, updated):
                    raise Blocked("Remote state changed before confirmation")
                return actual
        raise Blocked("Registry contention persisted; refresh and retry")

    def register_top3(self):
        key = OFFICIAL_TOP3
        return self.update(key, lambda old: initial(SPECS[key]) if old is None else old,
                           lambda actual, proposal: actual is not None and actual["id"] == proposal["id"],
                           create=True)

    def register_efficiency(self):
        return self.update(EFFICIENCY_TASK, lambda old: old or initial_efficiency(),
                           lambda actual, _: actual and actual["id"] == EFFICIENCY_TASK, create=True)

    def claim_efficiency(self, owner, locks, profile_sha):
        def verify_inputs(directory):
            records = {key: read(self.state(directory, key), {}) for key in SPECS}
            if set(locks) != EFFICIENCY_MODELS or efficiency_inputs(records) != locks:
                raise Blocked("Every enabled model must have a matching E120 lock before claiming shared efficiency")
        def change(old):
            if old["status"] != "TODO":
                raise Blocked("Shared efficiency has already been claimed or finished")
            if old.get("locks", locks) != locks or old.get("profile_sha256", profile_sha) != profile_sha:
                raise Blocked("Resume shared efficiency with the original E120s on the same approved hardware")
            return dict(old, status="RUNNING", phase="efficiency", owner=owner, lease_id=uuid4().hex,
                        locks=locks, profile_sha256=profile_sha, heartbeat_at=now())
        return self.update(EFFICIENCY_TASK, change, lambda a,b: a["lease_id"] == b["lease_id"],
                           require=verify_inputs)

    def release_efficiency(self, owner, lease):
        def change(old):
            if old["status"] != "RUNNING" or old["owner"] != owner or old["lease_id"] != lease:
                raise Blocked("Shared efficiency lease no longer belongs to this operator")
            return dict(old, status="TODO", phase="paused", owner=None, lease_id=None, heartbeat_at=now())
        return self.update(EFFICIENCY_TASK, change, lambda a,b: a["status"] == b["status"] and not a["lease_id"])

    def efficiency_update(self, owner, lease, measured):
        def change(old):
            if old["status"] != "RUNNING" or old["owner"] != owner or old["lease_id"] != lease:
                raise Blocked("Shared efficiency lease no longer belongs to this operator")
            measured_keys = set(measured)
            if not set(old["measured"]) <= measured_keys <= set(old["locks"]):
                raise Blocked("Shared efficiency evidence cannot be removed or assigned to another model")
            done = measured_keys == set(old["locks"])
            return dict(old, measured=sorted(measured_keys), heartbeat_at=now(),
                        status="COMPLETED" if done else "RUNNING", phase="verified" if done else "efficiency",
                        lease_id=None if done else lease)
        return self.update(EFFICIENCY_TASK, change, lambda a,b: all(a[k] == b[k] for k in
                           ("status", "owner", "lease_id", "measured")))

    def claim(self, key, owner, approved_run=None, *, defer_run=False):
        self.require_claim_enabled(key)
        def change(old):
            if old["status"] != "TODO" or old.get("owner") is not None:
                raise Blocked(f"{key} is already {old['status']}")
            if old["phase"] in ("blocked", "paused") or old.get("handoff_to"):
                raise Blocked(f"{key} needs an explicit retry before claiming")
            if old.get("last_owner") not in (None, owner):
                raise Blocked("Use the recorded handoff to change operators")
            if approved_run and old["run_id"] not in (None, approved_run):
                raise Blocked("Approved legacy run conflicts with the registered run")
            run_id = old["run_id"] or approved_run
            if not run_id and not defer_run:
                run_id = uuid4().hex
            return dict(old, status="RUNNING", phase="preflight" if run_id else "archive_pending",
                        owner=owner, lease_id=uuid4().hex, run_id=run_id, heartbeat_at=now(), blocked_reason=None)
        return self.update(key, change, lambda a, b: a["lease_id"] == b["lease_id"] and a["owner"] == owner)

    def lease(self, key, owner, lease_id):
        row = (self.snapshot(include_v3=True) if key in FORMAL_SPECS else self.snapshot())[1][key]
        if row["status"] != "RUNNING" or row["owner"] != owner or row["lease_id"] != lease_id:
            raise Blocked("Remote lease no longer belongs to this operator")
        return row

    def owned_update(self, key, actor, token, **fields):
        def change(old):
            if old["status"] != "RUNNING" or old["owner"] != actor or old["lease_id"] != token:
                raise Blocked("Lease changed; state update rejected")
            status = fields.get("status", "RUNNING")
            if status not in ("RUNNING", "TODO", "COMPLETED"):
                raise Blocked("Invalid registry state transition")
            if status == "COMPLETED":
                checks = fields.get("completion_checks", {})
                spec = FORMAL_SPECS[key] if key in FORMAL_SPECS else SPECS[key]
                if set(checks) != set(spec["required_checks"]) or not all(v is True for v in checks.values()):
                    raise Blocked("Cannot complete an experiment with missing evidence")
            if old.get("final_allowlist") and "final_allowlist" in fields and fields["final_allowlist"] != old["final_allowlist"]:
                raise Blocked("The committed E120 evaluation allowlist is immutable")
            for field in ("run_id", "training_head", "training_machine"):
                if old.get(field) and field in fields and fields[field] != old[field]:
                    raise Blocked(f"The registered {field} is immutable")
            if status == "TODO" and (fields.get("owner") is not None or fields.get("lease_id") is not None):
                raise Blocked("Released states cannot retain an active lease")
            return dict(old, heartbeat_at=now(), **fields)
        return self.update(key, change, lambda a, b: all(a.get(k) == b.get(k) for k in
                           ("owner", "lease_id", "status", "phase", *fields)))

    @staticmethod
    def require_claim_enabled(key):
        if key in UNCLAIMABLE or key in ARCHIVED_FROM_ACTIVE:
            raise Blocked(f"{key} is disabled for new claims")
        if key in V3_SPECS:
            from .final_v3.gates import require_ready
            require_ready(V3_SPECS[key])
        if key in CONCAT_SPECS:
            from .final_1536.gates import require_ready
            require_ready(CONCAT_SPECS[key])

    def retry(self, key, owner):
        self.require_claim_enabled(key)
        def change(old):
            if old["status"] != "TODO" or old["phase"] not in ("blocked", "paused"):
                raise Blocked("Only released blocked or paused runs can be retried")
            if old.get("last_owner") != owner or old.get("handoff_to"):
                raise Blocked("Only the prior owner may retry a released run")
            return dict(old, phase="retry_pending", blocked_reason=None)
        return self.update(key, change, lambda a, b: a["phase"] == b["phase"] and a["run_id"] == b["run_id"])

    def accept_handoff(self, key, owner, offered):
        self.require_claim_enabled(key)
        def change(old):
            if old != offered or old["status"] != "TODO" or old.get("handoff_to") != owner:
                raise Blocked("Handoff offer changed or belongs to a different operator")
            if not old.get("final_allowlist"):
                raise Blocked("Handoff needs a committed E120 evaluation lock")
            return dict(old, status="RUNNING", phase="verifying", owner=owner, lease_id=uuid4().hex,
                        heartbeat_at=now(), handoff_to=None)
        return self.update(key, change, lambda a, b: a["owner"] == owner and a["lease_id"] == b["lease_id"])
