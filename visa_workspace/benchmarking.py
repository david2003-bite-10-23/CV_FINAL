"""Transport canonical measurements independently of formal model leases."""
import json
import subprocess

from .registry import process
from .settings import Blocked
from .spec import ROOT, digest, put, read

BENCHMARK_WORKERS = 0

def benchmark_workers_valid(row):
    workers = row.get("num_workers")
    if "num_workers" not in row and not row.get("project_task"):
        # Legacy workspace measurements also constructed their inputs in the main process.
        return True
    return type(workers) is int and workers == BENCHMARK_WORKERS

def hardware_lock():
    return read(ROOT/"registry/benchmark_hardware.json")

def conditions():
    try:
        query = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,pstate,clocks.current.graphics,"
            "clocks.current.memory,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True)
        return [line.strip().split(", ") for line in query.stdout.splitlines()]
    except (OSError, subprocess.SubprocessError):
        return []

def hardware_profile():
    from .evaluation import device_info
    from .run_identity import machine_id
    hardware = device_info()
    telemetry = conditions()
    if telemetry:
        hardware["nvidia_driver_versions"] = [row[0] for row in telemetry]
    return dict(machine=machine_id(), hardware=hardware)


def evidence_branch(spec, lock):
    profile = hardware_lock()
    if not profile:
        raise Blocked("Shared benchmark hardware has not been approved")
    return f"refs/heads/benchmark/shared/{digest(profile)}/{spec['id']}/{lock['run_id']}"

def published_measurement(spec, lock):
    from .results import efficiency_valid, remote_bundle
    if not hardware_lock():
        return None
    legacy = f"refs/heads/benchmark/{spec['id']}/{lock['run_id']}"
    for branch in (evidence_branch(spec, lock), legacy):
        rev = process(ROOT, "ls-remote", "origin", branch).stdout.split()
        if rev:
            revision = rev[0]
            process(ROOT, "fetch", "--no-tags", "origin", revision)
            row = json.loads(process(ROOT, "show", f"{revision}:efficiency_canonical.json").stdout)
            if efficiency_valid(row, lock, canonical=True):
                return row
            if branch != legacy:
                raise Blocked("Published shared evidence failed identity or hardware verification")
    raw = remote_bundle(spec, lock).get("efficiency_canonical.json")
    if raw:
        row = json.loads(raw)
        if efficiency_valid(row, lock, canonical=True):
            return row
    return None

def import_measurement(spec, folder, lock):
    from .results import efficiency_valid
    path = folder/"efficiency_canonical.json"
    existing = read(path, {})
    if existing and efficiency_valid(existing, lock, canonical=True):
        return
    published = published_measurement(spec, lock)
    if not published:
        return
    if existing:
        put(folder/"efficiency_history"/f"{digest(existing)}.json", existing)
    put(path, published)


def publish_measurement(spec, lock, result):
    from tempfile import TemporaryDirectory
    from .results import efficiency_valid
    if not efficiency_valid(result, lock, canonical=True):
        raise Blocked("Measured canonical benchmark failed validation")
    branch = evidence_branch(spec, lock)
    with TemporaryDirectory() as tmp:
        from pathlib import Path
        root = Path(tmp)
        process(root, "init", "-q")
        put(root/"efficiency_canonical.json", result)
        process(root, "add", "efficiency_canonical.json")
        process(root, "-c", "user.name=ViSA benchmark", "-c",
                "user.email=visa-benchmark@users.noreply.github.com", "commit", "-qm",
                f"Canonical benchmark {spec['id']} {digest(result)[:12]}")
        remote = process(ROOT, "remote", "get-url", "origin").stdout.strip()
        process(root, "push", remote, f"HEAD:{branch}")
