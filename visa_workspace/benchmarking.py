"""Transport canonical measurements independently of formal model leases."""
import json
import subprocess

from .registry import process
from .settings import Blocked
from .spec import ROOT, digest, put, read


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
    return f"refs/heads/benchmark/{spec['id']}/{lock['run_id']}"


def import_measurement(spec, folder, lock):
    from .results import efficiency_valid
    path = folder/"efficiency_canonical.json"
    existing = read(path, {})
    if existing:
        if not efficiency_valid(existing, lock, canonical=True):
            raise Blocked("Existing canonical benchmark evidence failed validation")
        return
    branch = evidence_branch(spec, lock)
    rev = process(ROOT, "ls-remote", "origin", branch).stdout.split()
    if not rev:
        return
    revision = rev[0]
    process(ROOT, "fetch", "--no-tags", "origin", revision)
    published = json.loads(process(ROOT, "show", f"{revision}:efficiency_canonical.json").stdout)
    if not efficiency_valid(published, lock, canonical=True):
        raise Blocked("Published canonical benchmark does not match the locked run and hardware")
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

def measurement_exists(spec, lock):
    return bool(process(ROOT, "ls-remote", "origin", evidence_branch(spec, lock)).stdout.strip())
