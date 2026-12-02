"""Claim and measure the shared efficiency task after all formal E120s are available."""
import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visa_workspace.artifacts import benchmark
from visa_workspace.benchmarking import (conditions, hardware_lock, hardware_profile, import_measurement,
                                         published_measurement, publish_measurement)
from visa_workspace.registry import EFFICIENCY_TASK, Registry, efficiency_inputs, process, target
from visa_workspace.settings import Blocked, local_settings
from visa_workspace.spec import EFFICIENCY_MODELS, ROOT, SPECS, digest, put, read
from visa_workspace.workspace import folder_for, locked_weight


def cli(registry, owner, local, args):
    if args.register:
        from visa_workspace.results import main_commit
        rev = main_commit()
        spec_file = "registry/project_checks/shared_efficiency.json"
        merged = process(ROOT, "show", f"{rev}:{spec_file}", check=False)
        if merged.returncode or json.loads(merged.stdout) != read(ROOT/spec_file):
            raise Blocked("Merge the shared efficiency workflow before registering it")
        print(json.dumps(registry.register_efficiency()))
        return 0

    _, records = registry.snapshot(include_project=True)
    task = records.pop(EFFICIENCY_TASK)
    locks = efficiency_inputs(records)
    if args.status:
        print(json.dumps(dict(id=EFFICIENCY_TASK, status=task["status"], owner=task["owner"],
                              measured=len(task["measured"]), total=len(EFFICIENCY_MODELS),
                              missing_e120=sorted(EFFICIENCY_MODELS-locks.keys())), indent=2))
        return 0
    if args.missing:
        for key in sorted(EFFICIENCY_MODELS-set(task["measured"])):
            print(key)
        return 0
    if args.claim and set(locks) != EFFICIENCY_MODELS:
        missing = ", ".join(sorted(EFFICIENCY_MODELS-locks.keys()))
        raise Blocked(f"Shared efficiency waits for locked E120s: {missing}")

    profile = hardware_profile()
    profile_sha = digest(profile)
    if profile != hardware_lock() or profile["hardware"]["gpu"] == "CPU":
        raise Blocked("Shared efficiency requires the centrally approved GPU profile")
    if args.claim:
        if task["status"] != "TODO":
            raise Blocked("Shared efficiency has already been claimed or finished")
    elif (task["status"] != "RUNNING" or task["owner"] != owner
          or task.get("profile_sha256") != profile_sha or task.get("locks") != locks):
        raise Blocked("Confirm the shared efficiency lease and original E120s on the approved computer")

    from visa_workspace.train import device_writer
    if args.release:
        with device_writer():
            registry.release_efficiency(owner, task["lease_id"])
        return 0

    folders = {key: folder_for(local, key, records[key]["run_id"]) for key in sorted(locks)}
    weights = {key: locked_weight(SPECS[key], folders[key], records[key], local, verify_train_split=False,
                                  verify_evaluator=False)
               for key in sorted(locks)}
    if args.claim:
        row = registry.claim_efficiency(owner, locks, profile_sha)
        print(json.dumps(dict(id=EFFICIENCY_TASK, owner=row["owner"], status=row["status"])))
        return 0

    def confirm():
        row = registry.snapshot(include_project=True)[1][EFFICIENCY_TASK]
        if row["status"] != "RUNNING" or row["lease_id"] != task["lease_id"] or row["owner"] != owner:
            raise Blocked("Shared efficiency lease was lost")

    with device_writer():
        measure(weights, folders, profile, registry, owner, task, confirm)
    return 0


def measure(weights, folders, profile, registry, owner, task, confirm):
    measured = set()
    from visa_workspace.results import efficiency_valid
    for key, (_, lock, _, _) in weights.items():
        if published_measurement(SPECS[key], lock):
            measured.add(key)
        else:
            existing = read(folders[key]/"efficiency_canonical.json", {})
            if efficiency_valid(existing, lock, canonical=True):
                confirm()
                publish_measurement(SPECS[key], lock, existing)
                if published_measurement(SPECS[key], lock):
                    measured.add(key)
    if not set(task["measured"]) <= measured:
        raise Blocked("Previously recorded shared efficiency evidence is missing")
    lease = task["lease_id"]
    registry.efficiency_update(owner, lease, measured)
    keys = sorted(set(weights)-measured)
    if not keys:
        return

    token = uuid4().hex
    combined = {}
    for index, sweep in enumerate((keys, list(reversed(keys))), 1):
        for position, key in enumerate(sweep):
            confirm()
            weight, lock, _, public = weights[key]
            before = conditions()
            result = benchmark(SPECS[key], folders[key], weight, lock, session=token,
                               order=[index, position], public=public, lock_device=False)
            result["conditions_before_after"] = [before, conditions()]
            combined.setdefault(key, []).append(result)
            put(ROOT/".local/benchmarks"/token/f"{key}.json", combined[key])
    for key, (first, second) in combined.items():
        confirm()
        if first["hardware"] != second["hardware"] or hardware_profile() != profile:
            raise Blocked("Shared benchmark hardware changed between sweeps")
        output = dict(first, canonical=True, reversed_order=True, repeats=2, orders=[first["order"], second["order"]],
                      hardware=profile["hardware"], scope=keys, profile_sha256=digest(profile),
                      conditions=[first["conditions_before_after"], second["conditions_before_after"]],
                      project_task=EFFICIENCY_TASK)
        for view, row in output["view"].items():
            values = row["samples_ms"]+second["view"][view]["samples_ms"]
            row.update(samples_ms=values, latency_median_ms=median(values), latency_mean_ms=mean(values),
                       latency_stdev_ms=stdev(values), latency_p95_ms=sorted(values)[int(.95*(len(values)-1))])
        put(ROOT/".local/benchmarks"/token/f"{key}.final.json", output)
        lock = weights[key][1]
        publish_measurement(SPECS[key], lock, output)
        if not published_measurement(SPECS[key], lock):
            raise Blocked(f"Shared measurement was not readable after publishing: {key}")
        import_measurement(SPECS[key], folders[key], lock)
        measured.add(key)
        registry.efficiency_update(owner, lease, measured)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--missing", action="store_true")
    mode.add_argument("--claim", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--release", action="store_true")
    mode.add_argument("--hardware-profile", action="store_true")
    args = parser.parse_args(argv)
    if args.hardware_profile:
        print(json.dumps(hardware_profile(), indent=2))
        return 0
    local = local_settings()
    remote, owner = target(local)
    return cli(Registry(remote), owner, local, args)


if __name__ == "__main__":
    try:
        raise SystemExit(run())
    except (Blocked, OSError, RuntimeError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        raise SystemExit(2)
