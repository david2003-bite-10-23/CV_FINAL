"""Measure selected locked E120 artifacts on the designated shared GPU."""
import argparse
from pathlib import Path
from statistics import mean, median, stdev
import sys
from uuid import uuid4

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visa_workspace.artifacts import benchmark
from visa_workspace.settings import Blocked, local_settings
from visa_workspace.spec import ROOT, SPECS, digest, put, read
from visa_workspace.registry import Registry, target
from visa_workspace.workspace import folder_for, locked_weight
from visa_workspace.benchmarking import (conditions, hardware_lock, hardware_profile, import_measurement,
                                         measurement_exists, publish_measurement)

def run():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--missing",action="store_true")
    mode.add_argument("--run",action="store_true")
    mode.add_argument("--hardware-profile",action="store_true")
    parser.add_argument("--id", action="append", choices=SPECS)
    args=parser.parse_args()
    records=read(ROOT/"registry/snapshot.json",{}).get("states",{})
    if args.missing:
        for key in SPECS:
            if not records.get(key,{}).get("completion_checks",{}).get("efficiency_canonical"):
                print(key)
        return 0
    import json
    profile = hardware_profile()
    if args.hardware_profile:
        print(json.dumps(profile, indent=2))
        return 0
    if profile != hardware_lock() or profile["hardware"]["gpu"] == "CPU":
        raise Blocked("Canonical measurement requires the centrally approved GPU profile")
    local=local_settings()
    records=Registry(target(local)[0]).snapshot()[1]
    keys=sorted(set(args.id or [key for key,row in records.items() if row.get("final_allowlist")
                                 and not row.get("completion_checks", {}).get("efficiency_canonical")]))
    if not keys or any(not records[key].get("final_allowlist") for key in keys):
        raise Blocked("Select at least one model with an immutable evaluation lock")
    folders={key:folder_for(local,key,records[key]["run_id"]) for key in keys}
    pending = []
    for key in keys:
        lock=records[key]["final_allowlist"]
        if measurement_exists(SPECS[key], lock):
            import_measurement(SPECS[key], folders[key], lock)
        else:
            pending.append(key)
    if not pending:
        return 0
    keys=pending
    weights={key:locked_weight(SPECS[key],folders[key],records[key],local,verify_train_split=False) for key in keys}
    token=uuid4().hex
    combined={}
    for index, sweep in enumerate((keys,list(reversed(keys))),1):
        for position,key in enumerate(sweep):
            weight, lock, _, public=weights[key]
            before = conditions()
            result=benchmark(SPECS[key],folders[key],weight,lock,session=token,order=[index,position],public=public)
            result["conditions_before_after"] = [before, conditions()]
            combined.setdefault(key,[]).append(result)
            put(ROOT/".local/benchmarks"/token/f"{key}.json",combined[key])
    for key,(first,second) in combined.items():
        if first["hardware"] != second["hardware"]:
            raise Blocked("Canonical benchmark hardware changed between sweeps")
        output=dict(first,canonical=True,reversed_order=True,repeats=2,orders=[first["order"],second["order"]],
                    hardware=profile["hardware"],scope=keys,profile_sha256=digest(profile),
                    conditions=[first["conditions_before_after"],second["conditions_before_after"]])
        for view, row in output["view"].items():
            values=row["samples_ms"]+second["view"][view]["samples_ms"]
            row.update(samples_ms=values,latency_median_ms=median(values),latency_mean_ms=mean(values),
                       latency_stdev_ms=stdev(values),latency_p95_ms=sorted(values)[int(.95*(len(values)-1))])
        put(ROOT/".local/benchmarks"/token/f"{key}.final.json",output)
        publish_measurement(SPECS[key],weights[key][1],output)
    return 0

if __name__=="__main__":
    try:
        raise SystemExit(run())
    except (Blocked, OSError, RuntimeError) as exc:
        print(f"BLOCKED: {exc}",file=sys.stderr)
        raise SystemExit(2)
