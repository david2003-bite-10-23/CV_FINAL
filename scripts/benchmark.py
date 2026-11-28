"""Inspect canonical benchmark gaps or measure all 16 verified E120s on one GPU."""
import argparse
from pathlib import Path
from statistics import mean, median, stdev
import sys
from uuid import uuid4

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visa_workspace.artifacts import benchmark
from visa_workspace.settings import Blocked, local_settings
from visa_workspace.spec import ROOT, SPECS, put, read
from visa_workspace.workspace import Session, official_weight

def run():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--missing",action="store_true")
    mode.add_argument("--run",action="store_true")
    args=parser.parse_args()
    records=read(ROOT/"registry/snapshot.json",{}).get("states",{})
    if args.missing:
        for key in SPECS:
            if not records.get(key,{}).get("completion_checks",{}).get("efficiency_canonical"):
                print(key)
        return 0
    local=local_settings()
    sessions={key:Session(local,key) for key in SPECS}
    weights={key:official_weight(s) for key,s in sessions.items()}
    token=uuid4().hex
    combined={}
    for index, sweep in enumerate((list(SPECS),list(reversed(SPECS))),1):
        for position,key in enumerate(sweep):
            session=sessions[key]
            session.confirm()
            weight, lock, _, public=weights[key]
            result=benchmark(SPECS[key],session.directory,weight,lock,session=token,order=[index,position],public=public)
            session.pulse(force=True,phase="efficiency")
            combined.setdefault(key,[]).append(result)
            put(ROOT/".local/benchmarks"/token/f"{key}.json",combined[key])
    for key,(first,second) in combined.items():
        if first["hardware"] != second["hardware"]:
            raise Blocked("Canonical benchmark hardware changed between sweeps")
        output=dict(first,canonical=True,reversed_order=True,repeats=2,orders=[first["order"],second["order"]])
        for view, row in output["view"].items():
            values=row["samples_ms"]+second["view"][view]["samples_ms"]
            row.update(samples_ms=values,latency_median_ms=median(values),latency_mean_ms=mean(values),
                       latency_stdev_ms=stdev(values),latency_p95_ms=sorted(values)[int(.95*(len(values)-1))])
        put(sessions[key].directory/"efficiency_canonical.json",output)
    return 0

if __name__=="__main__":
    try:
        raise SystemExit(run())
    except (Blocked, OSError, RuntimeError) as exc:
        print(f"BLOCKED: {exc}",file=sys.stderr)
        raise SystemExit(2)
