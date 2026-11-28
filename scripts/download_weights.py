"""Download and verify public E120 weights without write credentials."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visa_workspace.artifacts import WEIGHTS, download, locate_record
from visa_workspace.settings import Blocked
from visa_workspace.spec import PROTOCOLS, read

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PROTOCOLS)
    parser.add_argument("--model")
    parser.add_argument("--all",action="store_true")
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    if (args.all and (args.dataset or args.model)) or (not args.all and not (args.dataset and args.model)):
        parser.error("use --all or --dataset and --model")
    records=read(WEIGHTS,[]) if args.all else [locate_record(args.dataset,args.model)]
    if not records:
        raise Blocked("No verified public weights have been published")
    for record in records:
        print(f"{record['repo_id']}@{record['revision']} {record['path']}" if args.dry_run else download(record))
    return 0

if __name__=="__main__":
    try:
        raise SystemExit(main())
    except (Blocked, OSError, ValueError) as exc:
        print(f"BLOCKED: {exc}",file=sys.stderr)
        raise SystemExit(2)
