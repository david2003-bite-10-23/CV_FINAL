"""Run the locked paper training locally from E0 or its own verified rolling checkpoint."""
import argparse
import json
import sys
from pathlib import Path

import yaml

from .settings import Blocked, inputs
from .spec import PAPER_SPECS, ROOT, digest, sha


def source_fingerprint(root):
    from .run_identity import SOURCE_PATHS
    files = set()
    for rel in (*SOURCE_PATHS, "registry/v3/tasks.json", "registry/experiments"):
        path = root/rel
        if path.is_file():
            files.add(path)
        elif path.is_dir():
            files.update(p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                         and p.suffix not in (".pyc", ".pyo"))
        else:
            raise Blocked(f"Missing submission runtime: {rel}")
    return digest({p.relative_to(root).as_posix(): sha(p) for p in sorted(files)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", choices=sorted(PAPER_SPECS), required=True)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true", help="Check train-only setup and source fingerprint")
    parser.add_argument("--resume", action="store_true", help="Continue the same local run")
    args = parser.parse_args(argv)
    try:
        spec = PAPER_SPECS[args.id]
        local = yaml.safe_load(args.settings.read_text(encoding="utf-8"))
        root, _, steps = inputs(spec, local)
        identity = source_fingerprint(ROOT)
        print(f"{args.id} | train budget {steps} steps/epoch | source SHA256 {identity}", flush=True)
        if args.preflight:
            from .datasets import train_manifest

            manifest = train_manifest(spec, root, steps)
            print(f"Official train: {manifest['images']:,} images, {manifest['identities']:,} identities, "
                  f"split SHA256 {manifest['sha256']}")
            return 0
        folder = ROOT/".local"/"submission-training"/args.id
        if (folder/"identity.json").exists() != args.resume:
            raise Blocked("Use --resume only when a local submission run already exists")
        from .console import PREFIX, TrainingConsole, timestamp
        from .train import execute

        console = TrainingConsole()

        def progress(kind, **fields):
            console.handle(PREFIX + json.dumps(dict(kind=kind, timestamp=timestamp(), **fields)))

        try:
            execute(spec, local, folder, progress=progress, local_source=identity)
        finally:
            console.finish()
        return 0
    except (Blocked, RuntimeError, ValueError, OSError) as exc:
        print(f"BLOCKED | {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
