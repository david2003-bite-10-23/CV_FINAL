"""Publish an owned v3 E120: anonymous HF weight upload, then the legacy results PR.

Kept outside operator.py, whose bytes are part of the v3 evaluation identity.
"""
import argparse
from pathlib import Path
import sys

from ..registry import Registry, target
from ..settings import Blocked
from ..spec import FORMAL_SPECS, V3_SPECS, read
from ..workspace import Session, folder_for


class V3Session(Session):
    """Legacy publication session bound to an owned v3 lease."""

    def __init__(self, local, key):
        url, self.owner = target(local)
        self.registry = Registry(url)
        self.local, self.key, self.spec = local, key, FORMAL_SPECS[key]
        self.row = self.registry.snapshot(include_v3=True)[1].get(key, {})
        if self.row.get("status") != "RUNNING" or self.row.get("owner") != self.owner or not self.row.get("lease_id"):
            raise Blocked("An owned v3 lease is required")
        if self.row.get("phase") in ("blocked", "paused"):
            raise Blocked("Resume the owned lease before publishing")
        self.token = self.row["lease_id"]
        self.next_pulse = 0

    @property
    def directory(self):
        return folder_for(self.local, self.key, self.row["run_id"])


def upload(session):
    from ..artifacts import upload as hf_upload
    from ..workspace import official_weight
    if not read(session.directory/"plain.json"):
        raise Blocked("Run Plain before publishing the E120 weight")
    # Like sync and verify: the weight bytes, not the evaluator files, identify what is published.
    # operator.evaluation_identity() hashes runtime.py, so an unrelated later edit (e.g. #59) changes it.
    checkpoint, lock, _, public = official_weight(session, verify_evaluator=False)
    if public:
        return
    if session.row.get("final_allowlist") != lock:
        raise Blocked("Publish only an E120 that matches the committed final evaluation lock")
    session.update(phase="uploading")
    hf_upload(session.spec, session.local, session.directory, checkpoint, lock, session.pulse)


def sync(session):
    from ..results import sync_run
    if not (session.directory/"hf.json").is_file():
        raise Blocked("Upload the E120 weight before syncing results")
    sync_run(session)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("upload", "sync"))
    parser.add_argument("--id", choices=V3_SPECS, required=True)
    parser.add_argument("--settings", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        from .gates import require_ready
        import yaml
        require_ready(V3_SPECS[args.id])
        local = yaml.safe_load(args.settings.read_text(encoding="utf-8"))
        session = V3Session(local, args.id)
        (upload if args.stage == "upload" else sync)(session)
        return 0
    except (Blocked, RuntimeError, ValueError, OSError) as exc:
        print(f"BLOCKED | {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
