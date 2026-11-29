"""Run provenance, portable source identity, and conservative legacy import."""
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from uuid import uuid4

from .registry import process
from .settings import Blocked
from .spec import ROOT, digest, read, sha

SOURCE_PATHS = ("fastreid", "configs", "protocols", "visa_workspace", "scripts",
                "registry/research_lock.json", "requirements-lock.txt",
                "requirements-windows.txt", "requirements-workspace.txt", "tools/convert_personvit.py")
PRESENTATION_PATHS = {"visa_workspace/console.py", "visa_workspace/train.py",
                      "visa_workspace/workspace.py", "visa_workspace/run_identity.py",
                      "visa_workspace/render.py"}


def source_tree(revision, root=ROOT):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise Blocked("Training requires a full Git commit SHA")
    return digest(process(root, "ls-tree", revision, "--", *SOURCE_PATHS).stdout)


def training_revision(folder, head, root=ROOT, expected=None):
    saved = read(folder / "identity.json", {})
    pinned = saved.get("code_sha", expected or head)
    if expected and expected != pinned:
        raise Blocked("Local and registered training revisions differ")
    tree = source_tree(head, root)
    pinned_tree = source_tree(pinned, root)
    compatible = tree == pinned_tree
    if not compatible:
        approved = read(root/"registry/training_console_compat.json", {}).get(pinned, [])
        if tree in approved:
            changes = process(root, "diff", "--name-only", "--no-renames", pinned, head,
                              "--", *SOURCE_PATHS).stdout.splitlines()
            compatible = bool(changes) and set(changes) <= PRESENTATION_PATHS
    if not compatible or saved.get("training_tree", pinned_tree) != pinned_tree:
        raise Blocked(f"Training sources changed; resume with the original training snapshot {pinned}")
    return pinned, pinned_tree


def machine_id():
    marker = ROOT / ".local/machine-id.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    try:
        with marker.open("x", encoding="utf-8") as stream:
            import json
            json.dump(uuid4().hex, stream)
    except FileExistsError:
        pass
    key = read(marker)
    if not re.fullmatch(r"[0-9a-f]{32}", key or ""):
        raise Blocked("Local training machine identity is unreadable")
    return key


def import_verified_run(spec, run_id, approval, local, destination):
    from .evaluation import checkpoint_proof
    from .results import FILES

    location = local.get("reuse_runs", {}).get(spec["id"])
    if not location or approval.get("run_id") != run_id:
        raise Blocked("Approved reuse needs its original run ID and a local reuse_runs path")
    location = dict(path=location) if isinstance(location, str) else location
    source = Path(location["path"]).resolve()
    checkpoint_name = location.get("checkpoint", "E120.pth")
    proof_name = location.get("manifest", "E120.manifest.json")
    if not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]+", name) for name in (checkpoint_name, proof_name)):
        raise Blocked("Legacy checkpoint and manifest must be filenames inside the original run")
    checkpoint, lock, _ = checkpoint_proof(source, spec, run_id, checkpoint_name, proof_name)
    if approval.get("checkpoint_sha") != lock["weight_sha"]:
        raise Blocked("Existing checkpoint differs from the approved reuse hash")
    bundle = read(source/"artifact_manifest.json", {})
    if (bundle.get("lock", {}).get("run_id") != run_id
            or bundle.get("lock", {}).get("weight_sha") != lock["weight_sha"]
            or bundle.get("lock", {}).get("identity") != lock["identity"]):
        raise Blocked("Existing run lacks a matching provenance manifest")
    keys = ("identity.json", "train_manifest.json", proof_name, "resolved.yaml", "provenance.json")
    if spec["frozen"]:
        keys += ("frozen_parameters.json",)
    if any(key not in bundle.get("sha256", {}) for key in keys):
        raise Blocked("Reuse needs a SHA256 manifest covering the original training evidence")
    files = {}
    for name in set(keys) | set(FILES):
        path = source / name
        if path.is_file() and name in bundle["sha256"]:
            if sha(path) != bundle["sha256"][name]:
                raise Blocked(f"Existing run artifact checksum differs: {name}")
            files[name] = path
    if not set(keys) <= files.keys():
        raise Blocked("Approved legacy training evidence is missing")
    if (digest(files["resolved.yaml"].read_text(encoding="utf-8")) != lock["identity"]["resolved_config_sha"]
        or read(files["provenance.json"], {}).get("identity") != lock["identity"]):
        raise Blocked("Imported resolved configuration or provenance differs from the original run")
    files["E120.manifest.json"] = files.pop(proof_name)
    destination.mkdir(parents=True, exist_ok=True)
    for name, path in {**files, "E120.pth": checkpoint}.items():
        copy_verified(path, destination / name)
    checkpoint_proof(destination, spec, run_id)


def copy_verified(source, destination):
    if destination.exists():
        if sha(destination) != sha(source):
            raise Blocked(f"Refusing to overwrite different evidence: {destination.name}")
        return
    import os
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        pending = Path(stream.name)
        with source.open("rb") as incoming:
            shutil.copyfileobj(incoming, stream)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        if sha(pending) != sha(source):
            raise Blocked(f"Copied artifact checksum differs: {destination.name}")
        # An exclusive hard link prevents overwriting another operator's local evidence.
        destination.hardlink_to(pending)
    finally:
        pending.unlink()


def git_blob(path, ref):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT)
