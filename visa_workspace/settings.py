"""Read the operator's private environment and validate local readiness."""
from pathlib import Path
from functools import lru_cache
import hashlib
import re

from .spec import ROOT, read, sha

def research_lock():
    return read(ROOT/"registry/research_lock.json")

class Blocked(RuntimeError):
    """A prerequisite is absent or has not been verified."""

def local_settings():
    import yaml
    path = ROOT / "local.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}

def checked_source(item):
    path = Path(item.get("path", ""))
    expected = item.get("sha256", "")
    if not path.is_file() or not re.fullmatch(r"[0-9a-f]{64}", expected) or sha(path) != expected:
        raise Blocked(f"Missing or mismatched input: {path.name or 'unconfigured'}")
    return path.resolve()

def dataset_inputs(spec, local):
    dataset = local.get("datasets", {}).get(spec["dataset"], {})
    root = Path(dataset.get("root", ""))
    if not dataset.get("root") or not root.is_dir():
        if spec["dataset"] == "LAGPeR":
            raise Blocked("Download LAGPeR manually from Moodle, extract it locally, and set datasets.LAGPeR.root in local.yaml")
        raise Blocked(f"{spec['dataset']} dataset root is not configured")
    evidence = research_lock()["datasets"][spec["dataset"]]
    if any(evidence[key] != spec[key] for key in ("batch", "instances")) or (
        spec["steps_per_epoch"] and evidence["steps_per_epoch"] != spec["steps_per_epoch"]
    ):
        raise Blocked("Dataset baseline differs from the central research lock")
    return root.resolve(), evidence["steps_per_epoch"]

@lru_cache(maxsize=8)
def tensor_sha(path, file_sha):
    import torch
    weights = torch.load(path, map_location="cpu", weights_only=True)
    weights = weights.get("model", weights)
    digest = hashlib.sha256()
    for name, tensor in sorted(weights.items()):
        digest.update(f"{name}\0{tensor.dtype}\0{tuple(tensor.shape)}\0".encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()

def inputs(spec, local):
    root, steps = dataset_inputs(spec, local)
    locked = research_lock()["initialization"][spec["initialization"]]
    source = local.get("initialization", {}).get(spec["initialization"], {})
    original = source.get("original", {}) if spec["initialization"] == "E240" else source
    checked_source(dict(original, sha256=locked["sha256"]))
    if spec["initialization"] == "E240":
        source = source.get(spec["dataset"], {})
        locked = locked[spec["dataset"]]
    weight = checked_source(source)
    if tensor_sha(weight, source["sha256"]) != locked["tensor_sha256"]:
        raise Blocked("Initialization tensors differ from the central research lock")
    return root, weight, steps
