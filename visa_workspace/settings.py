"""Read the operator's private environment and validate local readiness."""
from pathlib import Path
import re

from .spec import ROOT, sha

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

def inputs(spec, local):
    dataset = local.get("datasets", {}).get(spec["dataset"], {})
    root = Path(dataset.get("root", ""))
    if not dataset.get("root") or not root.is_dir():
        if spec["dataset"] == "LAGPeR":
            raise Blocked("Download LAGPeR manually from Moodle, extract it locally, and set datasets.LAGPeR.root in local.yaml")
        raise Blocked(f"{spec['dataset']} dataset root is not configured")
    evidence = dataset.get("baseline_evidence", {})
    if (not evidence.get("steps_per_epoch") or evidence.get("batch") != spec["batch"]
            or evidence.get("instances") != spec["instances"]):
        raise Blocked("Missing verified dataset baseline evidence")
    checked_source(evidence)
    if spec["steps_per_epoch"] and evidence["steps_per_epoch"] != spec["steps_per_epoch"]:
        raise Blocked("Local baseline steps differ from v1.5")
    source = local.get("initialization", {}).get(spec["initialization"], {})
    if spec["initialization"] == "E240":
        checked_source(source.get("original", {}))
        source = source.get(spec["dataset"], {})
    weight = checked_source(source)
    return root.resolve(), weight, evidence["steps_per_epoch"]
