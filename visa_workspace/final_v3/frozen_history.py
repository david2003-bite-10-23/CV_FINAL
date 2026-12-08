"""Read-only F15 checkpoint byte comparison for both archived Frozen ViSA runs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import torch
from safetensors import safe_open

from ..artifacts import download
from ..settings import Blocked, inputs
from ..spec import ROOT, SPECS, put, sha


ARCHIVES = (
    ("5bb88eec64929e6e06fed16e4dec03d2e08c0ab0", "C-Z-PV8", "867ff53a0dc24c11926d2a793679628e"),
    ("8ab20edc539e8995f47949dbe46be1fe790a143c", "L-Z-PV8", "21ddc99fe387469497eece8975de6da3"),
)


def evidence(ref, directory, name):
    return json.loads(subprocess.check_output(["git", "show", f"{ref}:results/runs/{directory}/{name}"],
                                              cwd=ROOT, text=True, encoding="utf-8"))


def audit(ref, key, run, local, weight=None):
    directory = f"{key}/{run}"
    proof = evidence(ref, directory, "hf.json")
    manifest = evidence(ref, directory, "frozen_parameters.json")
    groups = evidence(ref, directory, "optimizer_groups.json")
    plain = evidence(ref, directory, "plain.json")
    _, teacher, _ = inputs(SPECS[key], local)
    teacher = torch.load(teacher, map_location="cpu", weights_only=True)
    path = weight or download(proof)
    if path.stat().st_size != proof["bytes"] or sha(path) != proof["sha256"]:
        raise Blocked("Frozen export bytes do not match the archived receipt")
    original = hashlib.sha256()
    mismatches, unavailable = [], []
    frozen = manifest["parameters"]
    mode = {"backbone.base.view_token_sky", "backbone.base.view_token_ground"}
    lr = {name: g["lr"] for g in groups for name in g["names"]}
    if set(frozen) & lr.keys() or any(lr.get(name) != .0016 for name in mode):
        raise Blocked("The historical optimizer violates encoder exclusion or View Token LR")
    with safe_open(path, framework="pt", device="cpu") as state:
        for name in sorted(frozen):
            if name.startswith("backbone.b1.0."):
                key_in_teacher = "blocks.11." + name.removeprefix("backbone.b1.0.")
            elif name.startswith("backbone.b1.1."):
                key_in_teacher = "norm." + name.removeprefix("backbone.b1.1.")
            else:
                key_in_teacher = name.removeprefix("backbone.base.")
            if name not in state.keys() or key_in_teacher not in teacher:
                unavailable.append(name)
                continue
            param = state.get_tensor(name)
            original.update(name.encode())
            original.update(param.contiguous().numpy().tobytes())
            if list(param.shape) != frozen[name] or not torch.equal(param, teacher[key_in_teacher]):
                mismatches.append(name)
        bn = {}
        for name in state.keys():
            if name.endswith(("running_mean", "running_var")):
                p = state.get_tensor(name)
                bn[name] = dict(finite=bool(p.isfinite().all()), min=float(p.min()), max=float(p.max()),
                                zeros=int((p == 0).sum()))
    return dict(status="BLOCKED_AUDIT", checkpoint_sha256=proof["checkpoint_sha"], export_sha256=proof["sha256"],
                training_code=proof["code_commit"], archive_commit=ref, run=run, frozen_tensors=len(frozen),
                published_frozen_hash=manifest["sha256"], computed_export_frozen_hash=original.hexdigest(),
                byte_equal=not mismatches and not unavailable and original.hexdigest() == manifest["sha256"],
                mismatches=mismatches, missing_keys=unavailable, bn_statistics=bn,
                original_plain={r["protocol"]: [r["rank1_pct"],r["map_pct"]] for r in plain},
                pending=("Exact historical evaluator replay, independent feature health, and controlled historical smoke"))


def main():
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--cargo-export", type=Path)
    parser.add_argument("--lagper-export", type=Path)
    args = parser.parse_args()
    local = yaml.safe_load(args.settings.read_text(encoding="utf-8"))
    out = ROOT/".local"/"v3-audit"/"frozen-history"
    results = {}
    for ref, key, run in ARCHIVES:
        try:
            results[key] = audit(ref, key, run, local, args.cargo_export if key.startswith("C-") else args.lagper_export)
            print(key, "encoder bytes match:", results[key]["byte_equal"], flush=True)
        except Exception as exc:
            results[key] = dict(status="BLOCKED_AUDIT", error=str(exc))
            print(key, "BLOCKED_AUDIT:", exc, flush=True)
        put(out/"checkpoint_load_audit.json", results)
    print(out/"checkpoint_load_audit.json")
    return int(any("error" in value for value in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
