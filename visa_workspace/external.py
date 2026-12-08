"""Import an E120 trained outside this workspace (inventory disposition ``verified_external``).

The run keeps its true origin: identity.code_sha names the external repository and commit, the
original config is stored verbatim as resolved.yaml, and provenance.json lists every difference
from the locked spec. Nothing here claims the run was produced by this workspace's trainer.
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch
import yaml

from .registry import now
from .settings import Blocked, dataset_inputs, inputs, research_lock
from .spec import digest, put, read, sha

EVIDENCE = ("config.yaml", "metrics.json", "train.stdout.log", "train.stderr.log", "last_checkpoint",
            "source_changes.patch", "source_status.txt", "source_commit.txt", "source_manifest.json",
            "run_manifest.json", "pretrain_sha256.txt", "evaluation_results.json")
# Paths and devices of the original machine; the initialization file is verified by hash instead.
IGNORED = ("OUTPUT_DIR", "MODEL.DEVICE", "MODEL.BACKBONE.PRETRAIN", "MODEL.BACKBONE.PRETRAIN_PATH")

# Runs inside the external repository so its own fastreid rebuilds the optimizer groups.
OPTIMIZER_PROBE = r'''
import json, sys, torch
sys.path.insert(0, ".")
from fastreid.config import get_cfg
from fastreid.engine import DefaultTrainer
from fastreid.solver.build import get_default_optimizer_params
run, ckpt = sys.argv[1], sys.argv[2]
cfg = get_cfg(); cfg.merge_from_file(run + "/config.yaml")
cfg.defrost(); cfg.MODEL.BACKBONE.PRETRAIN = False; cfg.MODEL.DEVICE = "cpu"; cfg.freeze()
model = DefaultTrainer.build_model(cfg)
names = {id(p): n for n, p in model.named_parameters()}
params = get_default_optimizer_params(model, base_lr=cfg.SOLVER.BASE_LR, weight_decay=cfg.SOLVER.WEIGHT_DECAY,
    weight_decay_norm=cfg.SOLVER.WEIGHT_DECAY_NORM, bias_lr_factor=cfg.SOLVER.BIAS_LR_FACTOR,
    heads_lr_factor=cfg.SOLVER.HEADS_LR_FACTOR, weight_decay_bias=cfg.SOLVER.WEIGHT_DECAY_BIAS,
    pretrained_lr_factor=cfg.SOLVER.PRETRAINED_LR_FACTOR,
    pretrained_prefixes=tuple(cfg.SOLVER.PRETRAINED_PREFIXES), freeze_layers=[])
groups = {}
for entry in params:
    key = (entry.get("freeze_status", "normal"), entry["lr"], entry["weight_decay"])
    group = groups.setdefault(key, dict(names=[], numel=0))
    for p in entry["params"]:
        group["names"].append(names[id(p)]); group["numel"] += p.numel()
state = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)["optimizer"]
out = []
for pg in state["param_groups"]:
    key = (pg["freeze_status"], pg["initial_lr"], pg["weight_decay"])
    group = groups.pop(key)
    buffers = sum(state["state"][i]["momentum_buffer"].numel() for i in pg["params"])
    out.append(dict(freeze_status=key[0], lr=key[1], weight_decay=key[2], names=group["names"],
                    numel=group["numel"], checkpoint_numel=buffers))
if groups:
    raise SystemExit("optimizer groups without checkpoint state")
print(json.dumps(out))
'''


def flatten(tree, prefix=""):
    flat = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, name + "."))
        else:
            flat[name] = value
    return flat


def config_deviations(spec, text, classes):
    from .model import resolved
    workspace = flatten(yaml.safe_load(resolved(spec, classes=classes, device="cpu").dump()))
    external = flatten(yaml.safe_load(text))
    return [dict(key=key, external=external.get(key), workspace=workspace.get(key))
            for key in sorted(set(workspace) | set(external))
            if key not in IGNORED and external.get(key) != workspace.get(key)]


def epoch_log(metrics, steps):
    """One row per epoch from the original iteration log: the record logged at the epoch's last step."""
    records = {}
    for line in Path(metrics).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            records[row["iteration"]] = row
    rows = []
    for epoch in range(1, 121):
        row = records.get(epoch * steps - 1)
        if row is None:
            raise Blocked(f"External metrics lack the last iteration of epoch {epoch}")
        rows.append(dict(epoch=epoch, global_step=epoch * steps, loss=row["total_loss"], lr=row["lr"],
                         source_iteration=row["iteration"]))
    return rows


def optimizer_groups(code_root, run, checkpoint):
    result = subprocess.run([sys.executable, "-X", "utf8", "-c", OPTIMIZER_PROBE, str(run), str(checkpoint)],
                            cwd=code_root, capture_output=True, text=True, encoding="utf-8")
    if result.returncode:
        raise Blocked(f"External optimizer groups could not be rebuilt: {result.stderr.strip()[-400:]}")
    groups = json.loads(result.stdout.strip().splitlines()[-1])
    if any(group["numel"] != group["checkpoint_numel"] for group in groups):
        raise Blocked("Rebuilt optimizer groups do not match the checkpoint optimizer state")
    return groups


def import_external_run(spec, run_id, approval, local, destination):
    if spec["frozen"]:
        raise Blocked("Frozen experiments cannot be imported from an external run")
    location = local.get("reuse_runs", {}).get(spec["id"])
    external = approval.get("external", {})
    if not isinstance(location, dict) or not location.get("path") or not location.get("code_root"):
        raise Blocked("verified_external needs reuse_runs.<id>.path and .code_root in local.yaml")
    if not external.get("repository") or not external.get("commit"):
        raise Blocked("verified_external needs the external repository and commit in the inventory")
    source = Path(location["path"]).resolve()
    code_root = Path(location["code_root"]).resolve()
    checkpoint = source / location.get("checkpoint", "model_final.pth")
    original = sha(checkpoint)
    if original != approval.get("checkpoint_sha"):
        raise Blocked("External checkpoint differs from the approved SHA256")

    from .datasets import train_manifest
    root, steps = dataset_inputs(spec, local)
    train = train_manifest(spec, root, steps)
    _, weight, _ = inputs(spec, local)
    text = (source / "config.yaml").read_text(encoding="utf-8")
    cfg = yaml.safe_load(text)
    used = code_root / cfg["MODEL"]["BACKBONE"]["PRETRAIN_PATH"]
    if sha(used) != sha(weight):
        raise Blocked("External run used a different initialization file")
    # A run started with FASTREID_DATASETS names that folder in local.yaml; FastReID printed it while loading.
    folder = location.get("dataset_root")
    if folder:
        log = source / "train.stdout.log"
        printed = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.is_file() else []
        if not any(line.strip().replace("\\", "/") == f"{folder}/{spec['dataset']}" for line in printed):
            raise Blocked("The external training log does not show reuse_runs.<id>.dataset_root")
    if cfg["DATASETS"]["NAMES"] != [spec["dataset"]] \
            or (code_root / (folder or f"datasets/{spec['dataset']}")).resolve() != root:
        raise Blocked("External run trained on a different dataset folder")

    total = 120 * steps
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if payload.get("completed_epochs") != 120 or payload.get("completed_iterations") != total:
        raise Blocked("External checkpoint is not a completed E120")
    rows = epoch_log(source / "metrics.json", steps)
    groups = optimizer_groups(code_root, source, checkpoint)

    lock = research_lock()["initialization"][spec["initialization"]]
    tensors = lock[spec["dataset"]] if spec["initialization"] == "E240" else lock
    identity = dict(id=spec["id"], run_id=run_id, manifest_sha=train["sha256"], init_weight_sha=lock["sha256"],
                    init_tensor_sha=tensors["tensor_sha256"], spec_sha=digest(spec),
                    resolved_config_sha=digest(text), code_sha=f"{external['repository']}@{external['commit']}",
                    num_classes=train["identities"], source="external", source_checkpoint_sha256=original)
    evidence = {name: sha(source / name) for name in EVIDENCE if (source / name).is_file()}

    destination.mkdir(parents=True, exist_ok=True)
    pending = destination / "E120.pth.pending"
    torch.save(dict(model=payload["model"], epoch=120, step=total, identity=identity,
                    source_checkpoint_sha256=original), pending)
    del payload
    pending.replace(destination / "E120.pth")
    put(destination / "E120.manifest.json", dict(sha256=sha(destination / "E120.pth"), epoch=120, step=total,
                                                 frozen=None, identity=identity))
    put(destination / "identity.json", identity)
    put(destination / "train_manifest.json", train)
    (destination / "resolved.yaml").write_text(text, encoding="utf-8")
    put(destination / "optimizer_groups.json", groups)
    (destination / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    if (source / "train.stdout.log").is_file():
        shutil.copy2(source / "train.stdout.log", destination / "train.log")
    copies = destination / "external"
    copies.mkdir(exist_ok=True)
    for name in evidence:
        shutil.copy2(source / name, copies / name)
    put(destination / "provenance.json", dict(
        identity=identity, source="external", data_image_count=train["images"], data_id_count=train["identities"],
        loaded_init_file_sha=sha(weight), steps_per_epoch=steps, total_steps=total, timestamp=now(),
        external=dict(repository=external["repository"], commit=external["commit"], run=source.name,
                      original_checkpoint_sha256=original, notes=external.get("notes", []),
                      evidence_sha256=evidence, config_deviations=config_deviations(spec, text, train["identities"]))))
    (destination / "commands.md").write_text(
        f"# {spec['id']}\n\nImported external E120 `{source.name}` from "
        f"`{external['repository']}@{external['commit']}` with `scripts/workspace.py run --id {spec['id']}`.\n",
        encoding="utf-8")
    return read(destination / "E120.manifest.json")
