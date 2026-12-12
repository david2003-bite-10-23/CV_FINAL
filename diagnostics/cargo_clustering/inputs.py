"""Fixed CARGO lineage, train-only manifest and immutable routing extraction."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json
import os

import numpy as np
import torch
import yaml
from safetensors.torch import load_file

from visa_workspace.spec import digest, put, read, sha

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".local/cargo-clustering"
GITHUB = "ef6d712a4c2e110c9921faa0854a75b8e7840ead"
PILOT = "056b23e9591158dbe3b7d727130b43efe5c36916"
SPLIT = "7a23f70a7c00ad0c405fe31749fb258153ed6ffbbc3193f645a302689ce67822"
GROUPS = ("shared", "aerial", "ground")
MODELS = {
    "C01": (8, 20, PILOT, "pilot/personvit_baseline", "5a12123f5c8a9245db0f49095b8cf23205a3d10ebf7b791e8b9e6df3b0e27a55", None),
    "C02": (8, 120, PILOT, "CARGO/M02/bad79572a548401095817dfabb5c347d", "33826c685321391d6c8b998d25c986d2d8c45f169fb11f9cea3536972ac275ce", "C-F-PV8/bad79572a548401095817dfabb5c347d"),
    "C03": (4, 20, PILOT, "pilot/personvit_experts4", "1a658afe7cb2f7aae676b9d84a15c960e57b5ef9459e4ea677b38ae7e6708a35", None),
    "C04": (4, 120, "8d0aaf8a95d6fcb450449444c64ed5b4b67ddb94", "CARGO/M03/af3e142ecd1341419f38f4af3498354f", "45d45db8033cf85d7cd33d92351da3f4f586f759e3d9faa793cd6baea35d92f7", "C-F-PV4/af3e142ecd1341419f38f4af3498354f"),
}


def fetch(url, dest, expected=None):
    if dest.is_file() and (expected is None or sha(dest) == expected):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(dest.suffix + ".download")
    with urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        for block in iter(lambda: response.read(8 << 20), b""):
            stream.write(block)
    if expected is not None and sha(temporary) != expected:
        raise ValueError(f"SHA256 mismatch for {dest.name}")
    os.replace(temporary, dest)
    return dest


def train_data():
    from fastreid.data.datasets.cargo_val import _parse, cargo_val_split
    from visa_workspace.datasets import train_manifest
    from visa_workspace.spec import SPECS

    local = yaml.safe_load((ROOT / "local.yaml").read_text(encoding="utf-8"))
    root = Path(local["datasets"]["CARGO"]["root"]).resolve(strict=True)
    historical = read(ROOT / "history/local/C-P-E7/shared/split_manifest.json")
    body = {key: value for key, value in historical.items() if key != "sha256"}
    if digest(body) != SPLIT:
        # Historical serialization includes spaces between fields.
        original = json.dumps(body, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
        if hashlib.sha256(original).hexdigest() != SPLIT:
            raise ValueError("Historical split SHA mismatch")
    train, query, gallery, ids = cargo_val_split(str(root / "train"))
    rows = []
    for key, names, split in (("train", train, "fit"), ("query", query, "held"), ("gallery", gallery, "held")):
        current = []
        for name in names:
            path = Path(name).resolve(strict=True)
            if not path.is_relative_to(root / "train"):
                raise ValueError("Feature path outside CARGO train")
            current.append([path.relative_to(root).as_posix(), *_parse(name)])
        if current != historical[key]:
            raise ValueError(f"Historical {key} rows differ")
        rows.extend([*row, split] for row in current)
    rows.sort(key=lambda x: x[0])
    fit_pids, held_pids = ({r[1] for r in rows if r[4] == part} for part in ("fit", "held"))
    formal = train_manifest(SPECS["C-F-PV8"], root, 200)
    formal_keys = {row[0] for row in formal["rows"]}
    if (set(ids) != held_pids or len(held_pids) != 250 or len(fit_pids) != 2250 or fit_pids & held_pids
            or len({r[0] for r in rows}) != len(rows) or {r[0] for r in rows} != formal_keys):
        raise ValueError("Train-only membership or PID isolation mismatch")
    counts = {part: dict(Counter(r[3] for r in rows if r[4] == part)) for part in ("fit", "held")}
    proof = dict(split_sha=SPLIT, rows_sha=digest(rows), formal_train_sha=formal["sha256"],
                 fit_ids=len(fit_pids), held_ids=len(held_pids), counts=counts)
    return root, rows, proof


def inventory(cid, device="cpu"):
    from fastreid.config import get_cfg, CfgNode
    from fastreid.modeling import build_model

    experts, epoch, revision, remote, expected, formal = MODELS[cid]
    hf = f"https://huggingface.co/WYW211/visa-agreid/resolve/{revision}/{remote}/"
    cache = WORK / "weights" / cid
    if formal:
        gh = f"https://raw.githubusercontent.com/david2003-bite-10-23/CV_FINAL/{GITHUB}/results/runs/{formal}/"
        for name in ("hf.json", "provenance.json", "resolved.yaml", "optimizer_groups.json"):
            fetch(gh + name, cache / name)
        config_path = cache / "resolved.yaml"
        provenance, published = (read(cache / p) for p in ("provenance.json", "hf.json"))
        identity = published["lock"]["identity"]
        if (published["revision"], published["path"], published["sha256"], published["lock"]["epoch"]) != (
                revision, remote + "/model.safetensors", expected, epoch
        ) or provenance["identity"] != identity:
            raise ValueError("Formal reference metadata mismatch")
        train_sha = identity["manifest_sha"]
        steps = published["lock"]["step"]
        code = identity["code_sha"]
        if identity["init_weight_sha"] != "162c5a4da79fa1db85302be4049a4a172d7ec8d0f49209f3d3bbc150b0a547c7":
            raise ValueError("Formal checkpoint initialization is not PersonViT E240")
        weight = fetch(hf + "model.safetensors", cache / "model.safetensors", expected)
        groups = read(cache / "optimizer_groups.json")
        actual_lr = {n: g["lr"] for g in groups for n in g["names"] if n.endswith(("view_token_sky", "view_token_ground"))}
        view_lr = next(iter(set(actual_lr.values()))) if len(actual_lr) == 2 and len(set(actual_lr.values())) == 1 else None
    else:
        cache = ROOT / ".local/hf-pilot-baselines" / revision / remote.split("/")[-1]
        config_path = fetch(hf + "evidence/config.yaml", cache / "config.yaml")
        published = read(fetch(hf + "manifest.json", cache / "manifest.json"))
        code = fetch(hf + "evidence/source_commit.txt", WORK / "weights" / cid / "source_commit.txt").read_text().strip()
        if published["completed_epochs"] != epoch or published["safetensors"]["sha256"] != expected:
            raise ValueError("Pilot reference metadata mismatch")
        train_sha, steps = SPLIT, published["completed_iterations"]
        weight = fetch(hf + "model.safetensors", cache / "model.safetensors", expected)
        view_lr = .0016
    original = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    backbone = original["MODEL"]["BACKBONE"]
    solver = original["SOLVER"]
    targets = dict(EXPERTS=experts, TOP_K=2, PROMPT_LEN=16, PROMPT_DEPTH=2, EXPERT_KV="global",
                   ROUTER_INPUT="view", MOE_BALANCE_LOSS="official", MOE_BALANCE_LAMBDA=.0001,
                   ROUTER_NOISE_STD=0., GRAPH_TOP_K=64, GRAPH_PER_QUERY=False, SEPARATE_VIEW_GCN=False)
    if any(backbone.get(k) != v for k, v in targets.items()) or solver["MAX_EPOCH"] != epoch:
        raise ValueError("Checkpoint config is not the fixed original routing baseline")
    if not formal and (original["DATASETS"]["NAMES"] != ["CARGO_VAL"] or "e240" not in backbone["PRETRAIN_PATH"].lower()
                       or solver["PRETRAINED_LR_FACTOR"] != .2 or "backbone.base." not in solver["PRETRAINED_PREFIXES"]):
        raise ValueError("Pilot training data or initialization evidence differs")
    if any(original["MODEL"]["LOSSES"].get(kind, {}).get("ENABLED", False) for kind in ("PCL", "ILLUM")):
        raise ValueError("Additional loss is enabled in published config")
    cfg = get_cfg()
    cfg.set_new_allowed(True)
    cfg.merge_from_other_cfg(CfgNode(original, new_allowed=True))
    if cfg.INPUT.SIZE_TEST != [256, 128] or cfg.INPUT.CROP.ENABLED or cfg.INPUT.AUTOGAMMA.ENABLED:
        raise ValueError("Unsupported deterministic evaluation preprocessing")
    cfg.MODEL.BACKBONE.PRETRAIN = False
    cfg.MODEL.BACKBONE.PRETRAIN_PATH = ""
    cfg.MODEL.HEADS.NUM_CLASSES = 2500 if formal else 2250
    cfg.MODEL.DEVICE = "cpu"
    cfg.DATASETS.TESTS = ()
    cfg.freeze()
    model = build_model(cfg)
    model.load_state_dict(load_file(str(weight)), strict=True)
    model.eval().to(device)
    b = model.backbone
    if (b.base.patch_embed.num_patches != 210 or b.gtop_k != 64 or getattr(b, "workspace_e6", False)
            or any(getattr(r, "workspace_e7", False) or r.gate.out_features != experts for r in
                   (b.share_router, b.sky_router, b.ground_router))
            or [len(b.share_experts), len(b.sky_experts), len(b.ground_experts)] != [experts]*3):
        raise ValueError("Actual model does not match the baseline graph or routing dimensions")
    evidence = dict(id=cid, epoch=epoch, experts=experts, top_k=2, source=hf, revision=revision,
                    file_sha=expected, bytes=weight.stat().st_size, strict_load=True, steps=steps, source_code=code,
                    training_sha=train_sha, view_lr=view_lr, worker=original["DATALOADER"]["NUM_WORKERS"],
                    schedule={k: solver[k] for k in ("SCHED", "WARMUP_ITERS", "BASE_LR", "ETA_MIN_LR")},
                    input=original["INPUT"], pixel_mean=list(cfg.MODEL.PIXEL_MEAN), pixel_std=list(cfg.MODEL.PIXEL_STD),
                    config_sha=sha(config_path), weight_file=str(weight), status="VERIFIED")
    return evidence, model, cfg


def batch_iterator(cfg, root, rows, batch_size):
    from fastreid.data.build import fast_batch_collator
    from fastreid.data.common import CommDataset
    from fastreid.data.transforms import build_transforms

    dataset = CommDataset([(str(root / r[0]), r[1], r[2]-1, r[3]) for r in rows],
                          build_transforms(cfg, is_train=False), relabel=False)
    for begin in range(0, len(dataset), batch_size):
        end = min(len(dataset), begin + batch_size)
        yield begin, rows[begin:end], fast_batch_collator([dataset[i] for i in range(begin, end)])


@torch.inference_mode()
def extract(model, cfg, root, rows, output, device, batch_size, progress):
    output.mkdir(parents=True, exist_ok=True)
    b = model.backbone
    routers = dict(zip(GROUPS, (b.share_router, b.sky_router, b.ground_router), strict=True))
    dtype = np.dtype([("z", "<f4", (768,)), ("logits", "<f4", (b.share_router.num_experts,)),
                      ("centered", "<f4", (b.share_router.num_experts,)), ("probs", "<f4", (b.share_router.num_experts,)),
                      ("ids", "<i2", (2,)), ("weights", "<f4", (2,)), ("row", "<i4")])
    cache = {g: np.lib.format.open_memmap(output / f"{g}.npy", "w+", dtype=dtype,
             shape=(sum(g == "shared" or row[3].lower() == g for row in rows),)) for g in GROUPS}
    pos = dict.fromkeys(GROUPS, 0)
    pending = {}
    enabled = True

    def capture(group, args, result):
        if not enabled:
            return
        z = args[0].squeeze(1)
        logits = pending.pop(group)
        w, selected, _ = result
        values, indices = logits.topk(2, dim=-1)
        if not (torch.equal(selected, indices) and torch.equal(w, values.softmax(-1))
                and (selected[:, 0] != selected[:, 1]).all() and logits.isfinite().all() and z.isfinite().all()):
            raise ValueError(f"Captured {group} data disagree with original Top-2 routing")
        pending[group] = tuple(p.cpu().numpy() for p in
                               (z, logits, logits-logits.mean(-1, keepdim=True), logits.softmax(-1), selected, w))

    with ExitStack() as hooks:
        for g, router in routers.items():
            hooks.callback(router.gate.register_forward_hook(lambda _, a, y, key=g: pending.update({key: y}) if enabled else None).remove)
            hooks.callback(router.register_forward_hook(lambda _, a, y, key=g: capture(key, a, y)).remove)
        for begin, subset, sample in batch_iterator(cfg, root, rows, batch_size):
            sample = {k:v.to(device) if torch.is_tensor(v) else v for k,v in sample.items()}
            pending.clear()
            if begin == 0:
                enabled = False
                checked = model(dict(sample, images=sample["images"].clone()))
                enabled = True
            result = model(dict(sample, images=sample["images"].clone()))
            if begin == 0:
                if not torch.equal(result, checked) or not result.isfinite().all():
                    raise ValueError("Deterministic Hook parity check failed")
            for group in GROUPS:
                wanted = [begin+i for i, row in enumerate(subset) if group == "shared" or row[3].lower() == group]
                if not wanted:
                    if group in pending:
                        raise ValueError("Router ran for an ineligible view")
                    continue
                vals = pending[group]
                if len(vals[0]) != len(wanted) or vals[0].shape[1] != 768:
                    raise ValueError("Captured features do not align with image metadata")
                target = cache[group][pos[group]:pos[group]+len(wanted)]
                for name, value in zip(dtype.names, (*vals, wanted), strict=True):
                    target[name] = value
                pos[group] += len(wanted)
            completed = min(begin+batch_size,len(rows))
            progress(completed,len(rows))
    for group, values in cache.items():
        if pos[group] != len(values):
            raise ValueError("Incomplete routing feature cache")
        values.flush()
    return pos
