"""Canonical v1.5 formal matrix and fixed protocol settings."""
from pathlib import Path
import hashlib
import json
import os
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
SPEC_SHA = "d43cae0d1bbdcc587c1ad8e401fbdcca0231ab662844617c143e46ffd14c8885"
OFFICIAL = "22ff906c28c63144d382c160d097b0de6f4f0510"
PEER = "768b863d0cbc96cc549d3a395083fea8bf78299e"
METHODS = ("plain", "alpha_qe", "reranking")
OFFICIAL_TOP3 = "L-R0-OFFICIAL"
PROTOCOLS = {"CARGO": {"ALL": "CARGO", "AG": "CARGO_AG", "GG": "CARGO_GG", "AA": "CARGO_AA"},
             "LAGPeR": {"AG": "LAGPeR_A2G", "GA": "LAGPeR_G2A", "GAG": "LAGPeR_G2AG"}}
MODELS = (
    ("M01", "R0", "JX8", 8, False, False, False, 0),
    ("M02", "F-PV8", "PV8", 8, False, False, False, 1),
    ("M03", "F-PV4", "PV4", 4, False, False, False, 0),
    ("M04", "F-E6", "E6 SRCPS", 4, True, False, False, 1),
    ("M05", "F-E7", "E7 MLP/Switch", 4, False, True, False, 1),
    ("M06", "F-FULL", "Full", 4, True, True, False, 0),
    ("M07", "Z-PV8", "Frozen PV8", 8, False, False, True, 0),
    ("M09", "Z-FULL", "Frozen Full", 4, True, True, True, 0),
)
CHECKS = ("code_config", "training", *METHODS, "efficiency_local", "efficiency_canonical",
          "diagnostics_applicable", "hf_weights", "reproducibility", "synced", "verified")

def matrix():
    for dataset, prefix, batch, instances, stride, prompts in (
            ("CARGO", "C", 256, 4, [12, 12], 16), ("LAGPeR", "L", 128, 8, [12, 10], 8)):
        for model, suffix, title, experts, e6, e7, frozen, priority in MODELS:
            initialization = "JX" if model == "M01" else "E240"
            group = "FROZEN" if frozen else ("OFFICIAL" if model == "M01" else "FORMAL-PV")
            yield dict(id=f"{prefix}-{suffix}", model_id=model, label=title, dataset=dataset,
                       group=f"{prefix}-{group}", priority=priority, batch=batch, instances=instances,
                       resolution=[256, 128], stride=stride, prompt_length=prompts, prompt_depth=2,
                       experts=experts, expert_top_k=2, graph_top_k=64, e6=e6, e7=e7, frozen=frozen,
                       initialization=initialization, pretrained_lr_factor=0 if frozen else (1 if model == "M01" else .2),
                       epochs=120, seed=0, warmup=2000, checkpoint_period=2, eval_batch=128,
                       batch_accumulation=1, amp=True, activation_checkpointing=True,
                       steps_per_epoch=200 if prefix == "C" else None, protocols=list(PROTOCOLS[dataset]),
                       methods=list(METHODS), postprocessing={"alpha_qe":{"k":2,"alpha":3},
                       "reranking":{"k1":20,"k2":6,"lambda":.3}}, required_checks=list(CHECKS))

SPECS = {item["id"]: item for item in matrix()}
for key in ("C-F-E7", "L-F-E7"):
    SPECS[key].update(label="P04 DMGF V2", e7=False, dmgf="p04-v2")
SPECS[OFFICIAL_TOP3] = dict(SPECS["L-R0"], id=OFFICIAL_TOP3, model_id="M00",
                            label="Official JX8 Top-3", expert_top_k=3)
PV622 = "C-F-PV622"
SPECS[PV622] = dict(SPECS["C-F-PV4"], id=PV622, model_id="M10",
                   label="PV4 Asym 6/2/2", experts=0, experts_per_group=[6, 2, 2])
JX747 = "L-F-JX747"
SPECS[JX747] = dict(SPECS["L-R0"], id=JX747, model_id="M11", group="L-FORMAL-JX",
                   label="JX Asym 7/4/7", experts=0, experts_per_group=[7, 4, 7])
PV747 = "L-F-PV747"
SPECS[PV747] = dict(SPECS["L-F-PV8"], id=PV747, model_id="M12", priority=0,
                   label="PersonViT Asym 7/4/7", experts=0, experts_per_group=[7, 4, 7])
PARTS = "C-F-PARTS"
LAGPER_PARTS = "L-F-PARTS"
for key, control in ((PARTS, "C-F-PV4"), (LAGPER_PARTS, "L-F-PV4")):
    SPECS[key] = dict(SPECS[control], id=key, model_id="M13", label="Parts + View-Adv",
                      local_branch="parts", part_count=4, part_diversity_weight=.1, view_adversarial_weight=.1)
UNCLAIMABLE = frozenset(key for key in SPECS if key.endswith("-FULL"))
EFFICIENCY_MODELS = SPECS.keys() - UNCLAIMABLE
REPRO_MODELS = {"M00", "M01", "M03", "M06"}

# Retain exact legacy dictionaries because published checkpoint and evaluator
# identities include digest(spec).
ARCHIVED_FROM_ACTIVE = frozenset(k for k, s in SPECS.items() if s["model_id"] in {"M06", "M07", "M09", "M11"})
V3_EFFICIENCY_TASK = "EFFICIENCY-CANONICAL"
V3_VARIANTS = (
    ("M14", "F-AFM-GRL-ALIGN", "Proposed", True, True, True, False),
    ("M15", "F-NOAFM", "w/o AFM (fixed subtraction)", False, True, True, False),
    ("M16", "F-NOGRL", "w/o GRL", True, False, True, False),
    ("M17", "F-NOALIGN", "w/o Alignment", True, True, False, False),
    ("M18", "Z-VISA-E240", "Frozen ViSA PV8", False, False, False, True),
    ("M19", "Z-AFM-GRL-ALIGN", "Frozen Proposed", True, True, True, True),
)
V3_CHECKS = ("code_config", "training", "plain", "diagnostics_applicable", "visualization",
             "hf_weights", "reproducibility", "efficiency_canonical", "synced", "verified")
V3_SPECS = {}
for prefix, steps in (("C", 200), ("L", 318)):
    for mid, suffix, label, afm, grl, alignment, frozen in V3_VARIANTS:
        key = f"{prefix}-{suffix}"
        if key in SPECS or any(item["model_id"] == mid for item in SPECS.values()):
            raise RuntimeError(f"v3 experiment ID collision: {key}")
        native = mid == "M18"
        config = dict(SPECS[f"{prefix}-F-PV8"], id=key, model_id=mid, label=label, schema="v1.6-v3",
                      group=f"{prefix}-{'FROZEN-V3' if frozen else 'FORMAL-V3'}",
                      frozen=frozen, pretrained_lr_factor=0 if frozen else .2,
                      steps_per_epoch=steps, methods=["plain"], required_checks=list(V3_CHECKS), postprocessing={},
                      afm=afm, grl=grl, alignment=alignment, native_visa=native,
                      experts=8 if native else 0, expert_top_k=2 if native else None,
                      graph_top_k=64 if native else None, prompt_length=SPECS[f"{prefix}-F-PV8"]["prompt_length"] if native else 0,
                      readout="native_post_bn" if native else ("pre_bn_F" if alignment else "pre_bn_H"),
                      view_token_lr=.0016, task_lr=.008)
        if frozen:
            # Only Frozen specs carry this key, so the digests of M14-M17 stay unchanged.
            config["triplet_norm_feat"] = True
        V3_SPECS[key] = config
V3_BASELINES = ("C-R0", "C-F-PV8", OFFICIAL_TOP3, "L-F-PV8")
V3_MAIN = frozenset((*V3_BASELINES, *V3_SPECS))

# Separate IDs keep historical registry, checkpoint and weight digests intact.
CONCAT_SPECS = {}
for prefix in ("C", "L"):
    key = f"{prefix}-F-1536-FULL"
    old = V3_SPECS[f"{prefix}-F-AFM-GRL-ALIGN"]
    donor = SPECS[f"{prefix}-F-PV8"]
    CONCAT_SPECS[key] = dict(old, id=key, model_id="M20", label="Proposed 1536D", schema="v1.7-concat1536",
        group=f"{prefix}-FORMAL-1536", experts=donor["experts"], expert_top_k=donor["expert_top_k"],
        graph_top_k=donor["graph_top_k"], prompt_length=donor["prompt_length"],
        readout="native_post_bn_concat_1536", feature_dim=1536, triplet_norm_feat=False)
FORMAL_SPECS = V3_SPECS | CONCAT_SPECS
FORMAL_MAIN = V3_MAIN | CONCAT_SPECS.keys()

def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default

def put(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(obj, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                break
            except OSError as exc:
                if getattr(exc, "winerror", None) not in (5, 32) or attempt == 5:
                    raise
                time.sleep(.05 * (attempt+1))
    finally:
        temporary.unlink(missing_ok=True)
