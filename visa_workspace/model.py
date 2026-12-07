"""Model construction and train-only guards for the formal matrix."""
import hashlib
from pathlib import Path
from types import MethodType

import torch
from torch import nn

from .settings import Blocked
from .spec import OFFICIAL_TOP3, PROTOCOLS, ROOT, SPECS

ENCODER_MODULES = ("backbone.base.patch_embed.", "backbone.base.blocks.",
                   "backbone.base.norm.", "backbone.b1.")
ENCODER_TOKENS = ("backbone.base.pos_embed", "backbone.base.cls_token")
VIEW_TOKENS = ("backbone.base.view_token_sky", "backbone.base.view_token_ground")

def switch_balance(logits, selected):
    experts = logits.shape[-1]
    if not len(logits):
        return logits.sum(), None
    probabilities = logits.float().softmax(-1)
    counts = torch.zeros(experts, dtype=torch.int64, device=logits.device)
    counts.scatter_add_(0, selected.reshape(-1), torch.ones_like(selected).reshape(-1))
    frequency = counts.float() / selected.numel()
    mean = probabilities.mean(0)
    loss = experts * (frequency * mean).sum()
    weights = logits.gather(1, selected).float().softmax(-1)
    return loss, (counts.detach(), probabilities.detach().sum(0), len(logits),
                  loss.detach() * len(logits), torch.histc(weights.detach(), bins=10, min=0, max=1))

def routers(backbone):
    return dict(shared=backbone.share_router, aerial=backbone.sky_router, ground=backbone.ground_router)

def frozen_names(model):
    return [name for name, _ in model.named_parameters()
            if name.startswith(ENCODER_MODULES)
            or name in ENCODER_TOKENS]

def optimizer_evidence(cfg, model, optimizer, wrapper):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    groups = {}
    for entry in wrapper.original():
        key = (entry["freeze_status"], entry["lr"], entry["weight_decay"])
        groups.setdefault(key, []).extend(names[id(p)] for p in entry["params"])
    actual = []
    for group in optimizer.param_groups:
        key = (group["freeze_status"], group["lr"], group["weight_decay"])
        actual.append(dict(freeze_status=key[0], lr=key[1], weight_decay=key[2], names=groups.pop(key)))
    included = {name for group in actual for name in group["names"]}
    if groups or included != {name for name, p in model.named_parameters() if p.requires_grad}:
        raise Blocked("Actual optimizer groups do not match trainable parameters")
    rates = {name: group["lr"] for group in actual for name in group["names"]}
    view_token_lr = cfg.SOLVER.BASE_LR * cfg.SOLVER.VIEW_TOKEN_LR_FACTOR
    if any(rates.get(name) != view_token_lr for name in VIEW_TOKENS):
        raise Blocked("Trainable ViSA View Tokens must use the locked learning rate")
    return actual

def train_frozen(self, mode=True):
    nn.Module.train(self, mode)
    for module in (self.backbone.base.patch_embed, self.backbone.base.blocks,
                   self.backbone.base.norm, self.backbone.b1):
        module.eval()
    return self

def formal_top_k(spec):
    if spec != SPECS.get(spec.get("id")):
        raise Blocked("Formal model spec differs from the locked matrix")
    expected = 3 if spec["id"] == OFFICIAL_TOP3 else 2
    if spec["expert_top_k"] != expected or (expected == 3 and spec["experts"] != 8):
        raise Blocked("Formal Expert Top-K or count differs from the locked matrix")
    return expected

def configure(model, spec):
    backbone = model.backbone
    if backbone.top_k != formal_top_k(spec) or backbone.gtop_k != 64 or backbone.graph_per_query:
        raise Blocked("Base model does not have the locked graph and routing configuration")
    backbone.workspace_e6 = spec["e6"]
    if spec.get("dmgf"):
        from .dmgf_v2 import DMGFV2
        grid = backbone.base.patch_embed
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(spec["seed"])
            backbone.dmgf = DMGFV2(spec["stride"], (grid.num_y, grid.num_x)).to(next(backbone.parameters()).device)
    if spec["e7"]:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(spec["seed"])
            for router in routers(backbone).values():
                dim = router.gate.in_features
                if router.num_experts != 4 or router.noise_std != 0:
                    raise Blocked("E7 requires four experts and zero noise")
                router.gate = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 4)).to(
                    device=router.gate.weight.device, dtype=router.gate.weight.dtype)
                router.workspace_e7 = True
    if spec["frozen"]:
        names = set(frozen_names(model))
        for name, param in model.named_parameters():
            if name in names:
                param.requires_grad_(False)
        model.train = MethodType(train_frozen, model)
        model.train()
    return model

def hash_parameters(model, names):
    digest = hashlib.sha256()
    parameters = dict(model.named_parameters())
    for name in sorted(names):
        tensor = parameters[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()

def resolved(spec, weight=None, device="cuda", workers=0, classes=0, output=None):
    from fastreid.config import get_cfg
    cfg = get_cfg()
    cfg.merge_from_file(str(ROOT / "configs" / spec["dataset"] / "visa.yml"))
    backbone = cfg.MODEL.BACKBONE
    if (tuple(backbone.STRIDE_SIZE) != tuple(spec["stride"]) or backbone.PROMPT_LEN != spec["prompt_length"]
            or backbone.PROMPT_DEPTH != 2 or cfg.DATALOADER.SAMPLER_TRAIN != "NaiveIdentitySampler"
            or cfg.DATALOADER.NUM_INSTANCE != spec["instances"]
            or cfg.SOLVER.WARMUP_ITERS != spec["warmup"] or cfg.SOLVER.BASE_LR != .008
            or cfg.SOLVER.OPT != "SGD"):
        raise Blocked("Resolved pinned defaults conflict with v1.5")
    backbone.EXPERTS, backbone.TOP_K = spec["experts"], formal_top_k(spec)
    if "experts_per_group" in spec:
        backbone.EXPERTS_PER_GROUP = list(spec["experts_per_group"])
    if spec.get("local_branch"):
        backbone.LOCAL_BRANCH, backbone.PART_NUM = spec["local_branch"], spec["part_count"]
        backbone.PART_DIV_WEIGHT = spec["part_diversity_weight"]
    if spec.get("view_adversarial_weight"):
        cfg.MODEL.LOSSES.VIEW_ADV = type(cfg)(dict(ENABLED=True, GRL_SCALE=1.0,
                                                   WEIGHT=spec["view_adversarial_weight"]))
    backbone.WORKSPACE_PV = spec["initialization"] == "E240"
    backbone.ACTIVATION_CHECKPOINTING = True
    backbone.PRETRAIN = weight is not None
    # Keep portable config files free of host paths.
    backbone.PRETRAIN_PATH = str(weight) if weight else ""
    cfg.MODEL.DEVICE = device
    cfg.MODEL.HEADS.NUM_CLASSES = classes
    cfg.DATALOADER.NUM_WORKERS = workers
    cfg.SOLVER.IMS_PER_BATCH = spec["batch"]
    cfg.SOLVER.PRETRAINED_LR_FACTOR = spec["pretrained_lr_factor"]
    cfg.SOLVER.VIEW_TOKEN_LR_FACTOR = 0.2 if backbone.WORKSPACE_PV else 1.0
    cfg.SOLVER.PRETRAINED_PREFIXES = [*ENCODER_MODULES, *ENCODER_TOKENS]
    cfg.SOLVER.CHECKPOINT_PERIOD = spec["checkpoint_period"]
    cfg.SOLVER.AMP.ENABLED = True
    cfg.TEST.IMS_PER_BATCH = spec["eval_batch"]
    cfg.TEST.NUM_WORKERS = 0
    cfg.DATASETS.TESTS = ()
    cfg.DATASETS.COMBINEALL = False
    cfg.SEED = spec["seed"]
    cfg.OUTPUT_DIR = str(output) if output else ""
    cfg.freeze()
    return cfg

def build(spec, cfg):
    from fastreid.modeling import build_model
    model = configure(build_model(cfg), spec)
    if cfg.MODEL.BACKBONE.PRETRAIN:
        weights = torch.load(Path(cfg.MODEL.BACKBONE.PRETRAIN_PATH), map_location="cpu", weights_only=True)
        weights = weights.get("model", weights.get("state_dict", weights))
        old = model.backbone.base.state_dict()
        required = set(frozen_names(model))
        required = {key.removeprefix("backbone.base.") for key in required if key.startswith("backbone.base.")}
        for key in required:
            source = weights.get(key)
            target = old[key]
            if source is None:
                raise Blocked(f"Missing pretrained encoder tensor {key}")
            if key == "pos_embed" and source.shape != target.shape:
                if spec["initialization"] == "E240":
                    raise Blocked("PersonViT position embedding was not converted for this dataset stride")
                continue  # pinned JX resize path
            if source.shape != target.shape or not torch.equal(source.to(target.dtype), target.cpu()):
                raise Blocked(f"Pretrained encoder tensor was not loaded as expected: {key}")
    return model
