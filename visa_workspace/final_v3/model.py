"""Isolated AFM/GRL/one-mapper model for the v3 method."""
from copy import deepcopy
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from fastreid.modeling.losses import cross_entropy_loss, triplet_loss
from ..settings import Blocked
from .afm import AFM, mask_stage
from .alignment_losses import with_memory
from .intra import intra
from .mapper import DualResidualMapper
from .memory_bank import MemoryBank


def tensor_hash(tensor):
    x = tensor.detach().cpu().contiguous()
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()


class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, feature):
        return feature.view_as(feature)

    @staticmethod
    def backward(ctx, gradient):
        return -gradient


def copy_head(head, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        copy = deepcopy(head)
        for module in copy.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.reset_running_stats()
        copy.reset_parameters()
    return copy


class Proposed(nn.Module):
    def __init__(self, donor, spec):
        super().__init__()
        self.spec = spec
        self.backbone = nn.Module()
        self.backbone.base = donor.backbone.base
        self.backbone.b1 = donor.backbone.b1
        self.backbone.activation_checkpointing = donor.backbone.activation_checkpointing
        self.heads = copy_head(donor.heads, 1741)
        self.loss_args = donor.loss_kwargs
        self.preprocess_image = donor.preprocess_image.__func__.__get__(self, type(self))
        self.register_buffer("pixel_mean", donor.pixel_mean.detach().clone(), persistent=False)
        self.register_buffer("pixel_std", donor.pixel_std.detach().clone(), persistent=False)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(713)
            nn.init.trunc_normal_(torch.empty(1, 1, 768), std=.02)
            self.view_head = nn.Linear(768, 2, bias=False)
            nn.init.normal_(self.view_head.weight, std=.01)
        if spec["afm"]:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(3713)
                AFM(768)  # Consume the original HAFM stage-1 stream before retaining stage 2.
                self.afm = AFM(768)
        if spec["alignment"]:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(0)
                self.mapper = DualResidualMapper()
            self.f_head = copy_head(donor.heads, 1742)
        if spec["grl"]:
            with torch.random.fork_rng(devices=[]):
                # Independent stream preserves the heads, tokens and mapper across variants.
                torch.random.default_generator.manual_seed(spec["seed"])
                self.view_adv_head = nn.Sequential(nn.Linear(768, 256), nn.ReLU(inplace=True), nn.Linear(256, 2))
        self.banks = {}
        self.proposals = {}
        self.ac_trace = []
        self.forward_trace = []
        self.bank_activity = {}
        self.bank_counts = {}
        self.step = 0
        self.frozen_encoder = ()

    @property
    def device(self):
        return self.pixel_mean.device

    def train(self, mode=True):
        super().train(mode)
        if self.spec["frozen"]:
            base = self.backbone.base
            for layer in (base.patch_embed, base.blocks, base.norm, base.pos_drop, self.backbone.b1):
                layer.eval()
        return self

    def features(self, batch):
        domain = torch.tensor([{"Aerial": 0, "Ground": 1}[v] for v in batch["viewids"]], device=self.device)
        base = self.backbone.base
        patches = base.patch_embed(self.preprocess_image(batch))
        cls = base.cls_token.expand(len(patches), -1, -1)
        view = torch.where(domain[:, None, None] == 0, base.view_token_sky, base.view_token_ground)
        x = torch.cat((cls, view, patches), dim=1) + base.pos_embed
        if base.cam_num > 0:
            x = x + base.sie_xishu * base.sie_embed[batch["camids"].to(self.device)]
        x = base.pos_drop(x)
        self.ac_trace, self.forward_trace = [], []
        for index, layer in enumerate([*base.blocks[:-1], self.backbone.b1], start=1):
            use_ac = self.backbone.activation_checkpointing and self.training and torch.is_grad_enabled()

            def run_block(tokens, module=layer, number=index):
                self.ac_trace.append(number)
                return module(tokens)

            x = checkpoint(run_block, x, use_reentrant=False, preserve_rng_state=True) if use_ac else run_block(x)
            g, v = x[:, 0], x[:, 1]
            if self.spec["afm"]:
                g = mask_stage(g, v, self.afm)
                x = torch.cat((g[:, None], x[:, 1:]), dim=1)
            elif index < 12:
                x = torch.cat(((g-v)[:, None], x[:, 1:]), dim=1)
            self.forward_trace.append(dict(block=index, g=list(g.shape), v=list(v.shape), patch=list(x[:, 2:].shape),
                                           afm=self.spec["afm"], fixed_subtraction=not self.spec["afm"] and index < 12,
                                           checkpoint=use_ac, encoder_training=layer.training))
        h = g if self.spec["afm"] else g-v
        f = self.mapper(h, domain == 0) if hasattr(self, "mapper") else h
        return h, f, v, domain

    def init_banks(self, classes, manifest_sha, run_id):
        if self.spec["alignment"]:
            self.banks = {role: MemoryBank(range(classes), manifest_sha, f"{run_id}:{role}", "A", self.device)
                          for role in ("H", "F")}
            for bank in self.banks.values():
                bank.assert_empty()

    def commit_banks(self, success):
        self.step += int(success)
        for role, bank in self.banks.items():
            bank.accept(self.proposals.get(role), success, self.step, self.bank_activity.get(role))

    def reid(self, head, feature, pid):
        out = head(feature[:, :, None, None], pid)
        ce, tri = self.loss_args["ce"], self.loss_args["tri"]
        return (cross_entropy_loss(out["cls_outputs"], pid, ce["eps"], ce["alpha"]),
                triplet_loss(out["features"], pid, tri["margin"], tri["norm_feat"], tri["hard_mining"]))

    def forward(self, batch):
        h, f, v, domain = self.features(batch)
        if not self.training:
            return f
        pid = batch["targets"].to(self.device)
        h_id, h_triplet = self.reid(self.heads, h, pid)
        terms = dict(H_ID=h_id, H_Triplet=h_triplet, V_CE=.1*F.cross_entropy(self.view_head(v), domain))
        if self.spec["grl"]:
            terms["GRL_CE"] = .1*F.cross_entropy(self.view_adv_head(GradientReverse.apply(h.float())), domain)
        if self.spec["alignment"]:
            if set(self.banks) != {"H", "F"} or self.banks["H"] is self.banks["F"]:
                raise Blocked("Alignment requires two independently initialized banks")
            f_id, f_triplet = self.reid(self.f_head, f, pid)
            args = (pid, batch["viewids"], batch["img_paths"])
            same, hits, ph = intra(h, *args, self.banks["H"])
            inter, _, notes, pf = with_memory(f, *args, "A", self.banks["F"])
            self.proposals = {"H": ph, "F": pf}
            self.bank_activity = {"H": {"memory_active": hits.sum() > 0}, "F": notes}
            self.bank_counts = {"intra_pairs": int(hits.sum()), "cross_view_pids": int(notes["valid_pids"]),
                                "cross_memory_pids": int(notes["memory_pids"])}
            terms.update(H_Intra=.1*same, F_ID=f_id, F_Triplet=f_triplet, F_Inter=.1*inter)
        return terms


def verify_origins(model, converted, frozen):
    weights = torch.load(Path(converted), map_location="cpu", weights_only=True)
    weights = weights.get("model", weights)
    params = dict(model.named_parameters())
    allowed = set()
    origins = {}
    expected = {n.removeprefix("backbone.base.") for n in params if n.startswith(
        ("backbone.base.patch_embed.", "backbone.base.blocks.", "backbone.base.norm."))
        or n in ("backbone.base.pos_embed", "backbone.base.cls_token")}
    if set(weights) != expected:
        raise Blocked(f"Teacher conversion coverage differs: missing={expected-set(weights)} extra={set(weights)-expected}")
    for name, p in params.items():
        key = name.removeprefix("backbone.base.")
        origin = "new/task" if p.requires_grad else "permanently_fixed/task"
        if name.startswith("backbone.b1.0."):
            key = "blocks.11." + name.removeprefix("backbone.b1.0.")
            origin = "pretrained/copied"
        elif name.startswith("backbone.b1.1."):
            key = "norm." + name.removeprefix("backbone.b1.1.")
            origin = "pretrained/copied"
        elif key in expected:
            origin = "pretrained/transformed" if key == "pos_embed" else "pretrained/direct"
        if origin.startswith("pretrained/"):
            t = weights[key]
            if t.shape != p.shape or t.dtype != p.dtype or not torch.equal(t, p.detach().cpu()):
                raise Blocked(f"Teacher tensor differs: {name} <- {key}")
            allowed.add(name)
            if frozen:
                p.requires_grad_(False)
                p.grad = None
        else:
            key = None
        origins[name] = dict(origin=origin, source_key=key, shape=list(p.shape), dtype=str(p.dtype),
                             numel=p.numel(), requires_grad=p.requires_grad, sha256=tensor_hash(p))
    if len([n for n in allowed if n.startswith("backbone.b1.")]) != 14:
        raise Blocked("The copied last Transformer block and norm are incomplete")
    return origins, sorted(allowed)
