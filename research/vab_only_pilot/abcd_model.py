"""Read-only hooks and scoped subtraction interventions for the E20 VAB."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from torch.nn import functional as F

KINDS = ("g", "v", "G", "Pmean", "Pmax", "Patt")
LAYERS = tuple(range(1, 13))
INTERVENTIONS = {"C03": (12,), "C04": (), "C01": tuple(range(1, 7)), "C02": tuple(range(7, 13))}


def blocks(model):
    base = model.backbone.base
    active = [*base.blocks[:-1], model.backbone.b1[0]]
    if len(active) != 12 or not base.local_feat or not base.inner_sub:
        raise ValueError("Unexpected active VAB block or subtraction profile")
    return active


def attention_rows(weights):
    weights = weights[:, :, :2, 2:].float()
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-30)


@contextmanager
def intervention(model, enabled):
    base = model.backbone.base
    indices = {id(blk): layer for layer, blk in enumerate(base.blocks[:-1], 1)}
    def run(block, x):
        result = block(x)
        if indices[id(block)] in enabled:
            result[:, 0] = result[:, 0] - result[:, 1]
        return result
    with patch.object(base, "_run_block", run):
        yield


def extract(model, batch, *, attention=True, audit=False, heat_indices=()):
    features, stats, head_stats, heatmaps = {}, [], [], {}
    rows, checks = {}, []
    active = blocks(model)
    def take(layer, tokens):
        if tokens.shape[1:] != (212, 768):
            raise ValueError(f"Unexpected token shape {tuple(tokens.shape)} at layer {layer}")
        g, v, patches = tokens[:, 0].float(), tokens[:, 1].float(), tokens[:, 2:].float()
        for key, val in (("g", g),("v", v),("G",g-v),("Pmean",patches.mean(1)),("Pmax",patches.amax(1))):
            features[f"{key}{layer:02}"] = val.clone()
        if not attention:
            return
        p = rows.pop(layer)
        mean = p.mean(1)
        features[f"Patt{layer:02}"] = (mean[:, 0, :, None] * patches).sum(1)
        ent = -(p*p.clamp_min(1e-30).log()).sum(-1) / torch.as_tensor(p.shape[-1], device=p.device).log()
        cos = F.cosine_similarity(p[:, :, 0], p[:, :, 1], dim=-1)
        overlaps = []
        for k in (10,30):
            inds = p.topk(min(k,p.shape[-1]),dim=-1).indices
            overlaps.append((inds[:,:,0,:,None]==inds[:,:,1,None,:]).any(-1).float().mean(-1))
        stats.append(torch.stack((ent[:,:,0],ent[:,:,1],cos,*overlaps),dim=-1))
        normal = F.normalize(p,dim=-1).transpose(1,2)  # B, token, head, patch
        head_stats.append(normal @ normal.transpose(-1,-2))
        if layer in (3,6,9,12) and heat_indices:
            heatmaps[layer] = mean[list(heat_indices)]

    def observe_attention(layer):
        def hook(_, args):
            rows[layer] = attention_rows(args[0])
        return hook

    def verify_qkv(layer, attn):
        def hook(_, args, output):
            B,N,C = args[0].shape
            q,k,_ = output.reshape(B,N,3,attn.num_heads,C//attn.num_heads).permute(2,0,3,1,4)
            expected = attention_rows(((q[:,:,:2] @ k.transpose(-1,-2))*attn.scale).softmax(-1))
            checks.append((layer, expected))
        return hook

    with ExitStack() as hooks:
        for layer, block in enumerate(active,1):
            if attention:
                hooks.callback(block.attn.attn_drop.register_forward_pre_hook(observe_attention(layer)).remove)
                if audit:
                    hooks.callback(block.attn.qkv.register_forward_hook(verify_qkv(layer,block.attn)).remove)
            endpoint = model.backbone.b1[1] if layer == 12 else block
            if audit and attention:
                def verify(_, args, output, layer=layer):
                    idx, predicted = checks.pop()
                    if idx != layer:
                        raise ValueError("Attention hook order differs")
                    torch.testing.assert_close(predicted,rows[layer],rtol=2e-4,atol=2e-6)
                hooks.callback(endpoint.register_forward_hook(verify).remove)
            hooks.callback(endpoint.register_forward_hook(lambda _, args, output, layer=layer:take(layer,output)).remove)
        native = model(batch)
    torch.testing.assert_close(features["G12"],native,rtol=0,atol=0)
    return features,stats,head_stats,heatmaps
