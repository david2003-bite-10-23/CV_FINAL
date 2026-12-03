"""VAB-only control derived from the locked historical PV4 implementation."""
import ast
import inspect
import textwrap

import torch
from torch import nn

from fastreid.modeling.backbones import vision_transformer_multiview_ViSA as backbone
from fastreid.modeling.meta_arch import baseline_multi_view_ViSA as meta


def historical_method(method, keep, name):
    """Compile only the shared statements of a verified historical method."""
    node = ast.parse(textwrap.dedent(inspect.getsource(method))).body[0]
    node.decorator_list = []
    node.name = name
    node.body = keep(node.body)
    code = compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                   inspect.getsourcefile(method), "exec")
    namespace = {}
    exec(code, method.__globals__, namespace)
    return namespace[name]


def backbone_init(body):
    end = next(i for i, stmt in enumerate(body)
               if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == "self.b1")
    assert ast.unparse(body[0]) == "super().__init__()"
    body[0] = ast.parse("nn.Module.__init__(self)").body[0]
    return body[:end + 1]


def vab_forward(body):
    end = next(i for i, stmt in enumerate(body)
               if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == "view_features")
    return body[:end + 1] + ast.parse(
        "return global_features.reshape(B, -1, 1, 1), view_features.reshape(B, -1, 1, 1)").body


def global_losses(body):
    original = [stmt for stmt in ast.walk(ast.Module(body=body, type_ignores=[]))
                if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == "self.use_visa"]
    assert len(original) == 2
    for stmt in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(stmt, ast.If):
            stmt.body = [child for child in stmt.body if child not in original]
    return [stmt for stmt in body
            if not (isinstance(stmt, ast.Assign) and
                    any(ast.unparse(target).startswith("local_") for target in stmt.targets))]


# These methods reuse exactly the pinned transformer prefix and native loss expressions.
init_backbone = historical_method(backbone.Vision_Transformer_ViSA.__init__, backbone_init, "init_backbone")
g_v = historical_method(backbone.Vision_Transformer_ViSA.forward, vab_forward, "g_v")
losses = historical_method(meta.Baseline_multiview_ViSA.losses, global_losses, "vab_losses")


class VABBackbone(nn.Module):
    __init__ = init_backbone
    forward = g_v


def inputs(model, batch):
    views = batch["viewids"]
    camera = batch["camids"]
    view = torch.tensor([0 if value == "Aerial" else 1 for value in views], device=camera.device)
    return model.preprocess_image(batch), camera, view


def old_g02(model, batch):
    g, v = g_v(model.backbone, *inputs(model, batch))
    return (g - v).flatten(1)


class VABOnly(nn.Module):
    preprocess_image = meta.Baseline_multiview_ViSA.preprocess_image

    def __init__(self, cfg, fresh_reference):
        super().__init__()
        if fresh_reference.pcl_weight or tuple(cfg.MODEL.LOSSES.NAME) != ("CrossEntropyLoss", "TripletLoss"):
            raise ValueError("The historical shared loss contract changed")
        self.backbone = VABBackbone(cfg)
        self.heads = meta.build_heads(cfg)
        view_cfg = cfg.clone()
        view_cfg.defrost()
        view_cfg.MODEL.HEADS.NUM_CLASSES = 2
        self.view_heads = meta.build_heads(view_cfg)
        self.loss_kwargs = fresh_reference.loss_kwargs
        self.register_buffer("pixel_mean", fresh_reference.pixel_mean.clone(), persistent=False)
        self.register_buffer("pixel_std", fresh_reference.pixel_std.clone(), persistent=False)
        fresh_state = fresh_reference.state_dict()
        self.load_state_dict({key:fresh_state[key] for key in self.state_dict()}, strict=True)

    def forward(self, batch):
        g, v = self.backbone(*inputs(self, batch))
        invariant = g - v
        if not self.training:
            return invariant.flatten(1)
        targets = batch["targets"]
        targets_view = torch.tensor([int(view == "Aerial") for view in batch["viewids"]],
                                    device=targets.device, dtype=torch.long)
        if targets.sum() < 0:
            targets.zero_()
        outputs = self.heads(invariant, targets)
        # Historical second pass updates the same BN's running state, although
        # its logits/features do not contribute to the native loss.
        outputs_global = self.heads(g, targets)
        outputs_view = self.view_heads(v, targets_view)
        return losses(self, outputs, outputs_global, None, outputs_view, targets, targets_view)
