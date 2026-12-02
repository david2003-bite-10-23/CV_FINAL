"""PV4 native sampling and official CLIP-DINOiser dense inference."""
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import sys
import types
from unittest.mock import patch
from urllib.request import urlopen

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from visa_workspace.spec import sha

UPSTREAM = "a954aae6fb61f5ff18834e50a0c78a2258cd9afb"
UPSTREAM_URL = f"https://raw.githubusercontent.com/wysoczanska/clip_dinoiser/{UPSTREAM}"
CLIP_REVISION = "7288da5a0d6f0b51c4a2b27c624837a9236d0112"
CLIP_URL = f"https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K/resolve/{CLIP_REVISION}/open_clip_model.safetensors"
CLIP_SHA = "3f25d29d3cc74e1d25d47e0593b4dd0864ced1e9b4d8e486a247ca4502f227f1"
SOURCE = {
    "models/maskclip/maskclip.py": "f2e0a0b27aa85e1b9856e716be48bd9fa06f2c229d0be27949b71766b9ffc45b",
    "models/maskclip/utils/prompt_templates.py": "62a33aa941df434f8a0de9bf5d4b529e75bae3a75b2f68884042a014d048b2aa",
    "models/clip_dinoiser/clip_dinoiser.py": "7472536cb7a93a9864c3c396f4f4ef6d3bb19988ce7b59a0fc30d6915e9d34a4",
    "configs/maskclip.yaml": "1959e737aa3920f7a059b08a0258bf5ba1769e9fd9b537d1826083cb3cf6e478",
    "configs/clip_dinoiser.yaml": "e12b5fe3b889474b7e077cc5088fb146428c0d329c3729cbfdf410df354eff49",
    "checkpoints/last.pt": "82b74dc9f370d68572b5c8024a56dcee301af2c85dbdca4e46c661f3c94d2384",
}
POSITIVE = ("a person", "a human body", "clothing", "a clothing pattern", "a backpack or handbag", "shoes")
NEGATIVE = ("a road", "ground surface", "a building", "vegetation", "background scenery", "a vehicle")
PV4_SHA = "45d45db8033cf85d7cd33d92351da3f4f586f759e3d9faa793cd6baea35d92f7"
CONFIG_SHA = "97e3cbe82d27f884e9c5a7a8711f8c1d2a125ea30a00ed7b9f075b3f2ebc2d7b"
RUN_ID = "af3e142ecd1341419f38f4af3498354f"


def asset(path, url, expected, reuse=None):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".partial")
        if reuse and reuse.is_file() and sha(reuse) == expected:
            shutil.copyfile(reuse, tmp)
        else:
            try:
                with urlopen(url, timeout=30) as source, tmp.open("wb") as target:
                    shutil.copyfileobj(source, target)
            except OSError as exc:
                raise RuntimeError(f"Download failed for {url}. Place the verified file at {path}: {exc}") from exc
        if sha(tmp) != expected:
            raise ValueError(f"Downloaded asset SHA256 mismatch: {path.name}")
        tmp.replace(path)
    if sha(path) != expected:
        raise ValueError(f"Existing asset SHA256 mismatch: {path}")
    return path


def clip_asset(path, dependency_path):
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        if dependency_path.is_dir() and str(dependency_path) not in sys.path:
            sys.path.insert(0, str(dependency_path))
        try:
            downloaded = Path(hf_hub_download("laion/CLIP-ViT-B-16-laion2B-s34B-b88K",
                "open_clip_model.safetensors", revision=CLIP_REVISION, local_dir=path.parent, token=False))
        except Exception as exc:
            raise RuntimeError(f"Cannot obtain the official OpenCLIP weights ({type(exc).__name__}). "
                               f"Download {CLIP_URL} to {path}. Required SHA256 {CLIP_SHA}.") from exc
        return asset(path, CLIP_URL, CLIP_SHA, reuse=downloaded)
    return asset(path, CLIP_URL, CLIP_SHA)


def pv4(workspace, weight, config_path, device):
    from fastreid.config import CfgNode, get_cfg
    from fastreid.modeling import build_model
    from safetensors.torch import load_file
    from fastreid.data.transforms import build_transforms

    directory = workspace/".local/cargo-clustering/weights/C04"
    hf = json.loads((directory/"hf.json").read_text(encoding="utf-8"))
    provenance = json.loads((directory/"provenance.json").read_text(encoding="utf-8"))
    if (hf["experiment_id"], hf["epoch"], hf["run_id"], hf["sha256"],
            hf["lock"]["identity"]) != ("C-F-PV4", 120, RUN_ID, PV4_SHA, provenance["identity"]):
        raise ValueError("Wrong PV4 E120 provenance")
    url = f"https://huggingface.co/{hf['repo_id']}/resolve/{hf['revision']}/{hf['path']}"
    asset(weight, url, PV4_SHA)
    if sha(config_path) != CONFIG_SHA:
        raise ValueError("Native PV4 configuration SHA mismatch")
    cfg = get_cfg()
    cfg.set_new_allowed(True)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    cfg.merge_from_other_cfg(CfgNode(raw, new_allowed=True))
    cfg.MODEL.BACKBONE.PRETRAIN = False
    cfg.MODEL.BACKBONE.PRETRAIN_PATH = ""
    cfg.MODEL.HEADS.NUM_CLASSES = hf["lock"]["identity"]["num_classes"]
    cfg.MODEL.DEVICE = "cpu"
    cfg.DATASETS.TESTS = ()
    cfg.freeze()
    if cfg.INPUT.CROP.ENABLED or cfg.INPUT.AUTOGAMMA.ENABLED or cfg.TEST.FLIP.ENABLED:
        raise ValueError("Unexpected PV4 geometry or photometric transform")
    model = build_model(cfg)
    model.load_state_dict(load_file(str(weight)), strict=True)
    model.eval().requires_grad_(False).to(device)
    b = model.backbone
    p = b.base.patch_embed
    conv = p.proj
    if (b.top_k, b.gtop_k, p.num_patches, conv.dilation, getattr(b, "workspace_e6", False),
            cfg.MODEL.BACKBONE.GRAPH_PER_QUERY) != (2, 64, 210, (1, 1), False, False):
        raise ValueError("Unexpected native PV4 selector.")
    if [len(b.share_experts), len(b.sky_experts), len(b.ground_experts)] != [4,4,4]:
        raise ValueError("Unexpected PV4 expert counts")
    geometry = dict(size=list(p.img_size), grid=[p.num_y,p.num_x], kernel=list(conv.kernel_size),
                    stride=list(conv.stride), padding=list(conv.padding), patches=p.num_patches,
                    order="row-major", indices="zero-based")
    metadata = dict(hf=hf, historical=provenance["external"], native_config=raw,
                    config_sha=CONFIG_SHA, preprocessing=str(build_transforms(cfg, is_train=False)),
                    normalization={"mean": list(cfg.MODEL.PIXEL_MEAN), "std": list(cfg.MODEL.PIXEL_STD)})
    return model, build_transforms(cfg, is_train=False), geometry, metadata


def collect_selector(model, batch, grid, check=False):
    original = torch.Tensor.topk
    code = type(model.backbone).forward.__code__

    def execute(capture_scores):
        records = []
        def observe(tensor, *args, **kwargs):
            output = original(tensor, *args, **kwargs)
            if (sys._getframe(1).f_code is code and tensor.ndim == 2
                    and tensor.shape[-1] == grid["patches"] and output.indices.shape[-1] == 64):
                records.append((tensor.detach().clone() if capture_scores else None, output.indices.detach().clone()))
            return output
        with patch.object(torch.Tensor, "topk", observe):
            embeddings = model(dict(batch, images=batch["images"].clone()))
        if len(records) != 2:
            raise ValueError("Expected exactly two native first-stage Top-64 calls (INV, SPE)")
        return embeddings, records

    actual, records = execute(True)
    if actual.ndim != 2 or not actual.isfinite().all():
        raise ValueError("Invalid native output")
    if check:
        baseline = model(dict(batch, images=batch["images"].clone()))
        _, indices_only = execute(False)
        if not torch.equal(actual, baseline) or not all(torch.equal(x[1], y[1])
                for x, y in zip(records, indices_only, strict=True)):
            raise ValueError("Native hook parity check failed")
        for score, selected in records:
            if not torch.equal(original(score, 64, dim=-1).indices, selected):
                raise ValueError("Native indices changed when rechecking exact Top-64")
    cosine = torch.stack([r[0] for r in records], 1).cpu().float().numpy()
    native = torch.stack([r[1] for r in records], 1).cpu().numpy()
    return cosine, native


def source_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def dense_model(cache, dependency_path, clip_path, device):
    """Load official model modules with only the inference-relevant registry and resize adapters."""
    if dependency_path.is_dir():
        sys.path.insert(0, str(dependency_path))
    try:
        import open_clip
        from omegaconf import OmegaConf
    except ImportError as exc:
        raise RuntimeError(f"Install isolated CLIP-DINOiser inference dependencies in {dependency_path}") from exc
    clip_version = version("open_clip_torch")
    if clip_version != "2.24.0":
        raise ValueError("Expected official OpenCLIP 2.24.0")
    vendor = cache/"official"
    for name, checksum in SOURCE.items():
        asset(vendor/name, f"{UPSTREAM_URL}/{name}", checksum, cache/Path(name).name)
    weight = clip_asset(clip_path, dependency_path)
    state = torch.load(vendor/"checkpoints/last.pt", map_location="cpu", weights_only=True)
    names = ("models", "models.maskclip", "models.maskclip.utils", "models.clip_dinoiser", "mmseg", "mmseg.ops", "models.builder")
    modules = {name: types.ModuleType(name) for name in names}
    registry = {}
    def register_module():
        def register(cls):
            registry[cls.__name__] = cls
            return cls
        return register
    def build(config, class_names):
        cfg = OmegaConf.to_container(config, resolve=True)
        return registry[cfg.pop("type")](class_names=class_names, **cfg)
    modules["models.builder"].MODELS = types.SimpleNamespace(register_module=register_module)
    modules["models.builder"].build_model = build
    modules["mmseg.ops"].resize = F.interpolate
    from open_clip import factory
    from safetensors.torch import load_file

    native_factory = open_clip.create_model_from_pretrained
    def locked_state(checkpoint_path, map_location="cpu"):
        if Path(checkpoint_path).resolve() != weight.resolve():
            raise ValueError("Unexpected OpenCLIP checkpoint path")
        return load_file(str(weight), device=map_location)

    def locked_factory(variant, pretrained):
        if (variant, pretrained) != ("ViT-B-16", "laion2b_s34b_b88k"):
            raise ValueError("Official OpenCLIP variant or weights changed")
        return native_factory(variant, pretrained=pretrained)
    cwd = Path.cwd()
    try:
        with (patch.dict(sys.modules, modules),
              patch.object(open_clip, "create_model_from_pretrained", locked_factory),
              patch.object(factory, "download_pretrained", lambda *a, **kw: str(weight)),
              patch.object(factory, "load_state_dict", locked_state)):
            os.chdir(vendor)
            source_module("models.maskclip.utils.prompt_templates", vendor/"models/maskclip/utils/prompt_templates.py")
            source_module("models.maskclip.maskclip", vendor/"models/maskclip/maskclip.py")
            source_module("models.clip_dinoiser.clip_dinoiser", vendor/"models/clip_dinoiser/clip_dinoiser.py")
            config = OmegaConf.load(vendor/"configs/clip_dinoiser.yaml")
            net = build(config.model, list(POSITIVE+NEGATIVE))
    finally:
        os.chdir(cwd)
    expected = {n for n in net.state_dict() if n.startswith(("obj_proj.", "bkg_decoder."))}
    if set(state["model_state_dict"]) != expected:
        raise ValueError("The official checkpoint lacks a learned inference convolution")
    report = net.load_state_dict(state["model_state_dict"], strict=False)
    if report.unexpected_keys or set(report.missing_keys) != set(net.state_dict())-expected:
        raise ValueError("Unexpected CLIP-DINOiser checkpoint differences")
    net.apply_found = False  # Official custom-label demo path without an explicit background class.
    net.eval().requires_grad_(False).to(device)
    return net, dict(commit=UPSTREAM, sources=SOURCE, checkpoint_url=f"{UPSTREAM_URL}/checkpoints/last.pt",
                     checkpoint_epoch=state["epoch"], clip_url=CLIP_URL, clip_revision=CLIP_REVISION,
                     clip_sha=CLIP_SHA, variant="ViT-B-16 laion2b_s34b_b88k", open_clip=clip_version,
                     preprocessing=str(net.clip_backbone.clip_T), dense_stride=net.vit_patch_size,
                     pretraining="CLIP LAION-2B; CLIP-DINOiser heads ImageNet (official README)",
                     source_license="Apache-2.0 (official code); separate pretrained-weight terms apply",
                     logit_scale=100, templates="official MaskClipHead ImageNet templates, exact supplied concepts",
                     background_filter=False)


def dense_logits(net, images, check=False):
    native_softmax = F.softmax
    records = []
    head_code = type(net.clip_backbone.decode_head).cls_seg.__code__
    def observe(x, *args, **kwargs):
        result = native_softmax(x, *args, **kwargs)
        if sys._getframe(1).f_code is head_code:
            records.append(x.detach())
        return result
    with patch.object(F, "softmax", observe):
        probability = net(images)
    if len(records) != 2 or records[-1].shape != probability.shape:
        raise ValueError("Official class logits were not observed after learned pooling")
    if check and not torch.equal(probability, native_softmax(records[-1], dim=1)):
        raise ValueError("Dense logits do not recreate official class softmax")
    return records[-1]
