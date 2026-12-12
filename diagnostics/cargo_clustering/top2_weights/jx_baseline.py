"""Pinned CARGO M01 JX8 E120 assets and baseline-compatible loading."""
from inputs import WORK, fetch
from visa_workspace.spec import read, sha

CID = "C-R0"
RUN = "242b146640844582b79d845f8c9f98cd"
REV = "030d9302434ea9aab1dad4126102c780331e6e57"
SHA = "79ed8d316757aa1e1cca3f21cd7b920d0001ffb6e11b18d685bc9a1176af39d0"
JX_INIT = "80ecf9dd5e3a58895e959af554c5666c4e7b4da4410de4f1f2b0025e93435d8c"
ARCHIVE = "ef6d712a4c2e110c9921faa0854a75b8e7840ead"
SOURCE = "wyw211/cv-final-project@22ff906c28c63144d382c160d097b0de6f4f0510"
WEIGHT_PATH = f"CARGO/M01/{RUN}/model.safetensors"
FILES = {
    "hf.json": "96cb0a9eebaa78a1a59a4993308ce278acf69313a24940a2134b5bf288b076d4",
    "provenance.json": "dba240a5a4471338bc08dbfb0fe68fef4e474e3c93edb44c89a6b522585c685f",
    "resolved.yaml": "3e2eb23e16f456c6fa5cbbfd9682b6877c73cd62a3ebc24d9d7db9e063b9d6e4",
    "optimizer_groups.json": "11d09b4b64dc8c3f0436194d93e69bf8627023695189fdab196dd5a3f6644ed7",
    "model.safetensors": SHA,
}


def assets(allow_download):
    folder = WORK/"weights"/CID
    hub = f"https://huggingface.co/WYW211/visa-agreid/resolve/{REV}/{WEIGHT_PATH}"
    archive = f"https://raw.githubusercontent.com/david2003-bite-10-23/CV_FINAL/{ARCHIVE}/results/runs/{CID}/{RUN}"
    if allow_download:
        for name, expected in FILES.items():
            fetch(hub if name=="model.safetensors" else f"{archive}/{name}",folder/name,expected)
    missing = [name for name in FILES if not (folder/name).is_file()]
    if missing:
        raise FileNotFoundError(f"C-R0 pinned assets missing: {', '.join(missing)}. Use --allow-extract --allow-download.")
    for name, expected in FILES.items():
        if sha(folder/name)!=expected:
            raise ValueError(f"C-R0 pinned SHA differs: {name}")
    return folder


def inventory(folder, split):
    import yaml
    from fastreid.config import get_cfg, CfgNode

    config_path = folder/"resolved.yaml"
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    hf, provenance = (read(folder/name) for name in ("hf.json","provenance.json"))
    lock = hf["lock"]
    own = lock["identity"]
    if ((hf["sha256"],hf["path"],hf["revision"],lock["epoch"],lock["step"]) !=
        (SHA,WEIGHT_PATH,REV,120,24000) or own != provenance["identity"] or
        (own["id"],own["run_id"],own["init_weight_sha"],own["code_sha"],own["num_classes"]) !=
        (CID,RUN,JX_INIT,SOURCE,2500) or own["manifest_sha"]!=split["formal_train_sha"]):
        raise ValueError("C-R0 checkpoint/source/split identity does not match the research lock")
    cfg = get_cfg()
    cfg.set_new_allowed(True)
    cfg.merge_from_other_cfg(CfgNode(raw,new_allowed=True))
    b = cfg.MODEL.BACKBONE
    actual = (b.NAME,b.EXPERTS,b.TOP_K,b.PROMPT_LEN,b.PROMPT_DEPTH,b.GRAPH_TOP_K,b.ROUTER_INPUT,
              b.EXPERT_KV,b.MOE_BALANCE_LOSS,b.ROUTER_NOISE_STD,cfg.SOLVER.MAX_EPOCH,cfg.SOLVER.WARMUP_ITERS,
              cfg.SOLVER.IMS_PER_BATCH,cfg.DATALOADER.NUM_INSTANCE,list(cfg.INPUT.SIZE_TEST))
    required = ("build_multiview_vit_backbone_ViSA",8,2,16,2,64,"view","global","official",0.,120,2000,256,4,[256,128])
    if actual!=required or cfg.INPUT.CROP.ENABLED or cfg.INPUT.AUTOGAMMA.ENABLED:
        raise ValueError(f"C-R0 resolved baseline or eval transform mismatch: {actual}")
    if cfg.MODEL.FREEZE_LAYERS or cfg.SOLVER.FREEZE_ITERS:
        raise ValueError("C-R0 parameters are unexpectedly frozen")
    groups = read(folder/"optimizer_groups.json")
    lr = {name: g["lr"] for g in groups for name in g["names"]
          if name in ("backbone.base.view_token_sky","backbone.base.view_token_ground")}
    if len(lr)!=2 or len(set(lr.values()))!=1:
        raise ValueError("C-R0 actual View Token optimizer groups differ")
    cfg.MODEL.BACKBONE.PRETRAIN=False
    cfg.MODEL.BACKBONE.PRETRAIN_PATH=""
    cfg.MODEL.DEVICE="cpu"
    cfg.DATASETS.TESTS=()
    cfg.freeze()
    record = dict(checkpoint=CID,model="CARGO M01 JX8 (ViT-B/16)",experts=8,top_k=2,epoch=120,
        checkpoint_sha=SHA, config_sha=FILES["resolved.yaml"], revision=REV,
        source_commit=SOURCE, initialization="JX ViT-B/16", initialization_sha=JX_INIT,
        training_sha=own["manifest_sha"], compliance="CHECKED",interpretation="CARGO_BASELINE",
        view_token_lr=next(iter(lr.values())),view_token_lr_evidence="optimizer_groups; JX baseline",
        warnings=[], schedule_epochs=120,checkpoint_public_path=WEIGHT_PATH,source_metadata_sha=FILES,
        evaluation_transform=dict(size=actual[-1],pixel_mean=list(cfg.MODEL.PIXEL_MEAN),pixel_std=list(cfg.MODEL.PIXEL_STD)))
    return record,cfg


def model_from(folder,cfg):
    from fastreid.modeling import build_model
    from safetensors.torch import load_file
    model=build_model(cfg)
    model.load_state_dict(load_file(str(folder/"model.safetensors")),strict=True)
    b=model.backbone
    namespaces=(b.share_router,b.sky_router,b.ground_router)
    if ([r.gate.out_features for r in namespaces]!=[8]*3
            or any(r.top_k!=2 or getattr(r,"workspace_e7",False) for r in namespaces)
            or getattr(b,"workspace_e6",False) or b.base.patch_embed.num_patches!=210):
        raise ValueError("C-R0 actual model dimensions or routing differ")
    return model.eval()
