"""Resolve a formal run from its dataset-native PV8 donor and v3 E0 rules."""
from fastreid.utils.env import seed_all_rng
from ..model import build
from ..settings import Blocked
from ..spec import CONCAT_SPECS, SPECS
from ..final_v3.model import verify_origins
from ..final_v3.runtime import v3_resolved
from ..final_v3.trainer import V3Trainer
from .model import Proposed1536


def locked_model(spec, weight, classes, device, workers):
    if spec != CONCAT_SPECS.get(spec["id"]):
        raise Blocked("Unregistered or modified 1536D model spec")
    donor_spec = SPECS[f"{spec['id'][0]}-F-PV8"]
    cfg = v3_resolved(spec,weight,device,workers,classes)
    donor_cfg = cfg.clone()
    donor_cfg.defrost()
    donor_cfg.MODEL.DEVICE = "cpu"
    donor_cfg.freeze()
    if not (cfg.MODEL.HEADS.WITH_BNNECK and cfg.MODEL.HEADS.POOL_LAYER=="Identity"
            and cfg.MODEL.HEADS.NORM=="BN" and cfg.MODEL.HEADS.EMBEDDING_DIM==0
            and cfg.MODEL.HEADS.NECK_FEAT=="before"):
        raise Blocked("Native EmbeddingHead contract differs")
    seed_all_rng(spec["seed"])
    model = Proposed1536(build(donor_spec,donor_cfg),spec)
    origins,encoder = verify_origins(model,weight,spec["frozen"])
    model.frozen_encoder = encoder if spec["frozen"] else []
    return model.to(device),cfg,origins,encoder


class ConcatTrainer(V3Trainer):
    def build_model(self,cfg):
        model,_,self.origins,self.encoder = locked_model(self.spec,cfg.MODEL.BACKBONE.PRETRAIN_PATH,
            cfg.MODEL.HEADS.NUM_CLASSES,cfg.MODEL.DEVICE,cfg.DATALOADER.NUM_WORKERS)
        return model
