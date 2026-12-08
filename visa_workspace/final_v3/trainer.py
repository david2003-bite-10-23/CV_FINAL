"""Native Trainer adapter. Formal execution remains subject to v3 receipts."""
from ..settings import Blocked
from ..spec import put, read
from ..train import Trainer
from .model import Proposed
from .runtime import check_fixed, locked_model, verify_optimizer


class AlignmentState:
    def __init__(self, model):
        self.model = model

    def state_dict(self):
        return dict(step=self.model.step, banks={k: bank.state_dict() for k, bank in self.model.banks.items()})

    def load_state_dict(self, state):
        if set(state["banks"]) != set(self.model.banks):
            raise Blocked("Resume does not match the v3 alignment branch configuration")
        for name, bank in self.model.banks.items():
            bank.restore(state["banks"][name], state["step"])
        self.model.step = state["step"]


class V3Trainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(self.model, Proposed) and self.spec["alignment"]:
            self.model.init_banks(self.data["identities"], self.data["sha256"], self.identity["run_id"])
            self.checkpointer.checkpointables["alignment_state"] = AlignmentState(self.model)
            self.optimizer.register_step_post_hook(lambda *_: self.model.commit_banks(True))

    def build_model(self, cfg):
        model, _, self.origins, self.encoder = locked_model(self.spec, cfg.MODEL.BACKBONE.PRETRAIN_PATH,
            cfg.MODEL.HEADS.NUM_CLASSES, cfg.MODEL.DEVICE, cfg.DATALOADER.NUM_WORKERS)
        return model

    def build_optimizer(self, cfg, model):
        opt, wrapper, self.optimizer_groups = verify_optimizer(model, cfg, self.spec, self.origins)
        for filename, data in (("parameter_origin_manifest.json", self.origins),
                               ("optimizer_groups.json", self.optimizer_groups)):
            path = self.folder/filename
            if path.exists() and read(path) != data:
                raise Blocked(f"Resume evidence differs: {filename}")
            if not path.exists():
                put(path, data)
        return opt, wrapper

    def check_frozen(self):
        super().check_frozen()
        check_fixed(self.model, self.origins)
