"""Isolated train-only worker using the pinned FastReID solver and sampler."""
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import is_zipfile
import gc
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from fastreid.data import build as data_build
from fastreid.data.common import CommDataset
from fastreid.data.samplers import NaiveIdentitySampler
from fastreid.data.transforms import build_transforms
from fastreid.engine import DefaultTrainer, hooks
from fastreid.engine.train_loop import TrainerBase
from fastreid.utils.env import seed_all_rng
from fastreid.utils.events import EventStorage

from .datasets import train_manifest
from .model import build, frozen_names, hash_parameters, optimizer_evidence, resolved, routers
from .registry import now, process
from .run_identity import training_revision
from .settings import Blocked, inputs, research_lock
from .spec import ROOT, digest, put, read, sha

def save_checkpoint(checkpointer, folder, epoch, step, identity, sampler_seed, frozen):
    name = f"E{epoch:03d}"
    path = folder / f"{name}.pth"
    if path.exists():
        raise Blocked("Refusing to replace an existing checkpoint")
    previous_dir = checkpointer.save_dir
    with TemporaryDirectory(prefix=".checkpoint-", dir=folder) as pending_dir:
        pending = Path(pending_dir) / path.name
        checkpointer.save_dir = pending_dir
        try:
            checkpointer.save(name, epoch=epoch, step=step, identity=identity,
                              sampler_seed=sampler_seed, frozen=frozen)
        finally:
            checkpointer.save_dir = previous_dir
        if not is_zipfile(pending):
            raise Blocked("New checkpoint is missing or unreadable")
        # A checkpoint becomes visible to resume only after its manifest exists.
        put(path.with_suffix(".manifest.json"), dict(sha256=sha(pending), epoch=epoch, step=step,
                                                     frozen=frozen, identity=identity))
        os.replace(pending, path)
    checkpointer.tag_last_checkpoint(path.name)
    for previous in folder.glob("E[0-9][0-9][0-9].pth"):
        if previous.stem >= name:
            continue
        manifest = previous.with_suffix(".manifest.json")
        metadata = read(manifest, {})
        if metadata.get("identity") == identity and metadata.get("epoch") == int(previous.stem[1:]):
            previous.unlink()
            manifest.unlink()

class ReplaySampler(NaiveIdentitySampler):
    consumed = 0

    def __iter__(self):
        sampler = super().__iter__()
        # Replay the same index stream while keeping the saved augmentation RNG.
        numpy = np.random.get_state()
        try:
            for _ in islice(sampler, self.consumed):
                pass
        finally:
            if self.consumed:
                np.random.set_state(numpy)
        yield from sampler

def seed_worker(worker_id):
    # Each worker's augmentation RNG derives from the loader's fixed generator and its worker id.
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    import random
    random.seed(seed)

class SyncLoader(DataLoader):
    def __init__(self, local_rank, **kwargs):
        # num_workers=0 keeps augmentation RNG in the checkpointed main process (bit-exact resume).
        # With workers, the sampler index stream is still replayed exactly, but the workers'
        # augmentation RNG restarts from the fixed generator after a resume.
        workers = int(kwargs.get("num_workers", 0))
        kwargs.update(num_workers=workers, pin_memory=False, generator=torch.Generator().manual_seed(0))
        if workers:
            kwargs.update(persistent_workers=True, worker_init_fn=seed_worker)
        super().__init__(**kwargs)
        self.device = torch.device("cuda", local_rank)

    def __iter__(self):
        for batch in super().__iter__():
            yield {name: value.to(self.device) if torch.is_tensor(value) else value
                   for name, value in batch.items()}

    def shutdown(self):
        pass

@contextmanager
def device_writer():
    path = ROOT / ".local" / "gpu_writer.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    windows = os.name=="nt"
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if windows:
        flags |= os.O_TEMPORARY | os.O_NOINHERIT
    try:
        fd = os.open(path, flags)
    except (FileExistsError,PermissionError) as exc:
        if not path.exists():
            raise
        raise Blocked("Local workspace GPU writer lock is occupied") from exc
    try:
        os.write(fd, str(os.getpid()).encode())
        yield
    finally:
        os.close(fd)
        if not windows:
            path.unlink()

def add_log(path, row):
    import json
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")

def recover_log(folder, epoch):
    import json
    path = folder/"train.jsonl"
    if not path.exists():
        if epoch:
            raise Blocked("Checkpoint exists but the original training log is missing")
        return
    original = path.read_bytes()
    lines = original.splitlines(keepends=True)
    valid = []
    for line in lines[:epoch]:
        row = json.loads(line)
        if row.get("epoch") != len(valid)+1:
            raise Blocked("Training log does not match the checkpoint boundary")
        valid.append(line)
    if len(valid) != epoch:
        raise Blocked("Training log ends before the checkpoint boundary")
    if len(lines) == len(valid):
        return
    # Preserve epochs replayed after interruption, including a partial last line.
    archived = folder/"attempts"/f"train-before-resume-{digest(original.hex())[:16]}.jsonl"
    archived.parent.mkdir(parents=True, exist_ok=True)
    if not archived.exists():
        with archived.open("xb") as stream:
            stream.write(original)
    pending = path.with_suffix(".resume.tmp")
    pending.write_bytes(b"".join(valid))
    os.replace(pending, path)

class Trainer(DefaultTrainer):
    def __init__(self, cfg, spec, data, root, folder, identity, heartbeat=None, progress=None, depth_db=None):
        self.spec, self.data, self.root = spec, data, root
        self.folder, self.identity, self.heartbeat = folder, identity, heartbeat
        self.progress = progress
        self.depth_db = depth_db
        super().__init__(cfg)
        if self.iters_per_epoch != data["steps_per_epoch"]:
            raise Blocked("Trainer steps differ from locked manifest")
        self.pinned = frozen_names(self.model) if spec["frozen"] else []
        self.pinned_hash = hash_parameters(self.model, self.pinned)
        if set(self.pinned) & {name for group in self.optimizer_groups for name in group["names"]}:
            raise Blocked("Frozen parameter appeared in the optimizer")
        self.frozen_evidence = dict(sha256=self.pinned_hash, parameters={
            name: list(p.shape) for name, p in self.model.named_parameters() if name in self.pinned},
            excluded_from_optimizer=True)
        if self.pinned:
            proof = self.folder/"frozen_parameters.json"
            if proof.exists() and read(proof) != self.frozen_evidence:
                raise Blocked("Frozen encoder evidence differs from the original run")
            if not proof.exists():
                put(proof, self.frozen_evidence)

    def build_model(self, cfg):
        return build(self.spec, cfg)

    def build_optimizer(self, cfg, model):
        optimizer, wrapper = super().build_optimizer(cfg, model)
        self.optimizer_groups = optimizer_evidence(cfg, model, optimizer, wrapper)
        proof = self.folder/"optimizer_groups.json"
        if proof.exists() and read(proof) != self.optimizer_groups:
            raise Blocked("Optimizer groups differ from the original run")
        if not proof.exists():
            put(proof, self.optimizer_groups)
        return optimizer, wrapper

    def build_train_loader(self, cfg):
        if cfg.DATASETS.TESTS or cfg.DATASETS.COMBINEALL:
            raise Blocked("Training config enables official test data")
        tensors = [(str(self.root / file), pid, cam, view) for file, pid, cam, view in self.data["rows"]]
        transform = build_transforms(cfg, is_train=True)
        if self.spec.get("dmgf"):
            from .dmgf_depth import DepthDataset
            data = DepthDataset(tensors, transform, self.depth_db, self.root, relabel=True)
        else:
            data = CommDataset(tensors, transform, relabel=True)
        self.sampler = ReplaySampler(data.img_items, self.spec["batch"], self.spec["instances"], seed=self.spec["seed"])
        return data_build.build_reid_train_loader(data, sampler=self.sampler, total_batch_size=self.spec["batch"],
                                                 num_workers=cfg.DATALOADER.NUM_WORKERS)

    def build_hooks(self):
        return [hook for hook in super().build_hooks()
                if not isinstance(hook, (hooks.EvalHook, hooks.PeriodicCheckpointer, hooks.PeriodicWriter))]

    def check_frozen(self):
        if self.pinned and (self.pinned_hash != hash_parameters(self.model, self.pinned)
                            or any(p.grad is not None for name, p in self.model.named_parameters() if name in self.pinned)):
            raise Blocked("Frozen encoder changed or received gradients")

    def restore(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        epoch = state.get("epoch", -1)
        if (state.get("identity") != self.identity or epoch < 1 or epoch > self.spec["epochs"]
                or epoch % self.spec["checkpoint_period"] or state["step"] != epoch * self.iters_per_epoch):
            raise Blocked("Checkpoint training identity or epoch boundary differs")
        self.model.load_state_dict(state["model"], strict=True)
        for key, obj in self.checkpointer.checkpointables.items():
            obj.load_state_dict(state[key])
        self.start_epoch = epoch
        self.sampler._seed = state["sampler_seed"]
        self.sampler.consumed = state["step"] * self.spec["batch"]
        self._trainer._data_loader_iter = iter(self.data_loader)
        self.check_frozen()

    def before_epoch(self):
        super().before_epoch()
        self.losses = []
        self.route_sums = {}
        self.selector_counts = None
        self.start_clock = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        self.progress_clock = self.start_clock
        if self.progress:
            self.report_progress(0, None, 0)

    def report_progress(self, step, loss, elapsed):
        self.progress("progress", model=self.spec["id"], epoch=self.epoch+1, epochs=self.spec["epochs"],
                      step=step, steps=self.iters_per_epoch, loss=loss, elapsed=elapsed)

    def after_step(self):
        super().after_step()
        self.losses.append(float(self.storage.latest()["total_loss"][0]))
        if self.progress:
            current = time.monotonic()
            step = self.iter % self.iters_per_epoch + 1
            if step in (1, self.iters_per_epoch) or current-self.progress_clock >= 1:
                self.report_progress(step, self.losses[-1], current-self.start_clock)
                self.progress_clock = current
        if self.spec["e7"]:
            for name, router in routers(self.model.backbone).items():
                data = getattr(router, "workspace_load", None)
                if data is not None:
                    tensors = [item if torch.is_tensor(item) else data[0].new_tensor(item) for item in data]
                    past = self.route_sums.get(name, [0] * len(tensors))
                    self.route_sums[name] = [a+b for a,b in zip(past, tensors)]
                router.workspace_load = None
        if self.spec["e6"]:
            why = self.model.backbone.workspace_fallback
            totals = (why.unsqueeze(-1) == why.new_tensor([1, 2, 3])).sum(0)
            self.selector_counts = totals if self.selector_counts is None else self.selector_counts + totals
        if self.heartbeat and time.monotonic() - self.heartbeat_clock >= 900:
            self.heartbeat(self.epoch, phase="training")
            self.heartbeat_clock = time.monotonic()

    def after_epoch(self):
        super().after_epoch()
        epoch = self.epoch + 1
        elapsed = time.monotonic() - self.start_clock
        row = dict(epoch=epoch, step=self.iter, timestamp=now(), loss=sum(self.losses)/len(self.losses),
                   lr=sorted({g["lr"] for g in self.optimizer.param_groups}), seconds=elapsed,
                   allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                   reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        if self.selector_counts is not None:
            row["srcps_fallback_counts"] = self.selector_counts.tolist()
        if self.route_sums:
            row["routing"] = {key: [value.tolist() for value in values] for key, values in self.route_sums.items()}
        add_log(self.folder / "train.jsonl", row)
        summary = f"{self.spec['id']} E{epoch:03d}/{self.spec['epochs']:03d} 完成 | 平均 loss {row['loss']:.4f} | {elapsed:.1f}s"
        if self.progress:
            self.progress("message", message=summary)
        else:
            print(f"[{row['timestamp']}] {summary}", flush=True)
        if epoch % self.spec["checkpoint_period"] == 0 or epoch == self.spec["epochs"]:
            if self.progress:
                self.progress("message", message=f"正在儲存 E{epoch:03d} checkpoint")
            self.check_frozen()
            save_checkpoint(self.checkpointer, self.folder, epoch, self.iter, self.identity,
                            self.sampler._seed, self.frozen_evidence)
            if self.progress:
                self.progress("message", message=f"已儲存 E{epoch:03d} checkpoint")
            if self.heartbeat:
                self.heartbeat(epoch, phase="training")
                self.heartbeat_clock = time.monotonic()

def require_cuda():
    if not torch.cuda.is_available():
        raise Blocked("CUDA is required for a physical-batch preflight or train")
    data_build.DataLoaderX = SyncLoader

def training_identity(spec, dataset, cfg, code):
    source = research_lock()["initialization"][spec["initialization"]]
    tensors = source[spec["dataset"]] if spec["initialization"] == "E240" else source
    return dict(id=spec["id"], manifest_sha=dataset["sha256"], init_weight_sha=source["sha256"],
                init_tensor_sha=tensors["tensor_sha256"],
                spec_sha=digest(spec), resolved_config_sha=digest(cfg.dump()), code_sha=code,
                num_classes=dataset["identities"])

def trial(trainer, folder):
    from contextlib import nullcontext

    records = []
    torch.cuda.reset_peak_memory_stats()
    applied = []
    versioned = trainer.spec.get("schema") in ("v1.6-v3", "v1.7-concat1536")
    hook = trainer.optimizer.register_step_post_hook(lambda *_: applied.append(True)) if versioned else nullcontext()
    with hook, EventStorage(0) as storage:
        for i in range(12):
            trainer.iter = storage.iter = i
            scale = trainer.grad_scaler.get_scale()
            previous = len(applied)
            start = time.monotonic()
            trainer.run_step()
            torch.cuda.synchronize()
            updated = len(applied) > previous if versioned else trainer.grad_scaler.get_scale() >= scale
            loss = float(storage.latest()["total_loss"][0])
            records.append(dict(step=i+1, loss=loss, optimizer_updated=updated, seconds=time.monotonic()-start))
            print(f"Preflight {trainer.spec['id']} step {i+1}, finite update {updated}", flush=True)
            if sum(r["optimizer_updated"] for r in records[2:]) >= 5:
                break
    if sum(r["optimizer_updated"] for r in records[2:]) < 5:
        raise Blocked("Unable to complete five finite post-warmup updates at the locked batch")
    trainer.check_frozen()
    record = dict(status="passed", timestamp=now(), identity=trainer.identity, batch=trainer.spec["batch"],
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                  reserved_gib=torch.cuda.max_memory_reserved()/2**30, frozen=trainer.frozen_evidence, steps=records)
    put(folder / "preflight.json", record)
    return record

def training_workers(spec, local):
    workers = local.get("workers")
    if workers is None:
        from fastreid.config import get_cfg
        cfg = get_cfg()
        cfg.merge_from_file(str(ROOT/"configs"/spec["dataset"]/"visa.yml"))
        workers = cfg.DATALOADER.NUM_WORKERS
    if type(workers) is not int or workers < 0:
        raise Blocked("Training DataLoader workers must be a nonnegative integer")
    return workers

def execute(spec, local, folder, smoke=False, heartbeat=None, training_head=None, run_id=None, progress=None, *, local_source=None):
    from .spec import JX747

    if spec["id"] == JX747:
        raise Blocked(f"{JX747} is archived for historical evaluation and is closed to training")
    resolve_config, trainer_class = resolved, Trainer
    schema = spec.get("schema")
    if schema in ("v1.6-v3", "v1.7-concat1536"):
        from .final_v3.runtime import v3_resolved
        if schema=="v1.7-concat1536":
            from .final_1536.gates import require_ready
            from .final_1536.runtime import ConcatTrainer as VersionedTrainer
        else:
            from .final_v3.gates import require_ready
            from .final_v3.trainer import V3Trainer as VersionedTrainer

        if smoke:
            raise Blocked("Use the isolated v3 runtime smoke entry point")
        require_ready(spec)
        if local_source is None and not (run_id and training_head and heartbeat):
            raise Blocked("The v3 worker requires its confirmed canonical lease and pinned revision")
        resolve_config, trainer_class = v3_resolved, VersionedTrainer
    require_cuda()
    if progress:
        progress("message", message="檢查訓練資料與初始化權重")
    root, weight, steps = inputs(spec, local)
    workers = training_workers(spec, local)
    manifest = train_manifest(spec, root, steps)
    # The worker count is part of the resolved config, so a run cannot resume with a different one.
    portable = resolve_config(spec, workers=workers, classes=manifest["identities"])
    portable.defrost()
    portable.MODEL.BACKBONE.PRETRAIN = True
    portable.MODEL.BACKBONE.PRETRAIN_PATH = f"@initialization/{spec['initialization']}"
    portable.freeze()
    if local_source is None:
        head = process(ROOT, "rev-parse", "HEAD").stdout.strip()
        if process(ROOT, "status", "--porcelain", "--untracked-files=normal").stdout.strip():
            raise Blocked("Commit the exact code and resolved spec before running the train worker")
        pinned, tree = training_revision(folder, head, expected=training_head)
    else:
        if training_head or heartbeat or run_id:
            raise Blocked("Local ZIP training must be separate from registered runs")
        pinned = tree = local_source
    identity = training_identity(spec, manifest, portable, pinned)
    depth_db = None
    if spec.get("dmgf"):
        from .dmgf_depth import prepare_cache
        notify = (lambda msg: progress("message", message=msg)) if progress else print
        with device_writer():
            depth_db, depth_sha = prepare_cache(spec["dataset"], root, "official_train",
                                                manifest["sha256"], [row[0] for row in manifest["rows"]],
                                                local, notify)
        identity["train_depth_sha"] = depth_sha
    folder.mkdir(parents=True, exist_ok=True)
    saved = read(folder / "identity.json")
    if saved and "init_tensor_sha" not in saved:
        identity.pop("init_tensor_sha")
        identity["init_weight_sha"] = sha(weight)
    if run_id and (not saved or "run_id" in saved):
        identity["run_id"] = run_id
    if not saved or "training_tree" in saved:
        identity["training_tree"] = tree
    if saved is not None and saved != identity:
        raise Blocked("Run folder belongs to a different training identity")
    put(folder / "identity.json", identity)
    put(folder / "train_manifest.json", manifest)
    (folder / "resolved.yaml").write_text(portable.dump(), encoding="utf-8")
    from .evaluation import device_info
    provenance = folder/"provenance.json"
    if provenance.exists() and read(provenance).get("identity") != identity:
        raise Blocked("Original run provenance differs from the verified resume identity")
    if not provenance.exists():
        put(provenance, dict(identity=identity, hardware=device_info(),
                            data_image_count=manifest["images"], data_id_count=manifest["identities"],
                            loaded_init_file_sha=sha(weight), steps_per_epoch=steps, total_steps=120*steps, dataloader_workers=workers,
                            timestamp=now()))
    package = {"v1.6-v3":"final_v3", "v1.7-concat1536":"final_1536"}.get(schema)
    command = (f"python -m visa_workspace.{package}.operator train --id {spec['id']} --settings local.yaml"
               if package else f"python scripts/workspace.py run --id {spec['id']}")
    (folder / "commands.md").write_text(f"# {spec['id']}\n\n`{command}`\n", encoding="utf-8")
    with device_writer():
        proof = read(folder / "preflight.json", {})
        checkpoints = sorted(folder.glob("E[0-9][0-9][0-9].pth"))
        if smoke or proof.get("identity") != identity or proof.get("status") != "passed":
            if progress:
                progress("message", message=f"執行 B{spec['batch']} 訓練前檢查")
            seed_all_rng(spec["seed"])
            cfg = resolve_config(spec, weight, workers=workers, classes=manifest["identities"], output=folder)
            trainer = trainer_class(cfg, spec, manifest, root, folder, identity, depth_db=depth_db)
            trial(trainer, folder)
            del trainer
            gc.collect()
            torch.cuda.empty_cache()
            if progress:
                progress("message", message="訓練前檢查通過")
        if smoke:
            return
        if checkpoints and checkpoints[-1].name == "E120.pth":
            raise Blocked("Existing E120 requires repair or evaluation, never retraining")
        seed_all_rng(spec["seed"])
        cfg = resolve_config(spec, weight, workers=workers, classes=manifest["identities"], output=folder)
        trainer = trainer_class(cfg, spec, manifest, root, folder, identity, heartbeat, progress, depth_db=depth_db)
        if checkpoints:
            last = checkpoints[-1]
            committed = read(last.with_suffix(".manifest.json"), {})
            if sha(last) != committed.get("sha256"):
                raise Blocked("Latest checkpoint checksum differs; inspect the preserved checkpoint")
            trainer.restore(last)
            if progress:
                progress("message", message=f"已從 {last.name} 恢復")
        recover_log(folder, trainer.start_epoch)
        trainer.heartbeat_clock = time.monotonic()
        if heartbeat:
            heartbeat(trainer.start_epoch, "training")
        TrainerBase.train(trainer, trainer.start_epoch, spec["epochs"], steps)
