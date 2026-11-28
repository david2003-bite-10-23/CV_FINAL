"""Run only the E3/E4 20-epoch PersonViT pilot, or independently evaluate a checkpoint."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PROJECT = BASE.parent.parent
WEIGHTS = BASE / 'personvit_vitb_lup_teacher_e240_s12.pth'
WEIGHT_SHA = '4f562d20a555d61e4677d940b8b49785c952226646a1a25d72595b4ddcd87a12'
UPSTREAM = '70425b607d759197c8f8f115c16f00a2e7a5337b'
CARGO = (PROJECT / 'data' / 'datasets' / 'CARGO').resolve()
CACHE = PROJECT / 'data' / 'depth_cache'
RUNS = dict(E3='E3_depth_b3', E4='E4_token_mask')
os.environ['FASTREID_DATASETS'] = str(CARGO.parent)
sys.path.insert(0, str(PROJECT))

import faiss
import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader

from fastreid.config import get_cfg
from fastreid.data import build as data_build
from fastreid.data.common import CommDataset
from fastreid.data.datasets import DATASET_REGISTRY
from fastreid.data.transforms import build_transforms
from fastreid.engine import DefaultTrainer, default_setup, hooks
from fastreid.engine.train_loop import TrainerBase
from fastreid.utils.checkpoint import Checkpointer
from fastreid.utils.env import RandomState
from fastreid.utils.events import EventStorage
from launch_trainer import CudaAutocast, CudaGradScaler
from official_training_console import TrainingConsole
from pilot_data import PROTOCOLS, DepthDataset, ResumableIdentitySampler, json_bytes, load_split, sha, verify_depth, write_json
from pilot_eval import MILESTONES, evaluate, extract, report
from pilot_variants import mask_probability, semantic_mask


class SyncCudaLoader(DataLoader):
    def __init__(self, local_rank, **kwargs):
        kwargs.update(num_workers=0, pin_memory=False, generator=torch.Generator().manual_seed(0))
        super().__init__(**kwargs)
        self.device = torch.device('cuda', local_rank)

    def __iter__(self):
        for batch in super().__iter__():
            yield {key: value.to(self.device) if torch.is_tensor(value) else value
                   for key, value in batch.items()}

    def shutdown(self):
        pass


def runtime_setup():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for B256 training')
    torch.set_num_threads(min(os.cpu_count() or 1, 8))
    faiss.omp_set_num_threads(min(os.cpu_count() or 1, 8))
    data_build.DataLoaderX = SyncCudaLoader
    torch.cuda.amp.autocast = CudaAutocast
    torch.cuda.amp.GradScaler = CudaGradScaler
    for key, value in [('bool', np.bool_), ('int', int), ('float', float), ('complex', complex)]:
        if key not in np.__dict__:
            setattr(np, key, value)


def config(run, variant):
    cfg = get_cfg()
    cfg.merge_from_file(str(HERE / 'configs' / 'CARGO' / 'pilot_val_personvit_experts4.yml'))
    cfg.MODEL.BACKBONE.PRETRAIN_PATH = str(WEIGHTS)
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.OUTPUT_DIR = str(run)
    if variant is not None:
        cfg.MODEL.BACKBONE.PILOT_VARIANT = variant
    assert tuple(cfg.DATASETS.NAMES) == ('CARGO_VAL',)
    assert tuple(cfg.DATASETS.TESTS) == tuple(PROTOCOLS.values())
    assert cfg.SOLVER.IMS_PER_BATCH == 256 and cfg.TEST.IMS_PER_BATCH == 128
    assert cfg.SOLVER.MAX_EPOCH == 20 and cfg.SOLVER.WARMUP_ITERS == 300
    assert cfg.MODEL.BACKBONE.ACTIVATION_CHECKPOINTING and cfg.SOLVER.AMP.ENABLED
    cfg.freeze()
    return cfg


def training_dataset(cfg, manifest):
    protocol = object.__new__(DATASET_REGISTRY.get('CARGO_VAL'))
    items = protocol._items([str(CARGO / row[0]) for row in manifest['train']], is_train=True)
    transform = build_transforms(cfg, is_train=True)
    if cfg.MODEL.BACKBONE.PILOT_VARIANT == 'E3':
        return DepthDataset(items, transform, CACHE, True)
    return CommDataset(items, transform, True)


def append_json(path, row):
    with path.open('ab') as stream:
        stream.write(json_bytes(row) + b'\n')


def evaluate_checkpoint(cfg, model, manifest, run, epoch, checkpoint_path, note):
    evaluate(cfg, model, CARGO, CACHE, manifest, run, epoch, sha(checkpoint_path), note)
    report(BASE, manifest, RUNS)


class PilotTrainer(DefaultTrainer):
    def __init__(self, cfg, manifest, identity, console):
        self.manifest = manifest
        self.identity = identity
        self.console = console
        self.run_dir = Path(cfg.OUTPUT_DIR)
        super().__init__(cfg)
        assert self.iters_per_epoch == len(manifest['train']) // cfg.SOLVER.IMS_PER_BATCH
        self.checkpointer.save_dir = str(self.run_dir / 'checkpoints')
        self.checkpointer.checkpointables['mask_generator'] = GeneratorState(self.model.backbone.pilot_mask_generator)

    def build_train_loader(self, cfg):
        dataset = training_dataset(cfg, self.manifest)
        assert cfg.DATALOADER.SAMPLER_TRAIN == 'NaiveIdentitySampler' and cfg.DATALOADER.NUM_INSTANCE == 4
        sampler = ResumableIdentitySampler(dataset.img_items, cfg.SOLVER.IMS_PER_BATCH, 4)
        return data_build.build_reid_train_loader(dataset, sampler=sampler,
                                                 total_batch_size=cfg.SOLVER.IMS_PER_BATCH, num_workers=0)

    def build_hooks(self):
        base = super().build_hooks()
        return [hook for hook in base if not isinstance(hook, (hooks.PeriodicCheckpointer, hooks.EvalHook))]

    def resume(self, checkpoint):
        original = self.checkpointer._load_file

        def check(path):
            state = original(path)
            if state.get('run_identity') != self.identity:
                raise RuntimeError(f'Checkpoint identity mismatch: {path}')
            if state.get('global_step') != (state['epoch'] + 1) * self.iters_per_epoch:
                raise RuntimeError(f'Checkpoint is outside a completed epoch: {path}')
            return state

        self.checkpointer._load_file = check
        try:
            state = self.checkpointer.load(str(checkpoint))
        finally:
            self.checkpointer._load_file = original
        self.start_epoch = state['epoch'] + 1
        sampler = self.data_loader.batch_sampler.sampler
        sampler._seed = state['sampler_seed']
        sampler.consumed = state['global_step'] * self.cfg.SOLVER.IMS_PER_BATCH
        self._trainer._data_loader_iter = iter(self.data_loader)
        self.console.phase(f'[RESUME] E{self.start_epoch + 1:03d}, step {state["global_step"]}')

    def before_epoch(self):
        super().before_epoch()
        self.epoch_losses = []
        self.epoch_diagnostics = []
        self.epoch_valid_patches = []
        self.epoch_start = time.perf_counter()
        backbone = self.model.backbone
        backbone.pilot_epoch = self.epoch + 1
        backbone.pilot_mask_samples = backbone.pilot_mask_count = 0
        torch.cuda.reset_peak_memory_stats()
        self.console.phase(f'[{self.identity["variant"]}] Epoch {self.epoch + 1:03d}/020')
        self.progress(0, None)

    def progress(self, step, loss):
        self.console.progress(dict(epoch=self.epoch + 1, epochs=self.max_epoch, step=step,
                                   total=self.iters_per_epoch, loss=loss,
                                   reserved_gib=torch.cuda.memory_reserved() / 2**30))

    def after_step(self):
        super().after_step()
        loss = float(self.storage.latest()['total_loss'][0])
        if not math.isfinite(loss):
            raise RuntimeError(f'Non-finite loss at step {self.iter}')
        self.epoch_losses.append(loss)
        backbone = self.model.backbone
        if self.identity['variant'] == 'E3':
            layers = (backbone.base.blocks[9], backbone.base.blocks[10], backbone.b1[0])
            self.epoch_diagnostics.append(torch.stack([layer.attn.pilot_bias_stats for layer in layers]))
            self.epoch_valid_patches.append(backbone.pilot_valid_patch_ratio)
        self.progress(self.iter % self.iters_per_epoch + 1, loss)

    def diagnostics(self, epoch):
        backbone = self.model.backbone
        if self.identity['variant'] == 'E3':
            stats = torch.stack(self.epoch_diagnostics).cpu()
            means = stats[:, :, 0].mean(0)
            stds = (stats[:, :, 1].mean(0) - means.square()).clamp_min(0).sqrt()
            maxima = stats[:, :, 2].amax(0)
            row = dict(epoch=epoch, beta=backbone.depth_beta().detach().cpu().tolist(),
                       layers=['block10', 'block11', 'b1'], bias_mean_magnitude=means.tolist(),
                       bias_std=stds.tolist(), bias_max_magnitude=maxima.tolist(),
                       valid_patch_fraction=float(torch.stack(self.epoch_valid_patches).mean()))
            append_json(self.run_dir / 'depth_diagnostics.jsonl', row)
        else:
            images = backbone.pilot_mask_samples
            masked = backbone.pilot_mask_count
            append_json(self.run_dir / 'mask_diagnostics.jsonl',
                        dict(epoch=epoch, probability=mask_probability(epoch), samples=images,
                             trigger_rate=masked / (4 * images), tokens_per_image=masked / images,
                             coverage_per_group=masked / (2 * 16 * images)))

    def after_epoch(self):
        super().after_epoch()
        epoch = self.epoch + 1
        row = dict(epoch=epoch, steps=self.iters_per_epoch, loss=sum(self.epoch_losses) / len(self.epoch_losses),
                   global_step=self.iter, lr=sorted({group['lr'] for group in self.optimizer.param_groups}),
                   train_seconds=time.perf_counter() - self.epoch_start,
                   peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                   peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                   ram_gib=psutil.Process().memory_info().rss / 2**30)
        append_json(self.run_dir / 'train_metrics.jsonl', row)
        self.diagnostics(epoch)
        self.console.phase(f'[EPOCH] E{epoch:03d} loss {row["loss"]:.4f}, {row["train_seconds"]:.1f}s')
        if epoch not in MILESTONES:
            return
        name = f'E{epoch:03d}'
        checkpoint = Path(self.checkpointer.save_dir) / f'{name}.pth'
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        self.checkpointer.save(name, epoch=self.epoch, global_step=self.iter, run_identity=self.identity,
                               sampler_seed=self.data_loader.batch_sampler.sampler._seed)
        self.console.phase(f'[CHECKPOINT] {checkpoint}')
        try:
            evaluate_checkpoint(self.cfg, self.model, self.manifest, self.run_dir, epoch, checkpoint,
                                self.console.phase)
        except Exception:
            traceback.print_exc()
            self.console.phase(f'[VAL] E{epoch:03d} pending, checkpoint retained')


class GeneratorState:
    def __init__(self, generator):
        self.generator = generator

    def state_dict(self):
        return self.generator.get_state()

    def load_state_dict(self, state):
        self.generator.set_state(state)


def source_identity():
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=HERE, text=True).strip()
    if commit != UPSTREAM:
        raise RuntimeError(f'Unpinned upstream checkout: {commit}')
    paths = [*sorted(HERE.glob('pilot_*.py')), Path(__file__)]
    for changed in subprocess.check_output(['git', 'diff', '--name-only', 'HEAD'], cwd=HERE, text=True).splitlines():
        paths.append(HERE / changed)
    return {path.relative_to(HERE).as_posix(): sha(path) for path in paths}


def preflight(cfg, manifest, variant, console):
    """Real B256 updates and a real validation forward, kept outside the official runs."""
    trainer = PilotTrainer(cfg, manifest, {'variant': variant}, console)
    backbone = trainer.model.backbone
    initial_state = hashlib.sha256()
    for name, tensor in trainer.model.state_dict().items():
        if name != 'backbone.depth_beta_logit':
            initial_state.update(name.encode())
            initial_state.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    backbone.pilot_epoch = 6
    torch.cuda.reset_peak_memory_stats()
    measurements = []
    initial = backbone.depth_beta_logit.detach().clone() if variant == 'E3' else None
    if variant == 'E3':
        beta_ptr = backbone.depth_beta_logit.data_ptr()
        beta_groups = [group for group in trainer.optimizer.param_groups
                       if any(param.data_ptr() == beta_ptr for param in group['params'])]
        assert len(beta_groups) == 1 and beta_groups[0]['weight_decay'] == 0
        assert beta_groups[0]['initial_lr'] == cfg.SOLVER.BASE_LR
    with EventStorage(0) as storage:
        for step in range(6):
            trainer.iter = storage.iter = step
            previous_scale = trainer.grad_scaler.get_scale()
            start = time.perf_counter()
            trainer.run_step()
            torch.cuda.synchronize()
            loss = float(storage.latest()['total_loss'][0])
            assert math.isfinite(loss)
            measurements.append(dict(step=step+1, loss=loss, seconds=time.perf_counter()-start,
                                     optimizer_update=trainer.grad_scaler.get_scale() >= previous_scale,
                                     peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                                     peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30))
            console.phase(f'[SMOKE] {variant} batch {step+1}, {measurements[-1]["seconds"]:.2f}s')
            if sum(row['optimizer_update'] for row in measurements) >= 2:
                break
    assert measurements[-1]['optimizer_update'], 'AMP produced no verified optimizer update'
    checks = dict(train=measurements, params=sum(p.numel() for p in trainer.model.parameters()),
                  shared_initial_state_sha256=initial_state.hexdigest())
    if variant == 'E3':
        gradient = backbone.depth_beta_logit.grad.detach()
        assert torch.isfinite(gradient).all() and gradient.ne(0).all()
        checks['beta_gradient'] = gradient.cpu().tolist()
        delta = (backbone.depth_beta_logit.detach() - initial).cpu().tolist()
        assert all(value != 0 for value in delta), f'Beta did not update: {delta}, gradients {checks["beta_gradient"]}'
        checks['beta_logit_delta'] = delta
        checks['beta'] = backbone.depth_beta().detach().cpu().tolist()
    else:
        assert backbone.pilot_mask_samples and backbone.pilot_mask_count
        mask = semantic_mask(16, 16, 1, torch.Generator().manual_seed(0))
        assert not mask[:, 0].any() and mask[:, 1:17].sum(1).eq(2).all() and mask[:, 17:].sum(1).eq(2).all()
    trainer.model.eval()
    split = manifest['protocols']['ALL']
    rows = split['query'][:16] + split['gallery'][:112]
    features = extract(trainer.cfg, trainer.model, CARGO, CACHE, rows, 16)
    checks['validation_shape'] = list(features.shape)
    write_json(Path(cfg.OUTPUT_DIR) / 'smoke.json', checks)
    return checks


def run(args, console):
    runtime_setup()
    manifest = load_split(CARGO, BASE / 'split_manifest.json')
    if sha(WEIGHTS) != WEIGHT_SHA:
        raise RuntimeError('PersonViT E240 converted file hash mismatch')
    if args.variant == 'E3':
        cache = verify_depth(CACHE, CARGO, manifest, BASE / 'depth_cache_audit.json')
    else:
        cache = None
    source = source_identity()
    target = BASE / RUNS[args.variant]
    actual_run = target / 'smoke' if args.smoke else target
    for relative in ('checkpoints', 'features', 'val'):
        (actual_run / relative).mkdir(parents=True, exist_ok=True)
    cfg = config(actual_run, args.variant)
    (BASE / 'shared_resolved.yaml').write_text(config(BASE, None).dump(), encoding='utf-8')
    (BASE / ('e3_depth_b3.yaml' if args.variant == 'E3' else 'e4_token_mask.yaml')).write_text(cfg.dump(), encoding='utf-8')
    (actual_run / 'config_resolved.yaml').write_text(cfg.dump(), encoding='utf-8')
    identity = dict(variant=args.variant, upstream=UPSTREAM, source=source, weight_hash=WEIGHT_SHA,
                    config_hash=hashlib.sha256(cfg.dump().encode()).hexdigest(), split_hash=manifest['sha256'],
                    cache_hash=cache['sha256'] if cache else None)
    manifest_file = actual_run / 'run_manifest.json'
    if manifest_file.is_file() and not args.smoke:
        if json.loads(manifest_file.read_text(encoding='utf-8'))['identity'] != identity:
            raise RuntimeError(f'Run identity differs: {manifest_file}')
    else:
        write_json(manifest_file, dict(identity=identity, python=platform.python_version(),
                                      torch=str(torch.__version__), cuda=torch.version.cuda, faiss=faiss.__version__,
                                      faiss_gpus=faiss.get_num_gpus(), gpu=torch.cuda.get_device_name(),
                                      dedicated_bytes=torch.cuda.get_device_properties(0).total_memory,
                                      train_count=len(manifest['train']), eval_count=len(manifest['query'])+len(manifest['gallery']),
                                      steps_per_epoch=len(manifest['train'])//cfg.SOLVER.IMS_PER_BATCH))
    report(BASE, manifest, RUNS)
    default_setup(cfg, argparse.Namespace(eval_only=bool(args.evaluate)))
    console.phase(f'[{args.variant}] split {manifest["sha256"][:12]}, B256/AMP/AC, {len(manifest["train"])} train images')
    if args.smoke:
        check = preflight(cfg, manifest, args.variant, console)
        console.phase(f'[SMOKE] {args.variant} passed, peak reserved {check["train"][-1]["peak_reserved_gib"]:.2f} GiB')
        return
    if args.evaluate:
        cfg = cfg.clone()
        cfg.defrost()
        cfg.MODEL.HEADS.NUM_CLASSES = 2250
        cfg.freeze()
        model = DefaultTrainer.build_model(cfg)
        path = target / 'checkpoints' / f'E{args.evaluate:03d}.pth'
        state = Checkpointer(model).load(str(path))
        if state['run_identity'] != identity:
            raise RuntimeError('Evaluation checkpoint identity mismatch')
        evaluate_checkpoint(cfg, model, manifest, target, args.evaluate, path, console.phase)
        return
    checkpoints = sorted((target / 'checkpoints').glob('E[0-9][0-9][0-9].pth'))
    if checkpoints and not args.resume:
        raise RuntimeError('Checkpoints exist. Use --resume.')
    if args.resume and not checkpoints:
        raise RuntimeError('No checkpoint to resume.')
    trainer = PilotTrainer(cfg, manifest, identity, console)
    if checkpoints:
        trainer.resume(checkpoints[-1])
        try:
            evaluate_checkpoint(trainer.cfg, trainer.model, manifest, target, trainer.start_epoch,
                                checkpoints[-1], console.phase)
        except Exception:
            traceback.print_exc()
            console.phase(f'[VAL] E{trainer.start_epoch:03d} pending, checkpoint retained')
    if trainer.start_epoch < trainer.max_epoch:
        TrainerBase.train(trainer, trainer.start_epoch, trainer.max_epoch, trainer.iters_per_epoch)
    report(BASE, manifest, RUNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=RUNS)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--smoke', action='store_true')
    action.add_argument('--resume', action='store_true')
    action.add_argument('--evaluate', type=int, choices=MILESTONES)
    args = parser.parse_args()
    run_dir = BASE / RUNS[args.variant]
    log_dir = run_dir / 'smoke' if args.smoke else run_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('workspace_safety', PROJECT / 'repo' / 'safety_utils.py')
    safety = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(safety)
    log_name = 'evaluate.log' if args.evaluate else 'train.log'
    with (log_dir / log_name).open('a', encoding='utf-8', buffering=1) as log:
        console = TrainingConsole(sys.stdout, log)
        try:
            with safety.writer_lock(PROJECT / 'run'), redirect_stdout(log), redirect_stderr(log):
                run(args, console)
            console.phase(f'[{args.variant}] finished')
        except KeyboardInterrupt:
            console.phase(f'[{args.variant}] interrupted')
            return 130
        except Exception as exc:
            traceback.print_exc(file=log)
            console.phase(f'[{args.variant}] {type(exc).__name__} {exc}')
            return 1
        finally:
            console.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
