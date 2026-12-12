"""Run the revised foreground E6/E7 pilots on the frozen E3/E4 setup."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
import traceback


HERE = Path(__file__).resolve().parent
SHARED = HERE.parent
BASE = SHARED.parent
PROJECT = BASE.parent.parent
WEIGHTS = BASE / 'personvit_vitb_lup_teacher_e240_s12.pth'
WEIGHT_SHA = '4f562d20a555d61e4677d940b8b49785c952226646a1a25d72595b4ddcd87a12'
UPSTREAM = '70425b607d759197c8f8f115c16f00a2e7a5337b'
CARGO = (PROJECT / 'data' / 'datasets' / 'CARGO').resolve()
RUNS = dict(E6='E6_human_part_guided_patch', E7='E7_mlp_switch_router')
SUMMARY = BASE / 'summary_e5_e6_e7_revised'
REVISION = 'human_parts_mlp_switch_v2'
STEPS = 181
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
from fastreid.utils.events import EventStorage
from launch_trainer import CudaAutocast, CudaGradScaler
from official_training_console import TAIPEI, TrainingConsole
from pilot_data import PROTOCOLS, ResumableIdentitySampler, json_bytes, read_frozen_split, sha, write_json
from pilot_eval import MILESTONES, evaluate
from pilot_experiments import apply_experiment, router_groups, summarize_router
from pilot_parts import ParserBlocked, ParsingDataset, open_cache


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
        raise RuntimeError('CUDA is required for B256 pilot training')
    torch.set_num_threads(min(os.cpu_count() or 1, 8))
    data_build.DataLoaderX = SyncCudaLoader
    torch.cuda.amp.autocast = CudaAutocast
    torch.cuda.amp.GradScaler = CudaGradScaler
    for key, value in [('bool', np.bool_), ('int', int), ('float', float), ('complex', complex)]:
        if key not in np.__dict__:
            setattr(np, key, value)


def config(output, variant=None):
    cfg = get_cfg()
    cfg.merge_from_file(str(HERE / 'configs/CARGO/pilot_val_personvit_experts4.yml'))
    cfg.MODEL.BACKBONE.PRETRAIN_PATH = str(WEIGHTS)
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.OUTPUT_DIR = str(output)
    cfg.TEST.EVAL_PERIOD = 20
    if variant is not None:
        cfg.MODEL.BACKBONE.PILOT_VARIANT = variant
    assert tuple(cfg.DATASETS.NAMES) == ('CARGO_VAL',)
    assert tuple(cfg.DATASETS.TESTS) == tuple(PROTOCOLS.values())
    assert cfg.SOLVER.IMS_PER_BATCH == 256 and cfg.TEST.IMS_PER_BATCH == 128
    assert cfg.SOLVER.MAX_EPOCH == 20 and cfg.SOLVER.WARMUP_ITERS == 300 and cfg.SEED == 0
    assert cfg.SOLVER.CHECKPOINT_PERIOD == 5 and cfg.DATALOADER.SAMPLER_TRAIN == 'NaiveIdentitySampler'
    assert cfg.MODEL.BACKBONE.ACTIVATION_CHECKPOINTING and cfg.SOLVER.AMP.ENABLED
    assert not any((cfg.TEST.FLIP.ENABLED, cfg.TEST.AQE.ENABLED, cfg.TEST.RERANK.ENABLED))
    cfg.freeze()
    return cfg


def training_dataset(cfg, manifest, parser_db=None):
    protocol = object.__new__(DATASET_REGISTRY.get('CARGO_VAL'))
    items = protocol._items([str(CARGO / row[0]) for row in manifest['train']], is_train=True)
    transforms = build_transforms(cfg, is_train=True)
    if parser_db is not None:
        return ParsingDataset(items, transforms, parser_db, True)
    return CommDataset(items, transforms, True)


def append_json(path, row):
    with path.open('ab') as stream:
        stream.write(json_bytes(row) + b'\n')


def stamp():
    return datetime.now(TAIPEI).isoformat(timespec='seconds')


class PilotTrainer(DefaultTrainer):
    def __init__(self, cfg, manifest, identity, console, parser_db=None):
        self.manifest = manifest
        self.identity = identity
        self.variant = identity['variant']
        self.console = console
        self.parser_db = parser_db
        self.run_dir = Path(cfg.OUTPUT_DIR)
        super().__init__(cfg)
        assert self.iters_per_epoch == STEPS
        self.checkpointer.save_dir = str(self.run_dir / 'checkpoints')

    def build_model(self, cfg):
        return apply_experiment(super().build_model(cfg), self.variant)

    def build_train_loader(self, cfg):
        dataset = training_dataset(cfg, self.manifest, self.parser_db)
        sampler = ResumableIdentitySampler(dataset.img_items, cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE)
        return data_build.build_reid_train_loader(dataset, sampler=sampler, total_batch_size=cfg.SOLVER.IMS_PER_BATCH,
                                                 num_workers=0)

    def build_hooks(self):
        return [hook for hook in super().build_hooks()
                if not isinstance(hook, (hooks.PeriodicCheckpointer, hooks.EvalHook))]

    def resume(self, path):
        original = self.checkpointer._load_file

        def check(file):
            state = original(file)
            validate_checkpoint(state, self.identity)
            return state

        self.checkpointer._load_file = check
        try:
            state = self.checkpointer.load(str(path))
        finally:
            self.checkpointer._load_file = original
        self.start_epoch = state['epoch'] + 1
        sampler = self.data_loader.batch_sampler.sampler
        sampler._seed = state['sampler_seed']
        sampler.consumed = state['global_step'] * self.cfg.SOLVER.IMS_PER_BATCH
        self._trainer._data_loader_iter = iter(self.data_loader)
        self.console.phase(f'[RESUME] {path.name}, next epoch {self.start_epoch+1}, step {state["global_step"]}')

    def before_epoch(self):
        super().before_epoch()
        self.epoch_losses = []
        self.route_data = {}
        self.patch_data = []
        self.step_timer = []
        self.stream_elapsed = []
        self.stream_start = torch.cuda.Event(enable_timing=True)
        self.stream_end = torch.cuda.Event(enable_timing=True)
        self.epoch_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        self.console.phase(f'[{self.variant}] Epoch {self.epoch+1:03d}/020')

    def run_step(self):
        if self.variant == 'E6':
            self.model.backbone.pilot_collect_patches = self.iter % 20 == 0
        if self.variant == 'E7':
            for router in router_groups(self.model.backbone).values():
                router.pilot_stats = None
        start = time.perf_counter()
        measure = hasattr(self, 'step_timer') and self.iter % 20 == 0
        if measure:
            self.stream_start.record()
        super().run_step()
        if measure:
            self.stream_end.record()
            self.stream_end.synchronize()
            self.stream_elapsed.append(self.stream_start.elapsed_time(self.stream_end))
        if hasattr(self, 'step_timer'):
            self.step_timer.append(time.perf_counter() - start)

    def after_step(self):
        super().after_step()
        latest = self.storage.latest()
        loss = float(latest['total_loss'][0])
        if not math.isfinite(loss):
            raise RuntimeError(f'Non-finite loss at step {self.iter}')
        self.epoch_losses.append(loss)
        backbone = self.model.backbone
        if self.variant == 'E6' and backbone.pilot_collect_patches:
            self.patch_data.append(backbone.pilot_patch_stats)
        if self.variant == 'E7':
            for name, router in router_groups(backbone).items():
                if router.pilot_stats is None:
                    continue
                counts, mean, old, new, samples, top2_weights, weight_sq = router.pilot_stats
                row = torch.cat((counts, mean * samples, old[None] * samples, new[None] * samples,
                                 counts.new_tensor([samples]), top2_weights, weight_sq)).detach()
                self.route_data[name] = self.route_data.get(name, 0) + row
        self.console.progress(dict(epoch=self.epoch+1, epochs=20, step=self.iter % STEPS + 1, total=STEPS,
                                   loss=loss, reserved_gib=torch.cuda.memory_reserved() / 2**30))

    def diagnostics(self, epoch):
        metrics = self.run_dir / 'metrics'
        if self.variant == 'E6':
            totals = torch.stack(self.patch_data).sum(0).cpu().tolist()
            stats = {}
            for name, cameras in zip(('INV', 'SPE'), totals):
                by_camera = []
                for cam, values in enumerate(cameras, 1):
                    samples = int(values[-1])
                    if not samples:
                        continue
                    means = [value/samples for value in values[:-1]]
                    by_camera.append(dict(camera=cam, view='Aerial' if cam <= 5 else 'Ground', samples=samples,
                                          old_foreground=means[0], new_foreground=means[1],
                                          old_soft_parts=means[2:8], new_soft_parts=means[8:14],
                                          old_visible_parts=means[14], new_visible_parts=means[15],
                                          top64_jaccard=means[16], fallback_patch_fraction=means[17]/16,
                                          full_fallback_rate=means[18], invalid_parser_rate=means[19],
                                          shortfall_full_fallback_rate=means[18]-means[19]))
                stats[name] = by_camera
            append_json(metrics / 'patch_coverage.jsonl', dict(epoch=epoch, **stats))
        if self.variant == 'E7':
            groups = {}
            for name, router in router_groups(self.model.backbone).items():
                values = self.route_data.get(name)
                row = [0]*15 if values is None else values.cpu().tolist()
                groups[name] = summarize_router((list(map(int, row[:4])), row[4:8], *row[8:10], int(row[10]),
                                                 row[11:13], row[13:15]),
                                                self.model.backbone.moe_balance_lambda, router.top_k)
            append_json(metrics / 'router_load.jsonl', dict(epoch=epoch, groups=groups))

    def after_epoch(self):
        super().after_epoch()
        epoch = self.epoch + 1
        row = dict(epoch=epoch, steps=STEPS, global_step=self.iter,
                   loss=statistics.mean(self.epoch_losses), lr=sorted({g['lr'] for g in self.optimizer.param_groups}),
                   train_seconds=time.perf_counter()-self.epoch_start, step_wall_seconds=statistics.mean(self.step_timer),
                   sampled_cuda_stream_step_ms=statistics.mean(self.stream_elapsed),
                   cuda_step_timing='CUDA events around the step, including loader and host enqueue wait',
                   resume_from_epoch=self.start_epoch,
                   peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                   peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                   ram_gib=psutil.Process().memory_info().rss/2**30)
        append_json(self.run_dir / 'metrics' / 'train_metrics.jsonl', row)
        self.diagnostics(epoch)
        self.console.phase(f'[EPOCH] E{epoch:03d} loss {row["loss"]:.4f}, {row["train_seconds"]:.1f}s')
        if epoch in MILESTONES:
            name = f'E{epoch:03d}'
            path = Path(self.checkpointer.save_dir) / f'{name}.pth'
            if path.exists():
                raise FileExistsError(path)
            self.checkpointer.save(name, epoch=self.epoch, global_step=self.iter, run_identity=self.identity,
                                   sampler_seed=self.data_loader.batch_sampler.sampler._seed)
            self.console.phase(f'[CHECKPOINT] {path.name} saved, {path.stat().st_size/2**20:.1f} MiB')


def validate_checkpoint(state, identity):
    if state.get('run_identity') != identity:
        raise RuntimeError('Checkpoint variant, config, split, weights or source identity differs')
    epoch = state['epoch'] + 1
    if epoch not in MILESTONES or state.get('global_step') != epoch*STEPS:
        raise RuntimeError('Checkpoint is not at an expected epoch boundary')


def source_identity():
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=HERE, text=True).strip()
    if head != UPSTREAM:
        raise RuntimeError(f'Unexpected upstream commit {head}')
    changed = subprocess.check_output(['git', 'diff', '--name-only', 'HEAD'], cwd=HERE, text=True).splitlines()
    paths = {*HERE.glob('pilot_*.py'), Path(__file__), *(HERE / p for p in changed),
             PROJECT / 'launch_trainer.py'}
    return {os.path.relpath(path, HERE).replace(os.sep, '/'): sha(path) for path in sorted(paths)}


def preflight(cfg, manifest, identity, console, parser_db):
    """Real B256 smoke with an isolated trainer and freshly initialized weights."""
    trainer = PilotTrainer(cfg, manifest, identity, console, parser_db)
    torch.cuda.reset_peak_memory_stats()
    records = []
    with EventStorage(0) as storage:
        for step in range(8):
            trainer.iter = storage.iter = step
            scale = trainer.grad_scaler.get_scale()
            start = time.perf_counter()
            if identity['variant'] == 'E6':
                trainer.model.backbone.pilot_collect_patches = True
            trainer.run_step()
            torch.cuda.synchronize()
            loss = float(storage.latest()['total_loss'][0])
            assert math.isfinite(loss)
            update = trainer.grad_scaler.get_scale() >= scale
            records.append(dict(step=step+1, loss=loss, update=update, seconds=time.perf_counter()-start))
            console.phase(f'[B256 SMOKE] {identity["variant"]} batch {step+1}, update {update}')
            if sum(row['update'] for row in records) >= 2:
                break
    if sum(row['update'] for row in records) < 2:
        raise RuntimeError('B256 smoke did not complete two finite optimizer updates')
    efficiency = dict(parameters=sum(p.numel() for p in trainer.model.parameters()),
                      trainable_parameters=sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                      peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30, smoke=records,
                      active_parameters=None, gflops=None)
    if identity['variant'] == 'E7':
        parameters = trainer._trainer.param_wrapper.original()
        groups = {id(p): (g['lr'], g['weight_decay']) for g in parameters for p in g['params']}
        evidence = {}
        for name, router in router_groups(trainer.model.backbone).items():
            counts, _, _, _, samples, _, _ = router.pilot_stats
            if counts.sum().item() != samples * router.top_k:
                raise RuntimeError(f'Invalid E7 Top-2 assignment count for {name}')
            norms = []
            for layer in (router.gate[0], router.gate[2]):
                grad = layer.weight.grad
                if grad is None or not torch.isfinite(grad).all() or not grad.ne(0).any():
                    raise RuntimeError(f'Invalid E7 MLP gradient for {name}')
                if groups[id(layer.weight)] != (cfg.SOLVER.BASE_LR, cfg.SOLVER.WEIGHT_DECAY):
                    raise RuntimeError(f'Invalid E7 base optimizer group for {name}')
                if groups[id(layer.bias)] != (cfg.SOLVER.BASE_LR, cfg.SOLVER.WEIGHT_DECAY_BIAS):
                    raise RuntimeError(f'Invalid E7 bias optimizer group for {name}')
                norms.append(float(grad.norm()))
            evidence[name] = dict(samples=samples, assignments=counts.cpu().tolist(), gradient_norms=norms)
        efficiency['e7_router_checks'] = evidence
    benchmark(trainer.model, trainer.data_loader, efficiency)
    return efficiency


@torch.no_grad()
def benchmark(model, loader, efficiency):
    # Reuse a training-only batch. No validation images are read during smoke.
    model.eval()
    batch = next(iter(loader))
    results = {}
    for count in (1, 16):
        samples = {k: v[:count] for k, v in batch.items()}
        images = samples['images'].clone()
        for _ in range(3):
            samples['images'].copy_(images)
            model(samples)
        intervals = []
        for _ in range(10):
            samples['images'].copy_(images)
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            model(samples)
            end.record()
            end.synchronize()
            intervals.append(start.elapsed_time(end))
        results[str(count)] = dict(p50_ms=statistics.median(intervals), mean_ms=statistics.mean(intervals),
                                   repetitions=len(intervals), dtype='float32', warmup=3)
    efficiency['inference'] = results
    try:
        from torch.utils.flop_counter import FlopCounterMode
        single = {k: v[:1] for k, v in batch.items()}
        single['images'] = batch['images'][:1].clone()
        with FlopCounterMode(display=False) as counter:
            model(single)
        efficiency['counted_gflops'] = counter.get_total_flops()/1e9
    except (ImportError, RuntimeError, ValueError, TypeError, NotImplementedError) as exc:
        efficiency['flop_count_error'] = f'{type(exc).__name__}: {exc}'
    efficiency['flop_count_note'] = 'PyTorch FlopCounterMode supported ops only. Selection, indexing and unsupported pointwise costs are excluded.'


def pending_evaluation(cfg, manifest, run, identity, console, parser_db):
    path = run / 'checkpoints' / 'E020.pth'
    digest = sha(path)
    metric_paths = [run / 'val' / f'E020_{protocol}_plain.json' for protocol in PROTOCOLS]
    complete = all(p.is_file() and json.loads(p.read_text(encoding='utf-8')).get('status') == 'ok'
                   and json.loads(p.read_text(encoding='utf-8')).get('checkpoint_hash') == digest for p in metric_paths)
    if not complete:
        build_cfg = cfg.clone()
        build_cfg.defrost()
        build_cfg.MODEL.HEADS.NUM_CLASSES = 2250
        build_cfg.freeze()
        state = torch.load(path, map_location='cpu', weights_only=True)
        validate_checkpoint(state, identity)
        model = apply_experiment(DefaultTrainer.build_model(build_cfg), identity['variant'])
        model.load_state_dict(state['model'], strict=True)
        del state
        evaluate(build_cfg, model, CARGO, manifest, run, digest, console.phase, identity, parser_db)
    rows = [json.loads(file.read_text(encoding='utf-8')) for file in metric_paths]
    write_json(run / 'metrics' / 'E020_plain.json', rows)
    from pilot_summary import protocol_csv
    protocol_csv(run / 'metrics' / 'E020_plain_by_protocol.csv', rows)
    if any(row['status'] != 'ok' for row in rows):
        raise RuntimeError('Some E20 Plain protocols are pending; use --evaluate')


def make_identity(cfg, variant, manifest, cache):
    if sha(WEIGHTS) != WEIGHT_SHA:
        raise RuntimeError('PersonViT E240 checksum mismatch')
    return dict(variant=variant, revision=REVISION, cache=cache, upstream=UPSTREAM, source=source_identity(), weight_hash=WEIGHT_SHA,
                config_hash=hashlib.sha256(cfg.dump().encode()).hexdigest(), split_hash=manifest['sha256'])


def run(args, console):
    runtime_setup()
    manifest = read_frozen_split(SHARED / 'split_manifest.json', BASE / 'split_manifest.json')
    target = BASE / RUNS[args.variant]
    parser_db, cache = open_cache(target, PROJECT, manifest) if args.variant == 'E6' else (None, None)
    cfg = config(target, args.variant)
    identity = make_identity(cfg, args.variant, manifest, cache)
    manifest_path = target / 'run_manifest.json'
    if manifest_path.is_file() and json.loads(manifest_path.read_text(encoding='utf-8'))['identity'] != identity:
        raise RuntimeError('Saved run identity differs from current configuration')
    if not manifest_path.exists():
        write_json(manifest_path, dict(identity=identity, python=platform.python_version(), torch=str(torch.__version__),
                                       cuda=torch.version.cuda, faiss=faiss.__version__, gpu=torch.cuda.get_device_name(),
                                       steps_per_epoch=STEPS, total_steps=20*STEPS,
                                       timezone='Asia/Taipei', created=stamp()))
    console.phase(f'[{args.variant}] B256, AMP/AC, {STEPS} steps/epoch, split {manifest["sha256"][:12]}')
    if args.evaluate:
        pending_evaluation(cfg, manifest, target, identity, console, parser_db)
        return
    checkpoints = sorted((target / 'checkpoints').glob('E[0-9][0-9][0-9].pth'))
    if args.resume != bool(checkpoints) and not args.smoke:
        raise RuntimeError('Use --resume for an existing checkpoint' if checkpoints else 'No checkpoint to resume')
    proof_path = target / 'preflight' / 'b256.json'
    proven = proof_path.is_file() and json.loads(proof_path.read_text(encoding='utf-8')).get('identity') == identity
    if args.smoke or not proven:
        smoke_cfg = config(target / 'preflight', args.variant)
        default_setup(smoke_cfg, argparse.Namespace(eval_only=False))
        efficiency = preflight(smoke_cfg, manifest, identity, console, parser_db)
        if cache:
            efficiency['parser_cache'] = cache
        write_json(target / 'efficiency.json', efficiency)
        write_json(proof_path, dict(identity=identity, status='passed', time=stamp()))
        torch.cuda.empty_cache()
        if args.smoke:
            return
    if not checkpoints or checkpoints[-1].name != 'E020.pth':
        default_setup(cfg, argparse.Namespace(eval_only=False))
        trainer = PilotTrainer(cfg, manifest, identity, console, parser_db)
        if checkpoints:
            trainer.resume(checkpoints[-1])
        TrainerBase.train(trainer, trainer.start_epoch, 20, STEPS)
        del trainer
        torch.cuda.empty_cache()
    write_json(target / 'run_state.json', dict(status='validating_E20', updated=stamp()))
    pending_evaluation(cfg, manifest, target, identity, console, parser_db)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=RUNS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--resume', action='store_true')
    mode.add_argument('--evaluate', action='store_true', help='Evaluate only E020')
    args = parser.parse_args()
    target = BASE / RUNS[args.variant]
    for subdir in ('checkpoints', 'features', 'val', 'logs', 'metrics', 'preflight'):
        (target / subdir).mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('workspace_safety', PROJECT / 'repo/safety_utils.py')
    safety = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(safety)
    action = 'smoke' if args.smoke else 'evaluate' if args.evaluate else 'train'
    log_path = target / 'logs' / f'{action}.log'
    with log_path.open('a', encoding='utf-8', buffering=1) as log:
        console = TrainingConsole(sys.stdout, log)
        started = None
        try:
            with safety.writer_lock(PROJECT / 'run'), redirect_stdout(log), redirect_stderr(log):
                console.phase(f'[{args.variant}] {action} log {log_path}')
                floor = 2 if args.evaluate or args.smoke else 18
                if shutil.disk_usage(BASE).free < floor*2**30:
                    raise RuntimeError(f'Insufficient free disk space ({floor} GiB required to start)')
                started = stamp()
                write_json(target / 'run_state.json', dict(status=action, started=started))
                run(args, console)
                write_json(target / 'run_state.json', dict(status='smoke_passed' if args.smoke else 'complete',
                                                         started=started, ended=stamp()))
                from pilot_summary import report
                report()
            return 0
        except KeyboardInterrupt:
            if started is not None:
                write_json(target / 'run_state.json', dict(status='interrupted', started=started, ended=stamp()))
            console.phase(f'[{args.variant}] interrupted')
            return 130
        except ParserBlocked as exc:
            if started is not None:
                write_json(target / 'run_state.json', dict(status='blocked', started=started, ended=stamp(), error=str(exc)))
            console.phase(f'[{args.variant}] blocked, {exc}')
            from pilot_summary import report
            report()
            return 3
        except Exception as exc:
            traceback.print_exc(file=log)
            if started is not None:
                write_json(target / 'run_state.json', dict(status='failed', started=started, ended=stamp(),
                                                         error=f'{type(exc).__name__}: {exc}'))
            console.phase(f'[{args.variant}] {type(exc).__name__} {exc}')
            return 1
        finally:
            console.close()


if __name__ == '__main__':
    raise SystemExit(main())
