"""Run the foreground E6 SRCPS pilot on the frozen E3/E4 setup."""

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
RUNS = dict(E6='E6_srcps')
SUMMARY = BASE / 'E6_srcps'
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
def apply_experiment(model, enabled=True):
    backbone = model.backbone
    if backbone.graph_per_query or backbone.gtop_k != 64:
        raise RuntimeError('SRCPS requires the original shared Cosine Top-64 graph')
    backbone.pilot_srcps = enabled
    return model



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


def training_dataset(cfg, manifest):
    protocol = object.__new__(DATASET_REGISTRY.get('CARGO_VAL'))
    items = protocol._items([str(CARGO / row[0]) for row in manifest['train']], is_train=True)
    return CommDataset(items, build_transforms(cfg, is_train=True), True)


def append_json(path, row):
    with path.open('ab') as stream:
        stream.write(json_bytes(row) + b'\n')


def stamp():
    return datetime.now(TAIPEI).isoformat(timespec='seconds')


class PilotTrainer(DefaultTrainer):
    def __init__(self, cfg, manifest, identity, console, selector=True):
        self.selector = selector
        self.manifest = manifest
        self.identity = identity
        self.variant = identity['variant']
        self.console = console
        self.run_dir = Path(cfg.OUTPUT_DIR)
        super().__init__(cfg)
        assert self.iters_per_epoch == STEPS
        self.checkpointer.save_dir = str(self.run_dir / 'checkpoints')

    def build_model(self, cfg):
        return apply_experiment(super().build_model(cfg), self.selector)

    def build_train_loader(self, cfg):
        dataset = training_dataset(cfg, self.manifest)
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
        self.fallback_counts = torch.zeros((2, 3), dtype=torch.int64, device="cuda")
        self.step_timer = []
        self.stream_elapsed = []
        self.stream_start = torch.cuda.Event(enable_timing=True)
        self.stream_end = torch.cuda.Event(enable_timing=True)
        self.epoch_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        self.console.phase(f'[{self.variant}] Epoch {self.epoch+1:03d}/020')

    def run_step(self):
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
        reasons = self.model.backbone.pilot_srcps_fallback
        self.fallback_counts += (reasons.unsqueeze(-1) == reasons.new_tensor([1, 2, 3])).sum(dim=0)
        self.console.progress(dict(epoch=self.epoch+1, epochs=20, step=self.iter % STEPS + 1, total=STEPS,
                                   loss=loss, reserved_gib=torch.cuda.memory_reserved() / 2**30))

    def diagnostics(self, epoch):
        counts = self.fallback_counts.cpu().tolist()
        row = {branch: dict(zip(('constant_scores', 'invalid_features', 'invalid_selection'), values))
               for branch, values in zip(('INV', 'SPE'), counts)}
        append_json(self.run_dir / 'metrics' / 'selector_fallbacks.jsonl', dict(epoch=epoch, **row))
        if any(sum(values) for values in counts):
            self.console.phase(f'[SRCPS FALLBACK] E{epoch:03d} {row}')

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


def preflight(target, manifest, identity, console):
    """Compare real B256 optimizer steps with isolated, equally seeded trainers."""
    import gc

    results = {}
    for enabled in (False, True):
        name = 'srcps' if enabled else 'original'
        cfg = config(target / 'preflight' / name, 'E6')
        default_setup(cfg, argparse.Namespace(eval_only=False))
        trainer = PilotTrainer(cfg, manifest, identity, console, selector=enabled)
        torch.cuda.reset_peak_memory_stats()
        records = []
        measured = []
        with EventStorage(0) as storage:
            for step in range(12):
                trainer.iter = storage.iter = step
                scale = trainer.grad_scaler.get_scale()
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                trainer.run_step()
                end.record()
                end.synchronize()
                loss = float(storage.latest()['total_loss'][0])
                if not math.isfinite(loss):
                    raise RuntimeError(f'{name} produced nonfinite loss at step {step+1}')
                finite = trainer.grad_scaler.get_scale() >= scale
                reasons = trainer.model.backbone.pilot_srcps_fallback if enabled else None
                fallback = [] if reasons is None else [(reasons == i).sum(0).tolist() for i in (1, 2, 3)]
                measuring = step >= 2 and finite
                row = dict(step=step+1, loss=loss, finite_update=finite, measured=measuring, cuda_ms=begin.elapsed_time(end),
                           fallback=fallback, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                           peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
                records.append(row)
                append_json(target/'preflight/gpu_steps.jsonl', dict(selector=name, time=stamp(), **row))
                console.phase(f'[B256 SMOKE] {name} step {step+1}, finite update {finite}')
                if measuring:
                    measured.append(row)
                elif measured:
                    raise RuntimeError(f'{name} stopped producing finite gradients after AMP warmup')
                if len(measured) == 5:
                    break
        if len(measured) != 5:
            raise RuntimeError(f'{name} could not complete five finite B256 updates')
        results[name] = dict(steps=records, mean_step_ms=statistics.mean(r['cuda_ms'] for r in measured),
                             peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                             peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                             parameters=sum(p.numel() for p in trainer.model.parameters()))
        del trainer
        gc.collect()
        torch.cuda.empty_cache()
    assert results['original']['parameters'] == results['srcps']['parameters']
    return results


def pending_evaluation(cfg, manifest, run, identity, console):
    path = run / 'checkpoints' / 'E020.pth'
    digest = sha(path)
    metric_paths = [run / 'val' / f'E020_{protocol}_plain.json' for protocol in PROTOCOLS]
    complete = all((run/'features/E020'/f'{protocol}.npz').is_file() and p.is_file()
                   and json.loads(p.read_text(encoding='utf-8')).get('status') == 'ok'
                   and json.loads(p.read_text(encoding='utf-8')).get('checkpoint_hash') == digest
                   for protocol, p in zip(PROTOCOLS, metric_paths, strict=True))
    if not complete:
        build_cfg = cfg.clone()
        build_cfg.defrost()
        build_cfg.MODEL.HEADS.NUM_CLASSES = 2250
        build_cfg.freeze()
        state = torch.load(path, map_location='cpu', weights_only=True)
        validate_checkpoint(state, identity)
        model = apply_experiment(DefaultTrainer.build_model(build_cfg), True)
        model.load_state_dict(state['model'], strict=True)
        del state
        evaluate(build_cfg, model, CARGO, manifest, run, digest, console.phase, identity)
    rows = [json.loads(file.read_text(encoding='utf-8')) for file in metric_paths]
    write_json(run / 'metrics' / 'E020_plain.json', rows)
    from pilot_summary import protocol_csv
    protocol_csv(run / 'metrics' / 'E020_plain_by_protocol.csv', rows)
    lines = ['# E6 SRCPS E020 Plain', '', f'Checkpoint SHA256: {digest}', '',
             '| Protocol | Rank-1 % | mAP % | Query | Gallery | Valid query |',
             '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append('| {protocol} | {rank1_pct:.2f} | {map_pct:.2f} | {query_count} | '
                     '{gallery_count} | {valid_queries} |'.format(**row))
    (run / 'metrics' / 'E020_plain.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if any(row['status'] != 'ok' for row in rows):
        raise RuntimeError('Some E20 Plain protocols are pending; use --evaluate')


def make_identity(cfg, variant, manifest):
    if sha(WEIGHTS) != WEIGHT_SHA:
        raise RuntimeError('PersonViT E240 checksum mismatch')
    return dict(variant=variant, upstream=UPSTREAM, source=source_identity(), weight_hash=WEIGHT_SHA,
                config_hash=hashlib.sha256(cfg.dump().encode()).hexdigest(), split_hash=manifest['sha256'])


def save_setup(cfg, manifest, target, identity):
    reference = config(BASE / 'E5_lightweight_expert')
    cfg_map = cfg.clone()
    cfg_map.defrost()
    cfg_map.MODEL.BACKBONE.pop('PILOT_VARIANT')
    cfg_map.OUTPUT_DIR = reference.OUTPUT_DIR
    if cfg_map.dump() != reference.dump():
        raise RuntimeError('SRCPS resolved training settings differ from the common Pilot')
    (target/'config/resolved.yaml').write_text(cfg.dump(), encoding='utf-8')
    write_json(target/'config/diff.json', dict(backbone_selector='SRCPS A+D', training_overrides={},
                                              output_dir=str(target), spec_table_steps=200,
                                              frozen_baseline_steps=STEPS))
    record = dict(identity=identity, python=platform.python_version(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, faiss=faiss.__version__, batch=cfg.SOLVER.IMS_PER_BATCH,
                  steps_per_epoch=STEPS, total_steps=STEPS*20, seed=cfg.SEED,
                  training_images=len(manifest['train']), validation_images=len(manifest['query'])+len(manifest['gallery']),
                  train_ids=len({r[1] for r in manifest['train']}), validation_ids=len(manifest['val_ids']),
                  mode='RGB only', old_parser_and_depth_cache_access=False)
    write_json(target/'preflight/manifest.json', record)
    return record


def run(args, console):
    runtime_setup()
    manifest = read_frozen_split(SHARED / 'split_manifest.json', BASE / 'split_manifest.json')
    target = BASE / RUNS[args.variant]
    actual_steps = len(manifest['train']) // 256
    if actual_steps != STEPS:
        raise RuntimeError(f'Frozen loader now calculates {actual_steps} steps instead of {STEPS}')
    cfg = config(target, args.variant)
    identity = make_identity(cfg, args.variant, manifest)
    record = save_setup(cfg, manifest, target, identity)
    for name in ('unit_tests.json', 'regression.json'):
        proof = target / 'preflight' / name
        if not proof.is_file():
            raise RuntimeError(f'Missing CPU preflight {proof.name}; run pilot_srcps_checks.py')
        result = json.loads(proof.read_text(encoding='utf-8'))
        if result.get('status') != 'passed' or result.get('identity') != identity:
            raise RuntimeError(f'Unverified or stale CPU preflight {proof.name}; rerun pilot_srcps_checks.py')
    manifest_path = target / 'run_manifest.json'
    if manifest_path.is_file() and json.loads(manifest_path.read_text(encoding='utf-8'))['identity'] != identity:
        raise RuntimeError('Saved run identity differs from current configuration')
    if not manifest_path.exists():
        write_json(manifest_path, dict(record, gpu=torch.cuda.get_device_name(),
                                       timezone='Asia/Taipei', created=stamp()))
    console.phase(f'[{args.variant}] B256, AMP/AC, {STEPS} steps/epoch, split {manifest["sha256"][:12]}')
    if args.evaluate:
        pending_evaluation(cfg, manifest, target, identity, console)
        return
    checkpoints = sorted((target / 'checkpoints').glob('E[0-9][0-9][0-9].pth'))
    if args.resume != bool(checkpoints) and not args.smoke:
        raise RuntimeError('Use --resume for an existing checkpoint' if checkpoints else 'No checkpoint to resume')
    proof_path = target / 'preflight' / 'gpu_b256.json'
    proof = json.loads(proof_path.read_text(encoding='utf-8')) if proof_path.is_file() else {}
    proven = proof.get('identity') == identity and proof.get('status') == 'passed'
    if args.smoke or not proven:
        try:
            efficiency = preflight(target, manifest, identity, console)
        except Exception as exc:
            write_json(proof_path, dict(identity=identity, status='failed', error=str(exc), time=stamp()))
            raise
        write_json(target / 'efficiency.json', efficiency)
        write_json(proof_path, dict(identity=identity, status='passed', measurements=efficiency, time=stamp()))
        if args.smoke:
            return
    if not checkpoints or checkpoints[-1].name != 'E020.pth':
        default_setup(cfg, argparse.Namespace(eval_only=False))
        trainer = PilotTrainer(cfg, manifest, identity, console)
        if checkpoints:
            trainer.resume(checkpoints[-1])
        TrainerBase.train(trainer, trainer.start_epoch, 20, STEPS)
        del trainer
        torch.cuda.empty_cache()
    write_json(target / 'run_state.json', dict(status='validating_E20', updated=stamp()))
    pending_evaluation(cfg, manifest, target, identity, console)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=RUNS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--resume', action='store_true')
    mode.add_argument('--evaluate', action='store_true', help='Evaluate only E020')
    parser.add_argument('--accept-181-steps', action='store_true',
                        help='Confirm the frozen Pilot schedule of 181, instead of spec table 200')
    args = parser.parse_args()
    if not (args.smoke or args.evaluate or args.accept_181_steps):
        parser.error('Formal E6 requires confirmed 181 steps per epoch. The spec table says 200.')
    target = BASE / RUNS[args.variant]
    for subdir in ('checkpoints', 'config', 'features', 'val', 'logs', 'metrics', 'preflight'):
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
                if not args.smoke:
                    write_json(target / 'run_state.json', dict(status=action, started=started))
                run(args, console)
                if not args.smoke:
                    from pilot_srcps_report import report
                    report(target)
                    write_json(target / 'run_state.json', dict(status='complete', started=started, ended=stamp()))
            return 0
        except KeyboardInterrupt:
            if started is not None and not args.smoke:
                write_json(target / 'run_state.json', dict(status='interrupted', started=started, ended=stamp()))
            console.phase(f'[{args.variant}] interrupted')
            return 130
        except Exception as exc:
            traceback.print_exc(file=log)
            if started is not None and not args.smoke:
                write_json(target / 'run_state.json', dict(status='failed', started=started, ended=stamp(),
                                                         error=f'{type(exc).__name__}: {exc}'))
            console.phase(f'[{args.variant}] {type(exc).__name__} {exc}')
            return 1
        finally:
            console.close()


if __name__ == '__main__':
    raise SystemExit(main())
