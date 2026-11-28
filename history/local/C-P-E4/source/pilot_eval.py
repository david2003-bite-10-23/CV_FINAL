"""Extract validation embeddings and apply the three pinned retrieval protocols."""

import csv
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from fastreid.data import build_reid_test_loader
from fastreid.data.common import CommDataset
from fastreid.data.transforms import build_transforms
from fastreid.evaluation.rank import evaluate_rank
from fastreid.utils.compute_dist import build_dist
from fastreid.utils.env import RandomState
from pilot_data import DepthDataset, write_json


METHODS = ('plain', 'aqe', 'reranking')
MILESTONES = (5, 10, 15, 20)
REFERENCE = {
    'plain': dict(ALL=(94.00, 87.88), AG=(89.60, 86.00), AA=(91.16, 84.60), GG=(96.80, 92.98)),
    'aqe': dict(ALL=(93.60, 92.36), AG=(88.80, 89.92), AA=(91.57, 89.60), GG=(96.40, 95.46)),
}


def aqe(features, nq, k=2, alpha=3.0):
    # From upstream tools/posthoc_val.py. Keep its argsort and weighting order.
    def l2n(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    g = features[nq:]
    similarity = g @ g.T
    idx = np.argsort(-similarity, axis=1)[:, :k + 1]
    w = np.take_along_axis(similarity, idx, 1).clip(0) ** alpha
    g2 = l2n((w[..., None] * g[idx]).sum(1))
    similarity = features[:nq] @ g2.T
    idx = np.argsort(-similarity, axis=1)[:, :k]
    w = np.take_along_axis(similarity, idx, 1).clip(0) ** alpha
    q2 = l2n(features[:nq] + (w[..., None] * g2[idx]).sum(1))
    return np.concatenate([q2, g2])


def score(features, pids, cameras, nq, method):
    features = torch.from_numpy(features)
    if method == 'aqe':
        expanded = aqe(F.normalize(features, dim=1).numpy(), nq)
        distance = -(expanded[:nq] @ expanded[nq:].T)
    else:
        q, g = features[:nq], features[nq:]
        distance = build_dist(q, g, 'cosine')
        if method == 'reranking':
            jaccard = build_dist(F.normalize(q, dim=1), F.normalize(g, dim=1), 'jaccard', k1=20, k2=6)
            distance = 0.7 * jaccard + 0.3 * distance
    cmc, aps, _ = evaluate_rank(distance, pids[:nq], pids[nq:], cameras[:nq], cameras[nq:],
                                max_rank=1, use_cython=False)
    return dict(rank1_pct=float(cmc[0]) * 100, map_pct=float(np.mean(aps)) * 100, valid_queries=len(aps))


def eval_dataset(cfg, cargo, cache, rows):
    items = [(str(cargo / key), pid, eval_cam, view) for key, pid, _, view, eval_cam in rows]
    transform = build_transforms(cfg, is_train=False)
    if cfg.MODEL.BACKBONE.PILOT_VARIANT == 'E3':
        return DepthDataset(items, transform, cache, False)
    return CommDataset(items, transform, relabel=False)


@torch.no_grad()
def extract(cfg, model, cargo, cache, rows, nq, timing=None):
    dataset = eval_dataset(cfg, cargo, cache, rows)
    loader, _ = build_reid_test_loader(dataset, cfg.TEST.IMS_PER_BATCH, nq, num_workers=0)
    pieces = []
    if timing is not None:
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        timing['forward_seconds'] = 0.0
    try:
        for batch in loader:
            if timing is not None:
                begin.record()
            output = model(batch)
            if timing is not None:
                end.record()
            pieces.append(output.cpu().float())
            if timing is not None:
                timing['forward_seconds'] += begin.elapsed_time(end) / 1000
    finally:
        if isinstance(dataset, DepthDataset):
            dataset.close()
    features = torch.cat(pieces).numpy()
    if features.shape != (len(rows), 1536) or not np.isfinite(features).all():
        raise ValueError(f'Invalid validation features {features.shape}')
    return features


def evaluate(cfg, model, cargo, cache, manifest, run, epoch, checkpoint_hash, note):
    prior_rng = RandomState()
    rng = prior_rng.state_dict()
    was_training = model.training
    model.eval()
    torch.cuda.empty_cache()
    try:
        for protocol, split in manifest['protocols'].items():
            folder = run / 'features' / f'E{epoch:03d}'
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f'{protocol}.npz'
            rows = split['query'] + split['gallery']
            nq = split['query_count']
            expected = dict(split_hash=manifest['sha256'], checkpoint_hash=checkpoint_hash)
            if not path.is_file():
                note(f'[VAL] E{epoch:03d} {protocol} extract {len(rows)} images')
                start = time.perf_counter()
                timing = {}
                features = extract(cfg, model, cargo, cache, rows, nq, timing)
                temporary = path.with_suffix('.tmp')
                with temporary.open('wb') as stream:
                    np.savez(stream, features=features, paths=[r[0] for r in rows], pids=[r[1] for r in rows],
                             camera=[r[2] for r in rows], view=[r[3] for r in rows], eval_camera=[r[4] for r in rows],
                             nq=nq, extract_seconds=time.perf_counter() - start, **timing, **expected)
                os.replace(temporary, path)
            with np.load(path, allow_pickle=False) as data:
                if any(str(data[key]) != value for key, value in expected.items()):
                    raise RuntimeError(f'Mismatched features: {path}')
                f, p, c = data['features'], data['pids'], data['eval_camera']
                extract_time = float(data['extract_seconds'])
                forward_time = float(data['forward_seconds'])
            for method in METHODS:
                result_path = run / 'val' / f'E{epoch:03d}_{protocol}_{method}.json'
                if result_path.is_file():
                    result = json.loads(result_path.read_text(encoding='utf-8'))
                    if all(result.get(key) == value for key, value in expected.items()) and result['status'] == 'ok':
                        continue
                start = time.perf_counter()
                result = dict(status='ok', protocol=protocol, postproc=method, epoch=epoch,
                              query_count=nq, gallery_count=len(rows) - nq, extract_seconds=extract_time,
                              forward_seconds=forward_time, **expected)
                try:
                    result.update(score(f, p, c, nq, method))
                    assert result['valid_queries'] == split['valid_queries']
                except (RuntimeError, MemoryError, ValueError, AssertionError) as exc:
                    result.update(status='pending', error=f'{type(exc).__name__}: {exc}')
                result['postprocess_seconds'] = time.perf_counter() - start
                write_json(result_path, result)
                if result['status'] == 'ok':
                    note(f'[VAL] E{epoch:03d} {protocol} {method} R1 {result["rank1_pct"]:.2f} mAP {result["map_pct"]:.2f}')
                else:
                    note(f'[VAL] E{epoch:03d} {protocol} {method} {result["error"]}')
    finally:
        model.train(was_training)
        prior_rng.load_state_dict(rng)


def report(base, manifest, experiments):
    columns = ('experiment', 'epoch', 'split', 'split_hash', 'postproc', 'protocol', 'rank1_pct', 'map_pct',
               'valid_queries', 'query_count', 'gallery_count', 'status', 'checkpoint_hash', 'reference_status',
               'reference_rank1_pct', 'reference_map_pct', 'delta_rank1_pp', 'delta_map_pp')
    rows, lines = [], ['# E3 / E4 20 Epoch', '', 'CARGO train-derived validation. Values are Rank-1 / mAP (%).', '',
                      '| Experiment | Method | ALL | AG | AA | GG |', '|---|---|---|---|---|---|']
    for variant, name in experiments.items():
        run = base / name
        for method in METHODS:
            cells = [name, method]
            for protocol, split in manifest['protocols'].items():
                result_path = run / 'val' / f'E020_{protocol}_{method}.json'
                result = json.loads(result_path.read_text(encoding='utf-8')) if result_path.is_file() else {}
                r1, ap = result.get('rank1_pct'), result.get('map_pct')
                available = result.get('status') == 'ok'
                cells.append(f'{r1:.2f} / {ap:.2f}' if available else 'pending')
                ref_r1, ref_ap = REFERENCE.get(method, {}).get(protocol, (None, None))
                rows.append(dict(experiment=variant, epoch=20, split='CARGO/train validation',
                                 split_hash=manifest['sha256'], postproc=method, protocol=protocol,
                                 rank1_pct=r1 if available else None, map_pct=ap if available else None,
                                 valid_queries=split['valid_queries'], query_count=split['query_count'],
                                 gallery_count=split['gallery_count'], checkpoint_hash=result.get('checkpoint_hash'),
                                 status=result.get('status', 'pending'),
                                 reference_status='external_reference' if ref_r1 is not None else 'reference_pending',
                                 reference_rank1_pct=ref_r1, reference_map_pct=ref_ap,
                                 delta_rank1_pp=r1-ref_r1 if available and ref_r1 is not None else None,
                                 delta_map_pp=ap-ref_ap if available and ref_ap is not None else None))
            lines.append('| ' + ' | '.join(cells) + ' |')
    csv_path = base / 'comparison_e20.csv'
    with csv_path.with_suffix('.tmp').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(csv_path.with_suffix('.tmp'), csv_path)
    curve_path = base / 'validation_curve.csv'
    fields = ('experiment', 'epoch', 'protocol', 'postproc', 'status', 'rank1_pct', 'map_pct', 'valid_queries',
              'query_count', 'gallery_count', 'extract_seconds', 'forward_seconds', 'postprocess_seconds', 'checkpoint_hash')
    with curve_path.with_suffix('.tmp').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for variant, name in experiments.items():
            for path in sorted((base / name / 'val').glob('E*.json')):
                row = json.loads(path.read_text(encoding='utf-8'))
                writer.writerow(dict(experiment=variant, **row))
    os.replace(curve_path.with_suffix('.tmp'), curve_path)
    summary = base / 'summary.md'
    summary.with_suffix('.tmp').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    os.replace(summary.with_suffix('.tmp'), summary)
