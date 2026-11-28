"""E20 Plain evaluation for the frozen CARGO validation protocols."""

import json
import os
import time

import numpy as np
import torch

from fastreid.data import build_reid_test_loader
from fastreid.data.common import CommDataset
from fastreid.data.transforms import build_transforms
from fastreid.evaluation.rank import evaluate_rank
from fastreid.utils.compute_dist import build_dist
from pilot_data import write_json
from pilot_parts import ParsingDataset


MILESTONES = (5, 10, 15, 20)


@torch.no_grad()
def extract(cfg, model, cargo, rows, nq, parser_db):
    items = [(str(cargo / key), pid, eval_cam, view) for key, pid, _, view, eval_cam in rows]
    transforms = build_transforms(cfg, is_train=False)
    dataset = (ParsingDataset(items, transforms, parser_db, False) if parser_db is not None
               else CommDataset(items, transforms, relabel=False))
    loader, _ = build_reid_test_loader(dataset, cfg.TEST.IMS_PER_BATCH, nq, num_workers=0)
    features = []
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    forward_seconds = 0
    try:
        for batch in loader:
            begin.record()
            output = model(batch)
            end.record()
            features.append(output.cpu().float())
            forward_seconds += begin.elapsed_time(end) / 1000
    finally:
        if isinstance(dataset, ParsingDataset):
            dataset.close()
    features = torch.cat(features).numpy()
    if features.shape != (len(rows), 1536) or not np.isfinite(features).all():
        raise ValueError(f'Invalid validation embeddings: {features.shape}')
    return features, forward_seconds


def score(features, pids, cameras, nq):
    features = torch.from_numpy(features)
    distance = build_dist(features[:nq], features[nq:], 'cosine')
    cmc, aps, _ = evaluate_rank(distance, pids[:nq], pids[nq:], cameras[:nq], cameras[nq:],
                                max_rank=1, use_cython=False)
    return dict(rank1_pct=float(cmc[0])*100, map_pct=float(np.mean(aps))*100, valid_queries=len(aps))


def evaluate(cfg, model, cargo, manifest, run, checkpoint_hash, note, identity, parser_db=None):
    model.eval()
    torch.cuda.empty_cache()
    folder = run / 'features' / 'E020'
    folder.mkdir(parents=True, exist_ok=True)
    expected = dict(split_hash=manifest['sha256'], checkpoint_hash=checkpoint_hash,
                    config_hash=identity['config_hash'])
    for protocol, split in manifest['protocols'].items():
        path = folder / f'{protocol}.npz'
        metrics = run / 'val' / f'E020_{protocol}_plain.json'
        if metrics.exists():
            previous = json.loads(metrics.read_text(encoding='utf-8'))
            if path.is_file() and previous['status'] == 'ok' and all(previous.get(k) == v for k, v in expected.items()):
                continue
        rows = split['query'] + split['gallery']
        nq = split['query_count']
        if not path.is_file():
            note(f'[VAL] E020 {protocol}, extracting {len(rows)} images')
            start = time.perf_counter()
            features, forward_seconds = extract(cfg, model, cargo, rows, nq, parser_db)
            temporary = path.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                np.savez(stream, features=features, paths=[r[0] for r in rows], pids=[r[1] for r in rows],
                         camera=[r[2] for r in rows], view=[r[3] for r in rows],
                         eval_camera=[r[4] for r in rows], nq=nq, forward_seconds=forward_seconds,
                         extract_seconds=time.perf_counter()-start, **expected)
            os.replace(temporary, path)
        with np.load(path, allow_pickle=False) as data:
            if any(str(data[key]) != value for key, value in expected.items()):
                raise RuntimeError(f'Mismatched E020 embeddings: {path}')
            f, p, c = data['features'], data['pids'], data['eval_camera']
            extract_time, forward_time = float(data['extract_seconds']), float(data['forward_seconds'])
        start = time.perf_counter()
        result = dict(status='ok', experiment_id=identity['variant'], dataset='CARGO/train validation',
                      protocol=protocol, postproc='plain', epoch=20, query_count=nq, gallery_count=len(rows)-nq,
                      extract_seconds=extract_time, forward_seconds=forward_time, **expected)
        result.update(score(f, p, c, nq))
        if result['valid_queries'] != split['valid_queries']:
            raise RuntimeError(f'Valid query count mismatch in {protocol}')
        result['postprocess_seconds'] = time.perf_counter()-start
        result['eval_seconds'] = result['extract_seconds'] + result['postprocess_seconds']
        write_json(metrics, result)
        note(f'[VAL] E020 {protocol} R1 {result["rank1_pct"]:.2f} mAP {result["map_pct"]:.2f}')
