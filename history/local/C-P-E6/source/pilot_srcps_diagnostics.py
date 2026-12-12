"""Compare selectors on identical real features from the fixed training sample."""

import csv
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from fastreid.data.build import fast_batch_collator
from fastreid.data.common import CommDataset
from fastreid.data.transforms import build_transforms
from fastreid.modeling import build_model
from fastreid.utils.env import seed_all_rng
from pilot_srcps import grid_positions, kernel, ordered_indices, original_top64
from pilot_srcps_checks import cpu_model_cfg
from run_pilot import BASE, CARGO, SHARED, WEIGHT_SHA, apply_experiment, read_frozen_split, sha, write_json


def measure(raw, original, selected, features, coords):
    minimum, maximum = raw.amin(1, keepdim=True), raw.amax(1, keepdim=True)
    relevant = (raw - minimum) / (maximum - minimum).clamp_min(1e-8)
    stats = {}
    for label, indices in (('base', original), ('new', selected)):
        vectors = F.normalize(features.gather(1, indices[:, :, None].expand(-1, -1, features.size(-1))).float(),
                              dim=-1, eps=1e-12)
        positions = coords[indices]
        similarities = kernel(vectors, positions, vectors, positions)
        similarities.diagonal(dim1=1, dim2=2).zero_()
        stats[f'{label}_redundancy'] = similarities.amax(2).mean(1)
        stats[f'{label}_raw'] = raw.gather(1, indices).mean(1)
        stats[f'{label}_relevance'] = relevant.gather(1, indices).mean(1)
    matches = (selected[:, :, None] == original[:, None, :]).any(2)
    order = ordered_indices(raw, original)
    stats['preserved_top48'] = (order[:, :48, None] == selected[:, None, :]).any(2).all(1)
    stats['replaced'] = 64 - matches.sum(1)
    for rank in (32, 48, 64, 96):
        stats[f'raw_rank{rank}'] = raw.gather(1, order[:, rank-1:rank]).squeeze(1)
    for lo, hi in ((32, 48), (48, 64), (64, 96)):
        stats[f'gap_{lo}_{hi}'] = stats[f'raw_rank{lo}'] - stats[f'raw_rank{hi}']
    for field in ('redundancy', 'raw', 'relevance'):
        stats[f'delta_{field}'] = stats[f'new_{field}'] - stats[f'base_{field}']
    return {key: value.tolist() for key, value in stats.items()}


def overlay(path, output, groups, patches, sample_group):
    with Image.open(path) as source:
        image = source.convert('RGB').resize((128, 256), Image.Resampling.BILINEAR).convert('RGBA')
    panel = Image.new('RGB', (256, 592), '#efefef')
    panel_draw = ImageDraw.Draw(panel)
    panel_draw.text((5, 5), sample_group, fill='#252525')
    height, width = patches.proj.kernel_size
    row_stride, col_stride = patches.proj.stride
    for i, (title, indices) in enumerate(groups.items()):
        alpha = Image.new('RGBA', image.size)
        draw = ImageDraw.Draw(alpha)
        color = (25, 179, 255) if title.startswith('INV') else (255, 166, 33)
        for j in indices:
            row, col = divmod(j, patches.num_x)
            x, y = col * col_stride, row * row_stride
            draw.rectangle((x, y, x+width-1, y+height-1), fill=(*color, 45), outline=(*color, 130))
        x, y = (i % 2) * 128, (i // 2) * 284 + 24
        panel_draw.text((x + 5, y + 2), title, fill='#252525')
        panel.paste(Image.alpha_composite(image, alpha).convert('RGB'), (x, y + 18))
    panel.save(output)


def summarize(rows):
    result = {'samples': len(rows)}
    for group in ('INV', 'SPE', 'cross'):
        fields = {key: [float(row[group][key]) for row in rows] for key in rows[0][group] if key != 'fallback'}
        result[group] = {key: dict(mean=mean(values), p05=float(np.quantile(values, .05)),
                                   p50=float(np.quantile(values, .5)), p95=float(np.quantile(values, .95)))
                         for key, values in fields.items()}
        if group != 'cross':
            result[group]['fallback'] = {key: sum(row[group]['fallback'] == key for row in rows)
                                         for key in ('constant_scores', 'invalid_features', 'invalid_selection')}
    return result


def main():
    torch.set_num_threads(4)
    target = BASE/'E6_srcps'
    preflight = target/'preflight'
    audit = BASE/'E6_human_part_guided_patch'/'center_bias_audit'
    source = audit/'manifest.csv'
    with source.open(encoding='utf-8-sig', newline='') as stream:
        sample = list(csv.DictReader(stream))
    if len(sample) != 260 or len({r['path'] for r in sample}) != 260:
        raise ValueError('Expected a fixed 260-image training sample')
    manifest = read_frozen_split(SHARED/'split_manifest.json', BASE/'split_manifest.json')
    allowed = {path: (pid, cam, view) for path, pid, cam, view in manifest['train']}
    items = []
    for row in sample:
        pid, cam, view = allowed[row['path']]
        assert (int(row['pid']), int(row['cam']), row['view']) == (pid, cam, view)
        items.append((str(CARGO/row['path']), pid, cam - 1, view))
    cfg = cpu_model_cfg(target)
    seed_all_rng(0)
    model = apply_experiment(build_model(cfg)).eval()
    dataset = CommDataset(items, build_transforms(cfg, is_train=False), relabel=False)
    overlays = preflight/'overlays'
    overlays.mkdir(exist_ok=True)
    visual = {}
    for title, test in (('Aerial', lambda r: r['view'] == 'Aerial'),
                        ('Ground', lambda r: r['view'] == 'Ground'),
                        ('Night-labelled', lambda r: r['lighting'] == 'night')):
        row = next(r for r in sample if test(r) and r['image_id'] not in visual)
        visual[row['image_id']] = title
    with (audit/'diagnostic_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        multi = next((r for r in csv.DictReader(stream)
                      if int(r['instances_at_0_3']) >= 2 and r['image_id'] not in visual), None)
    if multi is not None:
        visual[multi['image_id']] = 'Multi-candidate case (unverified)'
    reasons = (None, 'constant_scores', 'invalid_features', 'invalid_selection')
    rows = []
    begin = 0

    def observe(inv, spe, feat, patches, result):
        coords = grid_positions(patches.num_y, patches.num_x, feat.device)
        new_a, new_b, flags = result
        old_a, old_b = original_top64(inv), original_top64(spe)
        a = measure(inv, old_a, new_a, feat, coords)
        b = measure(spe, old_b, new_b, feat, coords)
        before = (old_a[:, :, None] == old_b[:, None, :]).any(2).sum(1).tolist()
        after = (new_a[:, :, None] == new_b[:, None, :]).any(2).sum(1).tolist()
        for i, (ia, ib) in enumerate(zip(before, after, strict=True)):
            meta = sample[begin+i]
            flags_i = flags[i].tolist()
            row = {k: meta[k] for k in ('image_id', 'path', 'cam', 'view', 'lighting')}
            for label, stats, flag in (('INV', a, flags_i[0]), ('SPE', b, flags_i[1])):
                row[label] = {k: v[i] for k, v in stats.items()}
                row[label]['fallback'] = reasons[flag]
            row['cross'] = dict(intersection_base=ia, intersection_new=ib, intersection_delta=ib-ia,
                                overlap_base=ia/64, overlap_new=ib/64, jaccard_base=ia/(128-ia),
                                jaccard_new=ib/(128-ib), union_base=128-ia, union_new=128-ib)
            indices = {'INV base': old_a[i].tolist(), 'INV new': new_a[i].tolist(),
                       'SPE base': old_b[i].tolist(), 'SPE new': new_b[i].tolist()}
            row['indices'] = indices
            if meta['image_id'] in visual:
                overlay(CARGO/meta['path'], overlays/f'{meta["image_id"]}.png', indices, patches, visual[meta['image_id']])
            rows.append(row)

    model.backbone.pilot_selector_observer = observe
    for begin in range(0, len(items), 8):
        if begin % 64 == 0:
            print(f'SRCPS diagnostic sample {begin}/{len(items)}', flush=True)
        batch = fast_batch_collator([dataset[i] for i in range(begin, min(begin+8, len(items)))])
        with torch.no_grad():
            output = model(batch)
            assert output.shape == (len(batch['images']), 1536) and torch.isfinite(output).all()
    assert len(rows) == len(items) and all(0 <= row[b]['replaced'] <= 16 and row[b]['preserved_top48']
                                          for row in rows for b in ('INV', 'SPE'))
    result = dict(weight_source='shared PersonViT E240 initialization; no verified baseline E20 checkpoint available',
                  weight_sha256=WEIGHT_SHA, split_sha256=manifest['sha256'], sample_sha256=sha(source),
                  overlays=visual, overall=summarize(rows),
                  by_view={view: summarize([r for r in rows if r['view'] == view])
                           for view in ('Aerial', 'Ground')},
                  by_camera={cam: summarize([r for r in rows if r['cam'] == cam])
                             for cam in sorted({r['cam'] for r in rows}, key=int)})
    with (preflight/'per_image.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
    write_json(preflight/'selector_diagnostics.json', result)
    print(f'PASS SRCPS diagnostics on {len(rows)} real train images', flush=True)


if __name__ == '__main__':
    main()
