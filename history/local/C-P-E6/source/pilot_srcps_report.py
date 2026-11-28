"""Summarize completed compatible runs and the measured SRCPS diagnostics."""

import json
from pathlib import Path

from pilot_data import PROTOCOLS


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def report(target):
    setup = read(target/'preflight/manifest.json')
    split = setup['identity']['split_hash']
    lines = ['# E6 SRCPS', '', 'E020 Plain on the frozen CARGO train-derived validation split. Values are Rank-1 / mAP.',
             'Source configurations and the per-protocol sample counts are recorded in the JSON outputs.', '',
             '| Run | ALL | AG | AA | GG |', '|---|---|---|---|---|']
    runs = {'E3 Depth B3': 'E3_depth_b3', 'E4 Token Mask': 'E4_token_mask',
            'E5 Lightweight Experts': 'E5_lightweight_expert', 'E6 SRCPS': target.name,
            'E7 MLP Switch Router': 'E7_mlp_switch_router'}
    lines.append('| PersonViT + 4E | — | — | — | — |')
    for name, folder in runs.items():
        values = []
        for protocol in PROTOCOLS:
            result = read(target.parent/folder/'val'/f'E020_{protocol}_plain.json', {})
            compatible = (result.get('split_hash') == split and result.get('status') == 'ok'
                          and result.get('epoch') == 20 and result.get('postproc') == 'plain')
            values.append(f'{result["rank1_pct"]:.2f} / {result["map_pct"]:.2f}' if compatible else '—')
        lines.append('| ' + ' | '.join([name, *values]) + ' |')
    lines.extend(['', 'Baseline deltas remain unavailable without a verified baseline result under the same protocol.',
                  'Selection is the sole research change. See config/diff.json and preflight/regression.json.'])
    diagnostics = read(target/'preflight/selector_diagnostics.json')
    if diagnostics:
        lines.extend(['', '## Training-sample selector diagnostics', '', diagnostics['weight_source'], '',
                      '| Population | n | INV redundancy Δ | SPE redundancy Δ | INV raw cosine Δ | SPE raw cosine Δ | INV replaced | SPE replaced | Overlap count Δ | Union Δ | Fallbacks INV / SPE |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for name, row in {'Overall': diagnostics['overall'], **diagnostics['by_view']}.items():
            a, b, c = row['INV'], row['SPE'], row['cross']
            values = [a['delta_redundancy']['mean'], b['delta_redundancy']['mean'], a['delta_raw']['mean'],
                      b['delta_raw']['mean'], a['replaced']['mean'], b['replaced']['mean'],
                      c['intersection_delta']['mean'], c['union_new']['mean'] - c['union_base']['mean']]
            counts = f'{sum(a["fallback"].values())} / {sum(b["fallback"].values())}'
            lines.append(f'| {name} | {row["samples"]} | ' + ' | '.join(f'{v:.4f}' for v in values) + f' | {counts} |')
    gpu = read(target/'preflight/gpu_b256.json', {})
    if gpu.get('status') == 'passed':
        lines.extend(['', '## B256 AMP + AC optimizer preflight', '',
                      '| Selector | Mean measured step (ms) | Peak allocated GiB | Peak reserved GiB |', '|---|---:|---:|---:|'])
        for name, item in gpu['measurements'].items():
            lines.append('| {} | {:.2f} | {:.3f} | {:.3f} |'.format(name, item['mean_step_ms'],
                         item['peak_allocated_gib'], item['peak_reserved_gib']))
    elif gpu.get('status') == 'failed':
        lines.extend(['', f'B256 preflight failed. {gpu["error"]}'])
    else:
        lines.extend(['', 'B256 preflight pending.'])
    lines.extend(['', 'The selector diagnostics describe feature selection. E020 mAP determines retrieval performance.',
                  'The project uses one seed. A 120-epoch decision needs the verified baseline and measured E020 metrics.'])
    (target/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    report(Path(__file__).resolve().parents[2]/'E6_srcps')
