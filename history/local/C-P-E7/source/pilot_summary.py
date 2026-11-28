"""Comparison exports for the three independent E20 Plain runs."""

import csv
import json
import os

from pilot_data import PROTOCOLS


def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def write_csv(path, rows):
    temp = path.with_suffix('.tmp')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def protocol_csv(path, rows):
    write_csv(path, rows)


def report():
    from run_pilot import BASE, RUNS, SHARED, SUMMARY

    SUMMARY.mkdir(exist_ok=True)
    refs = read(SHARED / 'comparison_reference.json', {})
    groups = {name: refs[name] for name in ('External PersonViT + 4E', 'E4 historical', 'E3 historical')
              if name in refs}
    groups.update({variant: None for variant in ('E5', *RUNS)})
    lines = ['# E5 / E6 / E7 Plain validation', '',
             'Results use CARGO train-derived validation. Values are Rank-1 / mAP (%).',
             'External and historical rows are references, and no new control was trained.', '',
             '| Experiment | ALL | ΔALL mAP (pp) | AG | AA | GG | Params (M) | Counted GFLOPs | B1 p50 ms | Status |',
             '|---|---|---:|---|---|---|---:|---:|---:|---|']
    rows = []
    for variant, reference in groups.items():
        if reference is None:
            run = BASE / ('E5_lightweight_expert' if variant == 'E5' else RUNS[variant])
            scores = {protocol: read(run / 'val' / f'E020_{protocol}_plain.json', {})
                      for protocol in PROTOCOLS}
            status = read(run / 'run_state.json', {}).get('status', 'pending')
            efficiency = read(run / 'efficiency.json', {})
            if not efficiency:
                cpu = read(run / 'preflight' / 'cpu.json', {})
                efficiency = dict(parameters=cpu.get('parameters'))
        else:
            scores, status, efficiency = reference['scores'], reference['status'], {}
        cells = []
        for protocol in PROTOCOLS:
            result = scores.get(protocol, {})
            rank1, ap = result.get('rank1_pct'), result.get('map_pct')
            ext = refs.get('External PersonViT + 4E', {}).get('scores', {}).get(protocol, {})
            cells.append(f'{rank1:.2f} / {ap:.2f}' if rank1 is not None and ap is not None else 'NA')
            if protocol == 'ALL':
                cells.append(f'{ap-ext["map_pct"]:+.2f}' if ap is not None and ext else 'NA')
            rows.append(dict(experiment=variant, epoch=20, dataset='CARGO/train validation', protocol=protocol,
                             postproc='plain', rank1_pct=rank1, map_pct=ap,
                             delta_rank1_pp=rank1-ext['rank1_pct'] if rank1 is not None and ext else None,
                             delta_map_pp=ap-ext['map_pct'] if ap is not None and ext else None,
                             parameters=efficiency.get('parameters'), counted_gflops=efficiency.get('counted_gflops'),
                             b1_p50_ms=efficiency.get('inference', {}).get('1', {}).get('p50_ms'),
                             status=status, query_count=result.get('query_count'), gallery_count=result.get('gallery_count'),
                             valid_queries=result.get('valid_queries'), split_hash=result.get('split_hash'),
                             config_hash=result.get('config_hash'), checkpoint_hash=result.get('checkpoint_hash')))
        count = efficiency.get('parameters')
        flops = efficiency.get('counted_gflops')
        ms = efficiency.get('inference', {}).get('1', {}).get('p50_ms')
        lines.append('| ' + ' | '.join([variant, *cells, f'{count/1e6:.2f}' if count else 'NA',
                                      f'{flops:.2f}' if flops is not None else 'NA',
                                      f'{ms:.2f}' if ms is not None else 'NA', status]) + ' |')
    write_csv(SUMMARY / 'comparison.csv', rows)
    path = SUMMARY / 'comparison.md'
    temporary = path.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    os.replace(temporary, path)
