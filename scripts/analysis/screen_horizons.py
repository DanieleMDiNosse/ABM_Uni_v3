"""A05 horizon/burn-in screening; no policy selection or definitive inference.

Simulate only the longest path, retain native evidence, and use validated prefix
windows. Equal nonoverlapping bands diagnose temporal drift, not stationarity.
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from core.accounting import summarize_window, verify_accounting, write_replica_csv
from scripts.analysis import benchmark_fees as b

METRICS = ['H_per_second', 'fee_flow_per_second', 'lvr_flow_per_second', 'gross_input_per_second',
           'mint_per_second', 'burn_per_second', 'mean_fee', 'smart_dex_share', 'H_return_per_second']


def validate_design(c, archive=b.ROOT):
    required = {'schema_version', 'scope', 'source_scenario', 'prior_design', 'models', 'seeds',
                'static_bps', 'dynamic_policies', 'horizons', 'burnin_fractions', 'band_blocks', 'max_workers'}
    if set(c) != required or type(c['schema_version']) is not int or c['schema_version'] != 1:
        raise ValueError('Require exact horizon-screening v1 design')
    if c['scope'] != 'horizon_screening_not_final':
        raise ValueError('This is screening, not final evaluation')
    for key, allowed in [('models', b.MODELS), ('dynamic_policies', set(b.INFO)-{'static'})]:
        values = c[key]
        if (not isinstance(values, list) or len(values) != len(set(values))
                or (key == 'models' and not values) or any(v not in allowed for v in values)):
            raise ValueError('Invalid '+key)
    if (not c['static_bps'] or len(set(c['static_bps'])) != len(c['static_bps'])):
        raise ValueError('Invalid static grid')
    for value in c['static_bps']:
        b.bps_to_fee(value)
    if (not c['seeds'] or any(type(s) is not int or s < 0 for s in c['seeds'])
            or len(set(c['seeds'])) != len(c['seeds'])):
        raise ValueError('Invalid screening seeds')
    for key in ['source_scenario', 'prior_design']:
        if not isinstance(c[key], str) or Path(c[key]).is_absolute():
            raise ValueError('Require relative '+key)
        if not b._inside(Path(archive).resolve(), c[key]).is_file():
            raise ValueError('Missing '+key)
    prior = yaml.safe_load(b._inside(Path(archive).resolve(), c['prior_design']).read_text())
    used = set(prior['calibration_seeds']+prior['evaluation_seeds'])
    if used & set(c['seeds']):
        raise ValueError('Screening seeds must be fresh relative to prior pilot')
    ends = c['horizons']
    if (not isinstance(ends, list) or not ends or any(type(x) is not int or x < 2 for x in ends)
            or ends != sorted(set(ends))):
        raise ValueError('Require strictly increasing positive horizons')
    if (type(c['band_blocks']) is not int or c['band_blocks'] < 1
            or ends[-1] % c['band_blocks'] or ends[-1]//c['band_blocks'] < 2):
        raise ValueError('Require complete equal-length temporal bands')
    fractions = c['burnin_fractions']
    if (not isinstance(fractions, list) or not fractions or len(set(fractions)) != len(fractions)
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
                   or not 0 <= x < 1 for x in fractions)):
        raise ValueError('Invalid burn-in fractions')
    if type(c['max_workers']) is not int or not 1 <= c['max_workers'] <= 4:
        raise ValueError('Require bounded max_workers in [1,4]')
    return b._inside(Path(archive).resolve(), c['source_scenario'])


def windows(c):
    result = []
    for end in c['horizons']:
        for fraction in c['burnin_fractions']:
            start = int(end*fraction)
            result.append(dict(window=f'prefix_{end}_burn_{start}', kind='prefix', start=start, end=end,
                               burnin_fraction=fraction))
    step = c['band_blocks']
    for start in range(0, c['horizons'][-1], step):
        result.append(dict(window=f'band_{start}_{start+step}', kind='band', start=start, end=start+step,
                           burnin_fraction=None))
    if len({r['window'] for r in result}) != len(result):
        raise ValueError('Burn-in fractions map to duplicate integer windows')
    return result


def window_rows(c, model, policy, seed, data, native):
    verify_accounting(data)
    if data['completed_blocks'] != c['horizons'][-1] or data['seed'] != seed:
        raise ValueError('Screening trajectory identity/horizon mismatch')
    result = []
    for win in windows(c):
        a, end = win['start'], win['end']
        duration = (end-a)*data['block_time']
        fee = b._stats(native['fee_series'][a:end])['mean']
        dex = sum(native['smart_router_dex_exec_count'][a:end])
        cex = sum(native['smart_router_cex_exec_count'][a:end])
        volume = sum(r['gross_input_value_y'] for r in data['paid'] if a <= r['block'] < end)
        for row in summarize_window(data, a, end):
            row = row | dict(model=model, policy=policy, seed=seed, window=win['window'], kind=win['kind'],
                   burnin_fraction=win['burnin_fraction'], duration_seconds=duration,
                   numeraire='token1', mean_fee=fee, smart_dex_execs=dex, smart_cex_execs=cex,
                   smart_dex_share=dex/(dex+cex) if dex+cex else None,
                   gross_input_value_y=volume, gross_input_per_second=volume/duration)
            for dest, field in [('H', 'H_y'), ('fee_flow', 'fee_flow_y'), ('lvr_flow', 'lvr_flow_residual_y'),
                                ('mint', 'mint_count'), ('burn', 'burn_count')]:
                row[dest+'_per_second'] = row[field]/duration
            ret = row['hedged_return_on_initial_capital']
            row['H_return_per_second'] = ret/duration if ret is not None else None
            result.append(row)
    return result


def _plan(c):
    return [dict(model=m, policy=p, seed=s, overrides=overrides |
                 dict(config_name='jedc_revision_A05_horizons_'+m))
            for m in c['models'] for p, overrides in b._policies(c).items() for s in c['seeds']]


def _worker(args):
    root, c, base, seed_count, job, execute = args
    root = Path(root)
    settings = c | dict(blocks=c['horizons'][-1], start_block=0)
    f = b._execute if execute else b._read_run
    t = time.perf_counter()
    _, receipt = f(root, settings, base, seed_count, 'screening', job['model'], job['policy'],
                   job['seed'], job['overrides'])
    home = b._run_path(root, 'screening', job['model'], job['policy'], job['seed'])
    done = json.loads((home/'complete.json').read_text())
    path = b._inside(home, done['attempt'])
    data = json.loads((path/'ledger.json').read_text())
    native = json.loads((path/'native.json').read_text())
    rows = window_rows(c, job['model'], job['policy'], job['seed'], data, native)
    if execute:
        telemetry = root/'telemetry'
        telemetry.mkdir(exist_ok=True)
        b._write(telemetry/f"{job['model']}_{job['policy']}_{job['seed']}.json",
                 dict(worker_seconds_including_validation=time.perf_counter()-t,
                      worker_highwater_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return rows, receipt, job['model'], job['seed']


def _collect(root, c, execute):
    base, seed_count = b._frozen_base(root, c['source_scenario'])
    args = [(str(root), c, base, seed_count, job, execute) for job in _plan(c)]
    rows, receipts = [], defaultdict(list)
    def consume(results):
        for index, (new, receipt, model, seed) in enumerate(results, 1):
            rows.extend(new)
            receipts[model, seed].append(receipt)
            if execute:
                print(f'[horizon-screen] collected {index}/{len(args)} trajectories', flush=True)
    if c['max_workers'] == 1:
        consume(map(_worker, args))
    else:
        with ProcessPoolExecutor(max_workers=c['max_workers']) as pool:
            consume(pool.map(_worker, args))
    b._check_coupling(receipts)
    return rows


def summary_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['model'], row['policy'], row['cohort'], row['window']].append(row)
    result = []
    for (model, policy, cohort, window), group in sorted(grouped.items()):
        for metric in METRICS:
            result.append(dict(model=model, policy=policy, cohort=cohort, window=window,
                               kind=group[0]['kind'], start_block=group[0]['start_block'],
                               end_block_exclusive=group[0]['end_block_exclusive'], metric=metric,
                               **b._stats([r[metric] for r in group])))
    return result


def band_contrasts(rows, c, metrics=METRICS):
    """Adjacent equal-duration time bands, paired by seed, never pooled as replicas."""
    groups = {(r['model'], r['policy'], r['cohort']) for r in rows if r['kind'] == 'band'}
    bands = [w for w in windows(c) if w['kind'] == 'band']
    result = []
    for model, policy, cohort in sorted(groups):
        for first, second in zip(bands, bands[1:]):
            for metric in metrics:
                by = {}
                for win in [first, second]:
                    picked = [r for r in rows if (r['model'], r['policy'], r['cohort'], r['window']) ==
                              (model, policy, cohort, win['window'])]
                    values = {r['seed']: r[metric] for r in picked}
                    if set(values) != set(c['seeds']) or len(picked) != len(c['seeds']):
                        raise ValueError('Missing/duplicate temporal paired seed')
                    by[win['window']] = values
                diffs = [by[second['window']][s]-by[first['window']][s]
                         if by[second['window']][s] is not None and by[first['window']][s] is not None else None
                         for s in c['seeds']]
                stat = b._stats(diffs)
                result.append(dict(model=model, policy=policy, cohort=cohort,
                   first_window=first['window'], second_window=second['window'], metric=metric,
                   n=stat['n'], available_pairs=stat['available'], status=stat['status'],
                   mean_difference=stat['mean'], SD_difference=stat['SD'], ddof=1,
                   MCSE_difference=stat['SD']/math.sqrt(stat['n']) if stat['SD'] is not None else None,
                   interpretation='temporal_drift_diagnostic_not_stationarity_test'))
    return result


def _sources(c):
    return b._sources(c) | {'scripts/analysis/screen_horizons.py', c['prior_design']}


def _manifest(root, c, current=False):
    m = json.loads((root/'manifest.json').read_text())
    if (b._json(m['design']) != b._json(c) or m['plan'] != _plan(c)
            or m['windows'] != windows(c) or set(m['source_hashes']) != _sources(c)):
        raise ValueError('Horizon design/plan/source set mismatch')
    for rel, sha in m['source_hashes'].items():
        p = b._inside(root/'source_snapshot', rel)
        if not p.is_file() or b._hash(p) != sha or (current and b._hash(b.ROOT/rel) != sha):
            raise ValueError('Horizon producer hash mismatch')
    validate_design(c, root/'source_snapshot')
    if yaml.safe_load((root/'design.yml').read_text()) != c:
        raise ValueError('Horizon design snapshot mismatch')


def _tables(rows, c):
    return [('window_replicas.csv', rows), ('summary.csv', summary_rows(rows)),
            ('temporal_paired.csv', band_contrasts(rows, c))]


def verify_screen(output, expected_design=None):
    root = Path(output).resolve()
    c = json.loads((root/'manifest.json').read_text())['design']
    if expected_design is not None and b._json(expected_design) != b._json(c):
        raise ValueError('Expected horizon design mismatch')
    _manifest(root, c)
    rows = _collect(root, c, execute=False)
    for name, values in _tables(rows, c):
        b._compare_csv(root/name, values)
    return dict(scope=c['scope'], trajectories_verified=len(_plan(c)), simulation_max_blocks=c['horizons'][-1],
                window_rows_verified=len(rows), summary_rows_verified=len(summary_rows(rows)),
                temporal_paired_rows_verified=len(band_contrasts(rows, c)), SD_ddof=1,
                no_policy_selection=True, no_stationarity_claim=True)


def run_screen(c, output, resume=False):
    source = validate_design(c)
    windows(c)
    root = Path(output).resolve()
    if root.exists() and not resume:
        raise FileExistsError(root)
    if not root.exists():
        # Validate/resolve all required simulate keys before writing an experiment root.
        b.load_simulation_parameters(source, b.simulate)
        root.mkdir(parents=True)
        for rel in sorted(_sources(c)):
            p = root/'source_snapshot'/rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes((b.ROOT/rel).read_bytes())
        (root/'design.yml').write_text(yaml.safe_dump(c, sort_keys=False))
        b._write(root/'manifest.json', dict(design=c, plan=_plan(c), windows=windows(c),
                 source_hashes={rel: b._hash(b.ROOT/rel) for rel in sorted(_sources(c))},
                 git_head=subprocess.check_output(['git', '-C', str(b.ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                 python=sys.version, numpy=np.__version__, interpretation='screening_not_final_calibration_evaluation'))
    _manifest(root, c, current=True)
    rows = _collect(root, c, execute=True)
    for name, values in _tables(rows, c):
        path = root/name
        if path.exists():
            b._compare_csv(path, values)
        else:
            write_replica_csv(path, values)
    _manifest(root, c, current=True)
    result = verify_screen(root, c)
    b._write(root/'verification.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    c = yaml.safe_load(args.config.read_text())
    result = verify_screen(args.output, c) if args.verify else run_screen(c, args.output, args.resume)
    print(b._json(result))


if __name__ == '__main__':
    main()
