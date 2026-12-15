"""A04 bounded accounting audit. New roots only; --verify reads retained evidence.

This is a bookkeeping pilot, not a ranking or fee calibration experiment.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from core.accounting import replica_rows, verify_accounting, write_replica_csv
from core.utils import load_simulation_parameters
from scripts.run import simulate

ROOT = Path(__file__).resolve().parents[2]


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _inside(root, rel):
    path = (root/rel).resolve()
    if root not in path.parents:
        raise ValueError('Artifact path outside root')
    return path


def _check(c):
    if type(c.get('schema_version')) is not int or c['schema_version'] != 1:
        raise ValueError('Require schema_version=1')
    if type(c.get('blocks')) is not int or c['blocks'] < 2:
        raise ValueError('Require blocks >= 2')
    if type(c.get('start_block')) is not int or not 0 <= c['start_block'] < c['blocks']:
        raise ValueError('Invalid analysis start_block')
    seeds = c.get('seeds', [])
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or s < 0 for s in seeds)):
        raise ValueError('Require unique nonnegative integer seeds')
    policies = c.get('policies', [])
    if (not policies or len(set(policies)) != len(policies)
            or any(p not in ['static', 'volatility_cex'] for p in policies)):
        raise ValueError('Bounded audit accepts static and volatility_cex only')
    if c.get('protocols') != ['legacy', 'indexed_v1']:
        raise ValueError('Require both protocols in canonical order')
    source = c.get('source_scenario')
    if not isinstance(source, str) or Path(source).is_absolute():
        raise ValueError('Require relative source_scenario')
    source = _inside(ROOT, source)
    if not source.is_file():
        raise ValueError('Missing source_scenario')
    return source


def _rows_for_run(run, data, start):
    return [r | dict(run=run['run'], fee_mode=run['policy'], rng_protocol=run['protocol'])
            for r in replica_rows(data, start)]


def _taker_rows(run, data, start):
    rows = []
    fields = ['fees0', 'fees1', 'fee_flow_y', 'gross_input0', 'gross_input1',
              'gross_input_value_y', 'pool_swaps']
    for estimator, a in [('lifetime_final', 0), ('analysis_window', start)]:
        for taker in ['smart', 'noise', 'arb']:
            selected = [r for r in data['paid'] if r['taker'] == taker and r['block'] >= a]
            row: dict[str, Any] = dict(run=run['run'], seed=run['seed'], fee_mode=run['policy'],
                       rng_protocol=run['protocol'],
                       estimator=estimator, taker=taker, start_block=a,
                       end_block_exclusive=data['completed_blocks'], gross_valuation='CEX mid pre-swap')
            row.update({f: sum(r[f] for r in selected) for f in fields})
            rows.append(row)
    return rows


def _sd_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['rng_protocol'], row['fee_mode'], row['cohort'], row['estimator']].append(row['H_y'])
    result = []
    for (protocol, policy, cohort, estimator), values in sorted(groups.items()):
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Nonfinite PnL replica')
        with np.errstate(over='ignore', invalid='ignore'):
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=1)) if len(values) > 1 else None
        if not np.isfinite(mean) or (sd is not None and not np.isfinite(sd)):
            raise ValueError('Computed replica mean/SD must be finite; numerical overflow')
        result.append(dict(rng_protocol=protocol, fee_mode=policy, cohort=cohort, estimator=estimator,
                           n=len(values), mean_H_y=mean, SD_H_y=sd,
                           ddof=1, uncertainty='dispersion_between_replicas_not_SEM'))
    return result


def _native_check(run, data, native, start):
    if data['seed'] != run['seed']:
        raise ValueError('Ledger seed identity mismatch')
    rows = replica_rows(data, start)
    keys = {'active': 'lp_pnl_active', 'passive': 'lp_pnl_passive',
            'ordinary': 'lp_pnl_total', 'jit': 'jiter_pnl_series'}
    for row in rows:
        if row['cohort'] in keys:
            values = native[keys[row['cohort']]]
            a = row['start_block']
            expected = values[-1]-(values[a-1] if a else 0.)
            if not math.isclose(row['H_y'], expected, abs_tol=1e-7, rel_tol=1e-9):
                raise ValueError('Native/ledger hedged PnL mismatch')
    ordinary = next(r for r in rows if r['cohort'] == 'ordinary' and r['estimator'] == 'lifetime_final')
    if not math.isclose(ordinary['fee_mtm_change_y'], native['lp_fee_value_total_series'][-1],
                        abs_tol=1e-7, rel_tol=1e-9):
        raise ValueError('Native ordinary fee mismatch')
    jit = next(r for r in rows if r['cohort'] == 'jit' and r['estimator'] == 'lifetime_final')
    if not math.isclose(jit['flash_cost_y'], native['jiter_flash_fee_paid_series'][-1], abs_tol=1e-7, rel_tol=1e-9):
        raise ValueError('Native JIT cost mismatch')


def run_audit(c, output):
    source = _check(c)
    _, base = load_simulation_parameters(source, simulate)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    sources = [str(p.relative_to(ROOT)) for p in sorted((ROOT/'core').glob('*.py'))]
    sources += ['scripts/run.py', 'scripts/analysis/common.py', 'scripts/analysis/run_paper_figures.py',
                'scripts/analysis/pnl_heatmap.py', 'scripts/analysis/audit_accounting.py',
                'pyproject.toml', c['source_scenario']]
    hashes = {rel: _hash(ROOT/rel) for rel in sources}
    output.mkdir(parents=True)
    for rel in sources:
        dest = output/'source_snapshot'/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT/rel).read_bytes())
    (output/'design.yml').write_text(yaml.safe_dump(c, sort_keys=False))
    runs, rows, takers = [], [], []
    for protocol in c['protocols']:
        for policy in c['policies']:
            for seed in c['seeds']:
                tag = f'{protocol}_{policy}_seed{seed}'
                path = output/'runs'/tag
                params: dict[str, Any] = base | dict(T=c['blocks'], seed=seed, fee_mode=policy, rng_protocol=protocol,
                                     accounting_trace=True, rng_trace=False, light_mode=False, record_keys=None,
                                     results_root=path, verbose=False, visualize=False, liquidity_for_gif=False)
                native = simulate(**params)
                (path/'effective_config.yml').write_text(yaml.safe_dump(
                    {k: str(v) if isinstance(v, Path) else v for k, v in params.items()}))
                names = ['lp_pnl_active', 'lp_pnl_passive', 'lp_pnl_total', 'jiter_pnl_series',
                         'lp_fee_value_total_series', 'jiter_flash_fee_paid_series']
                (path/'native.json').write_text(json.dumps({k: list(native[k]) for k in names}, allow_nan=False)+'\n')
                run = dict(run=tag, protocol=protocol, policy=policy, seed=seed,
                           config=str((path/'effective_config.yml').relative_to(output)),
                           ledger=str(Path(native['accounting']['path']).relative_to(output)),
                           native=str((path/'native.json').relative_to(output)))
                runs.append(run)
                data = json.loads((output/run['ledger']).read_text())
                _native_check(run, data, json.loads((path/'native.json').read_text()), c['start_block'])
                rows.extend(_rows_for_run(run, data, c['start_block']))
                takers.extend(_taker_rows(run, data, c['start_block']))
    write_replica_csv(output/'replicas.csv', rows)
    write_replica_csv(output/'taker_summary.csv', takers)
    write_replica_csv(output/'pnl_sd.csv', _sd_rows(rows))
    if any(_hash(ROOT/rel) != sha for rel, sha in hashes.items()):
        raise ValueError('Producer/config changed during accounting audit')
    manifest = dict(scope='accounting_not_economic_policy_ranking', design=c, runs=runs,
                    source_hashes=hashes, python=sys.version, numpy=np.__version__,
                    git_head=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                    artifact_hashes={str(p.relative_to(output)): _hash(p)
                                     for p in sorted(output.rglob('*')) if p.is_file()})
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return verify_audit(output, expected_design=c)


def _compare_csv(path, expected):
    with path.open(newline='') as h:
        actual = list(csv.DictReader(h))
    canonical = [{k: '' if v is None else str(v) for k, v in row.items()} for row in expected]
    if actual != canonical:
        raise ValueError('Table semantic reconciliation failed: '+path.name)


def _frozen_base(output, source_scenario) -> tuple[dict[str, Any], int]:
    """Resolve YAML plus literal defaults from archived code, without executing it.

    Do not consult today's signature: an offline check must preserve the producer
    defaults even if the live simulator later changes. Reject nonliteral defaults.
    """
    archive = output/'source_snapshot'
    tree = ast.parse((archive/'scripts/run.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'simulate')
    positional = node.args.posonlyargs+node.args.args
    names = {a.arg for a in positional+node.args.kwonlyargs}
    defaults = {a.arg: ast.literal_eval(d) for a, d in zip(
        positional[len(positional)-len(node.args.defaults):], node.args.defaults)}
    defaults.update({a.arg: ast.literal_eval(d) for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults)
                     if d is not None})
    config = yaml.safe_load(_inside(archive, source_scenario).read_text())
    supplied = dict(config['simulate'])
    if config.get('fee_mode') is not None:
        if supplied.get('fee_mode') is not None and supplied['fee_mode'] != config['fee_mode']:
            raise ValueError('Conflicting frozen fee configuration')
        supplied['fee_mode'] = config['fee_mode']
    if set(supplied)-names or names-set(supplied)-set(defaults):
        raise ValueError('Invalid frozen configuration keys')
    bootstrap = [n for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == 'bootstrap_initial_binomial_hill_sharded']
    if len(bootstrap) != 1:
        raise ValueError('Unsupported frozen bootstrap population contract')
    seed_count = next(ast.literal_eval(k.value) for k in bootstrap[0].keywords if k.arg == 'num_seed_lps')
    return defaults | supplied, seed_count


def _check_population(data, params, seed_count):
    """Bind disjoint cohort sizes to the configured scheduler/bootstrap, not the ledger."""
    n = max(0, int(params['N_LP']))
    share = max(0., min(1., params['passive_lp_share']))
    active = max(0, min(n, int(round((1.-share)*n))))
    jit = int(params['p_jit'] > 0 and int(params['N_jit']) > 0 and params['liquidity_perc_jit'] > 0)
    expected = dict(active=active, passive=n-active, seed=seed_count, jit=jit)
    if any(row['agents'] != expected[row['cohort']] for row in data['snapshots']):
        raise ValueError('Configured cohort population mismatch')


def verify_audit(output, *, expected_design=None):
    output = Path(output).resolve()
    m = json.loads((output/'manifest.json').read_text())
    c = m['design']
    if expected_design is not None and c != expected_design:
        raise ValueError('Expected design mismatch')
    for rel, sha in m['artifact_hashes'].items():
        p = _inside(output, rel)
        if not p.is_file() or _hash(p) != sha:
            raise ValueError('Artifact hash mismatch: '+rel)
    for rel, sha in m['source_hashes'].items():
        if _hash(_inside(output/'source_snapshot', rel)) != sha:
            raise ValueError('Source hash mismatch: '+rel)
    expected = {(p, f, s) for p in c['protocols'] for f in c['policies'] for s in c['seeds']}
    actual = [(r['protocol'], r['policy'], r['seed']) for r in m['runs']]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError('Run identity population mismatch')
    base, seed_count = _frozen_base(output, c['source_scenario'])
    rows, takers, swaps, segments = [], [], 0, 0
    for run in m['runs']:
        params = yaml.safe_load(_inside(output, run['config']).read_text())
        required = dict(seed=run['seed'], fee_mode=run['policy'], rng_protocol=run['protocol'],
                        T=c['blocks'], accounting_trace=True, rng_trace=False, light_mode=False, record_keys=None,
                        verbose=False, visualize=False, liquidity_for_gif=False)
        expected_params = base | required
        # Only the output path is relocatable; all scientific/default fields bind.
        actual_identity = {k: v for k, v in params.items() if k != 'results_root'}
        expected_identity = {k: v for k, v in expected_params.items() if k != 'results_root'}
        if json.dumps(actual_identity, sort_keys=True) != json.dumps(expected_identity, sort_keys=True):
            raise ValueError('Resolved effective configuration mismatch')
        data = json.loads(_inside(output, run['ledger']).read_text())
        verify_accounting(data)
        _check_population(data, params, seed_count)
        if data['completed_blocks'] != c['blocks'] or data['block_time'] != params['block_time']:
            raise ValueError('Ledger block/time identity mismatch')
        _native_check(run, data, json.loads(_inside(output, run['native']).read_text()), c['start_block'])
        rows.extend(_rows_for_run(run, data, c['start_block']))
        takers.extend(_taker_rows(run, data, c['start_block']))
        swaps += len(data['swaps'])
        segments += len(data['segments'])
    _compare_csv(output/'replicas.csv', rows)
    _compare_csv(output/'taker_summary.csv', takers)
    _compare_csv(output/'pnl_sd.csv', _sd_rows(rows))
    result = dict(scope=m['scope'], runs_verified=len(actual), replica_rows_verified=len(rows),
                  taker_rows_verified=len(takers), swaps_verified=swaps, segments_verified=segments,
                  token_conservation=True, native_pnl_matches=True, SD_ddof=1,
                  limitation='Residual LVR definitions, not independent arbitrage losses; no policy ranking')
    (output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    c = yaml.safe_load(args.config.read_text())
    result = verify_audit(args.output, expected_design=c) if args.verify else run_audit(c, args.output)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
