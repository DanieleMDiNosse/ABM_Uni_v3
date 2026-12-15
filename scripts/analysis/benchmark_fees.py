"""A05 two-stage, bounded fee benchmark using the existing simulator and A04 ledger.

Selection and time-mean matching use calibration only; evaluation never fits fees.
This pilot runner does not certify economic superiority or implement an oracle AMM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from core.accounting import replica_rows, verify_accounting, write_replica_csv
from core.artifacts import make_unique_dir
from core.utils import load_simulation_parameters
from scripts.analysis.audit_accounting import (
    ROOT,
    _check_population,
    _compare_csv,
    _frozen_base,
    _inside,
    _native_check,
)
from scripts.run import simulate

MODELS = {'Model1': .5, 'Model0': 1.}
INFO = {'static': 'constant', 'volatility_dex': 'DEX_observed',
        'volatility_cex': 'oracle_assisted', 'toxicity': 'oracle_assisted'}
NATIVE_KEYS = ['lp_pnl_active', 'lp_pnl_passive', 'lp_pnl_total', 'jiter_pnl_series',
               'lp_fee_value_total_series', 'jiter_flash_fee_paid_series',
               'fee_series', 'fee_x_to_y_series', 'fee_y_to_x_series',
               'smart_router_cex_exec_count', 'smart_router_dex_exec_count']
METRICS = ['H_y', 'fee_flow_y', 'lvr_flow_residual_y', 'gross_input_value_y', 'smart_dex_share']
CORE_SOURCES = ('__init__', 'accounting', 'agents', 'artifacts', 'experiment_design',
                'heston', 'jit', 'noise_demand', 'numba_accel', 'randomness', 'uniswapv3_pool', 'utils')
SHARED = ('market', 'smart_arrivals', 'noise_arrivals', 'smart_side', 'noise_side',
          'smart_notional', 'noise_notional', 'initial_lp_role', 'initial_review', 'initial_kout',
          'width_noise', 'theta_schedule', 'jit_attempt', 'lp_narrow_count', 'lp_passive_count', 'lp_burn_count')
EVALUATION_RULE = 'same_grid_and_dynamics_plus_calibration_mean_matched_per_dynamic'


def _json(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n'


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, value):
    """Write JSON atomically, including progress files for restart safety."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.partial')
    temporary.write_text(_json(value))
    temporary.replace(path)


def bps_to_fee(bps):
    """Convert basis points to dimensionless input fee (one bp = 1/10000)."""
    if isinstance(bps, bool) or not isinstance(bps, (int, float)) or not math.isfinite(bps) or not 0 <= bps < 10000:
        raise ValueError('Require finite fee in [0,10000) bps')
    return bps/10000.


def static_overrides(bps):
    fee = bps_to_fee(bps)
    return dict(fee_mode='static', f0=fee, f_min=fee, f_max=fee)


def validate_design(c):
    fields = {'schema_version', 'source_scenario', 'models', 'dynamic_policies', 'static_bps',
              'calibration_seeds', 'evaluation_seeds', 'blocks', 'start_block', 'selection',
              'information_scope', 'scope'}
    if set(c) != fields or type(c['schema_version']) is not int or c['schema_version'] != 1:
        raise ValueError('Require exact versioned A05 design keys')
    if (c['scope'] != 'pilot' or c['selection'] != 'mean_ordinary_H_y'
            or c['information_scope'] != 'separate_onchain_and_oracle'):
        raise ValueError('Unsupported scientific selection/information/pilot contract')
    for name, allowed in [('models', MODELS), ('dynamic_policies', set(INFO)-{'static'})]:
        values = c[name]
        if (not isinstance(values, list) or not values or len(values) != len(set(values))
                or any(v not in allowed for v in values)):
            raise ValueError('Invalid '+name)
    for name in ['calibration_seeds', 'evaluation_seeds']:
        values = c[name]
        if (not isinstance(values, list) or not values or any(type(v) is not int or v < 0 for v in values)
                or len(values) != len(set(values))):
            raise ValueError('Invalid seeds '+name)
    if set(c['calibration_seeds']) & set(c['evaluation_seeds']):
        raise ValueError('Calibration and evaluation seeds must be disjoint')
    bps = c['static_bps']
    if not isinstance(bps, list) or not bps or len(bps) != len(set(bps)):
        raise ValueError('Require unique static fee grid')
    for bp in bps:
        bps_to_fee(bp)
    if (type(c['blocks']) is not int or c['blocks'] < 2 or type(c['start_block']) is not int
            or not 0 <= c['start_block'] < c['blocks']):
        raise ValueError('Invalid analysis window')
    if not isinstance(c['source_scenario'], str) or Path(c['source_scenario']).is_absolute():
        raise ValueError('Require relative source scenario')
    return _inside(ROOT, c['source_scenario'])


def _policies(c, frozen=None, model=None):
    policies = {f'static_{bp}bps': static_overrides(bp) for bp in c['static_bps']}
    policies.update({p: dict(fee_mode=p) for p in c['dynamic_policies']})
    if frozen is not None:
        policies.update({f'matched_{p}': dict(fee_mode='static', f0=f, f_min=f, f_max=f)
                         for p, f in frozen[model]['matched_fees'].items()})
    return policies


def _stats(values) -> dict[str, Any]:
    if any(value is None for value in values):
        observed = [value for value in values if value is not None]
        if not all(math.isfinite(value) for value in observed):
            raise ValueError('Require finite observed replica values')
        return dict(n=len(values), mean=None, SD=None, ddof=1, available=len(observed),
                    status='undefined_pair_no_complete_case_selection')
    a = np.asarray(values, dtype=float)
    if not len(a) or not np.all(np.isfinite(a)):
        raise ValueError('Require nonempty finite replica values')
    with np.errstate(over='ignore', invalid='ignore'):
        mean = float(a.mean())
        sd = float(a.std(ddof=1)) if len(a) > 1 else None
    if not math.isfinite(mean) or (sd is not None and not math.isfinite(sd)):
        raise ValueError('Computed mean/SD must be finite')
    return dict(n=len(a), mean=mean, SD=sd, ddof=1, available=len(a), status='complete')


def freeze_benchmarks(c, rows):
    """Fit constants to complete calibration population only, never to evaluation."""
    validate_design(c)
    expected = {(m, p, s) for m in c['models'] for p in _policies(c) for s in c['calibration_seeds']}
    actual = [(r['model'], r['policy'], r['seed']) for r in rows]
    if len(actual) != len(expected) or set(actual) != expected or any(r['split'] != 'calibration' for r in rows):
        raise ValueError('Incomplete/contaminated calibration population')
    frozen = {}
    for model in c['models']:
        model_rows = [r for r in rows if r['model'] == model]
        means = {bp: _stats([r['H_y'] for r in model_rows if r['policy'] == f'static_{bp}bps'])['mean']
                 for bp in c['static_bps']}
        winner = min(means, key=lambda bp: (-means[bp], bp))
        matched = {p: _stats([r['mean_fee'] for r in model_rows if r['policy'] == p])['mean']
                   for p in c['dynamic_policies']}
        if any(not 0 <= f < 1 for f in matched.values()):
            raise ValueError('Invalid mean-matched fee')
        frozen[model] = dict(selected_static=f'static_{winner}bps', matched_fees=matched,
                             criterion='max_mean_ordinary_H_y_then_lower_bps')
    return frozen


def paired_summary(rows, model, cohort, dynamic, reference, metric):
    groups = {}
    for policy in [dynamic, reference]:
        picked = [r for r in rows if r['model'] == model and r['cohort'] == cohort and r['policy'] == policy]
        group = {r['seed']: r[metric] for r in picked}
        if not group or len(group) != len(picked):
            raise ValueError('Missing or duplicate paired replicas')
        groups[policy] = group
    if set(groups[dynamic]) != set(groups[reference]):
        raise ValueError('Unbalanced paired seed sets')
    differences = [groups[dynamic][s]-groups[reference][s]
                   if groups[dynamic][s] is not None and groups[reference][s] is not None else None
                   for s in sorted(groups[dynamic])]
    stat = _stats(differences)
    return dict(model=model, cohort=cohort, dynamic=dynamic, reference=reference, metric=metric,
                n=stat['n'], mean_difference=stat['mean'], SD_difference=stat['SD'],
                available_pairs=stat['available'], status=stat['status'],
                MCSE_difference=stat['SD']/math.sqrt(stat['n']) if stat['SD'] is not None else None,
                ddof=1, information=INFO[dynamic], uncertainty='MCSE_not_SD_no_small_N_significance_claim')


def check_fee_schedule(native, swaps, start, blocks, constant=None):
    """Check symmetric per-block fee witnesses, return equal-duration time mean."""
    arrays = [np.asarray(native[k], dtype=float) for k in ['fee_series', 'fee_x_to_y_series', 'fee_y_to_x_series']]
    if any(a.shape != (blocks,) or not np.all(np.isfinite(a)) or np.any((a < 0) | (a >= 1)) for a in arrays):
        raise ValueError('Invalid fee schedule')
    if not np.array_equal(arrays[0], arrays[1]) or not np.array_equal(arrays[0], arrays[2]):
        raise ValueError('Only symmetric schedules supported')
    if constant is not None and not np.all(arrays[0] == constant):
        raise ValueError('Nonconstant static schedule')
    if any(e['fee_rate'] != arrays[0][e['block']] for e in swaps):
        raise ValueError('Swap fee differs from applied block/static schedule')
    return _stats(arrays[0][start:])['mean']


def _run_params(base, c, model, seed, overrides):
    return base | dict(config_name='jedc_revision_A05_'+model, T=c['blocks'], skip_step=c['start_block'],
                       seed=seed, passive_lp_share=MODELS[model], p_jit=0., N_jit=0,
                       rng_protocol='indexed_v1', rng_trace=False, accounting_trace=True,
                       light_mode=False, record_keys=NATIVE_KEYS, verbose=False, visualize=False,
                       liquidity_for_gif=False) | overrides


def _run_path(root, split, model, policy, seed):
    return root/'runs'/split/model/policy/f'seed{seed}'


def _check_receipt(receipt, params, seed_count):
    """Bind indexed_v1 scope and deterministic draw counts to resolved inputs.

    This is not trace replay. Random mark counts are cross-checked with each
    other; a domain with zero expected draws may legitimately be absent.
    """
    if (receipt.get('protocol') != 'indexed_v1' or receipt.get('seed') != params['seed']
            or receipt.get('completed_blocks') != params['T']
            or receipt.get('bit_generator') != 'PCG64'
            or receipt.get('shared_exogenous_domains') != list(SHARED)):
        raise ValueError('RNG receipt identity/horizon/scope mismatch')
    keys = ['block_time', 'T', 'N_LP', 'passive_lp_share', 'cex_mu', 'cex_sigma', 'cex_sigma_mode',
            'cex_heston_scheme', 'cex_heston_substeps', 'cex_heston_kappa', 'cex_heston_theta',
            'cex_heston_sigma_v', 'cex_heston_rho', 'cex_heston_v0', 'cex_heston_theta_schedule',
            'initial_binom_N', 'initial_total_L', 'trader_mean', 'trader_sigma', 'binom_n', 'binom_p',
            'k_out_min', 'k_out_max']
    spec = {k: params[k] for k in keys}
    B, T = params['block_time'], params['T']
    for role in ['smart', 'noise']:
        rate = params[role+'_trades_per_second']
        spec[role+'_lambda_per_second'] = max(0., float(rate if rate is not None
                                                       else params[role+'_trades_per_block']/B))
    for dest, src in [('narrow', 'narrow_mints'), ('passive', 'passive_mints'), ('burn', 'passive_burns')]:
        rate = params[src+'_per_second']
        spec[dest+'_targets_per_block'] = max(0., float(rate)*B if rate is not None
                                              else float(params[src+'_per_block']))
    spec.update(tau_seconds=params['tau_seconds'], tau_legacy=params['tau'] if params['tau'] is not None else 1,
                market_draw_order='variance_then_independent_price_normal')
    if _json(receipt.get('effective_exogenous_spec')) != _json(spec):
        raise ValueError('RNG effective exogenous specification/configuration mismatch')
    domains = receipt.get('domains')
    if not isinstance(domains, dict):
        raise ValueError('RNG domains missing')
    for value in domains.values():
        if (not isinstance(value, dict) or set(value) != {'draws', 'sha256'}
                or type(value['draws']) is not int or value['draws'] <= 0
                or not isinstance(value['sha256'], str) or re.fullmatch('[0-9a-f]{64}', value['sha256']) is None):
            raise ValueError('RNG domain count/hash malformed')
    substeps = params['cex_heston_substeps'] if params['cex_sigma_mode'] == 'heston' else 1
    counts = dict(market=T*B*substeps, initial_lp_role=params['N_LP'],
                  initial_review=params['N_LP']+seed_count, initial_kout=params['N_LP']+seed_count,
                  jit_attempt=T, lp_narrow_count=T, lp_passive_count=T, lp_burn_count=T,
                  width_noise=T if params['binom_n'] > 0 and 0 < params['binom_p'] < 1 else 0)
    for role in ['smart', 'noise']:
        counts[role+'_arrivals'] = T*B if spec[role+'_lambda_per_second'] > 0 else 0
        if (domains.get(role+'_side', {}).get('draws', 0) !=
                domains.get(role+'_notional', {}).get('draws', 0)):
            raise ValueError('RNG trader mark coverage mismatch')
    for domain, count in counts.items():
        if domains.get(domain, {}).get('draws', 0) != count:
            raise ValueError('RNG required domain/count mismatch: '+domain)


def _read_run(root, c, base, seeds, split, model, policy, seed, overrides):
    home = _run_path(root, split, model, policy, seed)
    done = json.loads((home/'complete.json').read_text())
    path = _inside(home, done['attempt'])
    required = {str((path/name).relative_to(home))
                for name in ['effective_config.json', 'ledger.json', 'native.json', 'rng_receipt.json']}
    if set(done['hashes']) != required:
        raise ValueError('Incomplete run evidence hash set')
    for rel, sha in done['hashes'].items():
        if _hash(_inside(home, rel)) != sha:
            raise ValueError('Run artifact hash mismatch')
    params = json.loads((path/'effective_config.json').read_text())
    expected = _run_params(base, c, model, seed, overrides)
    if (_json({k: v for k, v in params.items() if k != 'results_root'}) !=
            _json({k: v for k, v in expected.items() if k != 'results_root'})):
        raise ValueError('Effective configuration mismatch')
    data = json.loads((path/'ledger.json').read_text())
    native = json.loads((path/'native.json').read_text())
    verify_accounting(data)
    _check_population(data, params, seeds)
    if data['completed_blocks'] != c['blocks'] or data['block_time'] != params['block_time']:
        raise ValueError('Accounting horizon mismatch')
    _native_check(dict(seed=seed), data, native, c['start_block'])
    fee = check_fee_schedule(native, data['swaps'], c['start_block'], c['blocks'],
                             overrides.get('f0') if overrides['fee_mode'] == 'static' else None)
    a = c['start_block']

    if any(len(native[k]) != c['blocks'] or any(type(v) is not int or v < 0 for v in native[k])
           for k in ['smart_router_dex_exec_count', 'smart_router_cex_exec_count']):
        raise ValueError('Invalid routing counts')

    receipt = json.loads((path/'rng_receipt.json').read_text())
    _check_receipt(receipt, params, seeds)
    rows = []
    for row in replica_rows(data, a):
        start = row['start_block']
        dex, cex = (sum(native[k][start:])
                    for k in ['smart_router_dex_exec_count', 'smart_router_cex_exec_count'])
        volume = sum(e['gross_input_value_y'] for e in data['paid'] if e['block'] >= start)
        time_fee = fee if start == a else _stats(native['fee_series'])['mean']
        rows.append(row | dict(model=model, policy=policy, split=split, information=INFO[overrides['fee_mode']],
                               mean_fee=time_fee, gross_input_value_y=volume,
                               smart_dex_execs=dex, smart_cex_execs=cex,
                               smart_dex_share=dex/(dex+cex) if dex+cex > 0 else None))
    return rows, receipt


def _execute(root, c, base, seeds, split, model, policy, seed, overrides):
    home = _run_path(root, split, model, policy, seed)
    home.mkdir(parents=True, exist_ok=True)
    if not (home/'complete.json').exists():
        path = make_unique_dir(home/'attempt')
        params = _run_params(base, c, model, seed, overrides) | dict(results_root=str(path))
        _write(path/'effective_config.json', params)
        native = simulate(**params)
        _write(path/'native.json', {k: list(native[k]) for k in NATIVE_KEYS})
        (path/'ledger.json').write_bytes(Path(native['accounting']['path']).read_bytes())
        (path/'rng_receipt.json').write_bytes(Path(native['rng_protocol']['receipt_path']).read_bytes())
        files = [path/'effective_config.json', path/'native.json', path/'ledger.json', path/'rng_receipt.json']
        _write(home/'complete.json', dict(attempt=path.name,
                                         hashes={str(p.relative_to(home)): _hash(p) for p in files}))
    return _read_run(root, c, base, seeds, split, model, policy, seed, overrides)


def _summary(rows):
    groups = defaultdict(list)
    for row in rows:
        if row['estimator'] == 'analysis_window':
            groups[row['split'], row['model'], row['policy'], row['cohort']].append(row)
    out = []
    for (split, model, policy, cohort), group in sorted(groups.items()):
        for metric in METRICS+['mean_fee']:
            out.append(dict(split=split, model=model, policy=policy, cohort=cohort, metric=metric,
                            **_stats([r[metric] for r in group])))
    return out


def _paired(rows, c, frozen):
    evaluation = [r for r in rows if r['split'] == 'evaluation' and r['estimator'] == 'analysis_window']
    out = []
    for model in c['models']:
        for p in c['dynamic_policies']:
            for reference in [frozen[model]['selected_static'], 'matched_'+p]:
                for cohort in ['active', 'passive', 'ordinary', 'seed', 'all_lp']:
                    for metric in METRICS:
                        out.append(paired_summary(evaluation, model, cohort, p, reference, metric))
    return out


def _check_coupling(receipts):
    for group in receipts.values():
        first = group[0]
        for other in group[1:]:
            if other['effective_exogenous_spec'] != first['effective_exogenous_spec']:
                raise ValueError('Paired exogenous specification mismatch')
            if other['shared_exogenous_domains'] != first['shared_exogenous_domains']:
                raise ValueError('Paired RNG scope mismatch')
            for domain in first['shared_exogenous_domains']:
                if other['domains'].get(domain) != first['domains'].get(domain):
                    raise ValueError('Shared RNG domain mismatch: '+domain)


def _collect(root, c, base, seeds, split, frozen=None, execute=False):
    rows, receipts = [], defaultdict(list)
    for model in c['models']:
        for policy, overrides in _policies(c, frozen, model).items():
            for seed in c[split+'_seeds']:
                f = _execute if execute else _read_run
                new, receipt = f(root, c, base, seeds, split, model, policy, seed, overrides)
                rows.extend(new)
                receipts[model, seed].append(receipt)
    _check_coupling(receipts)
    return rows


def _sources(c):
    """Versioned required set, independent of a possibly incomplete archive."""
    return {f'core/{name}.py' for name in CORE_SOURCES} | {
        'scripts/run.py', 'scripts/analysis/benchmark_fees.py', 'scripts/analysis/audit_accounting.py',
        'pyproject.toml', c['source_scenario']}


def _check_manifest(root, manifest, c):
    if set(manifest['source_hashes']) != _sources(c):
        raise ValueError('Incomplete required source set')
    for rel, sha in manifest['source_hashes'].items():
        path = _inside(root/'source_snapshot', rel)
        if not path.is_file() or _hash(path) != sha:
            raise ValueError('Frozen source mismatch')
    design = root/'design.yml'
    if not design.is_file() or yaml.safe_load(design.read_text()) != c:
        raise ValueError('Frozen design mismatch')
    if (manifest.get('calibration_plan') != {m: list(_policies(c)) for m in c['models']}
            or manifest.get('selection_before_evaluation') is not True
            or manifest.get('evaluation_plan_rule') != EVALUATION_RULE):
        raise ValueError('Frozen stage plan mismatch')


def verify_benchmark(output, expected_design=None):
    root = Path(output).resolve()
    manifest = json.loads((root/'manifest.json').read_text())
    c = manifest['design']
    if expected_design is not None and expected_design != c:
        raise ValueError('Design mismatch')
    validate_design(c)
    _check_manifest(root, manifest, c)
    base, seeds = _frozen_base(root, c['source_scenario'])
    calibration = _collect(root, c, base, seeds, 'calibration')
    selected = [r for r in calibration if r['estimator'] == 'analysis_window' and r['cohort'] == 'ordinary']
    frozen = freeze_benchmarks(c, selected)
    if json.loads((root/'benchmarks_frozen.json').read_text()) != frozen:
        raise ValueError('Calibration-derived freeze mismatch')
    plan = root/'evaluation_plan.json'
    if not plan.is_file() or json.loads(plan.read_text()) != {m: _policies(c, frozen, m) for m in c['models']}:
        raise ValueError('Frozen evaluation plan mismatch')
    evaluation = _collect(root, c, base, seeds, 'evaluation', frozen)
    rows = calibration+evaluation
    _compare_csv(root/'replicas.csv', rows)
    _compare_csv(root/'summary.csv', _summary(rows))
    _compare_csv(root/'paired.csv', _paired(rows, c, frozen))
    return dict(scope='pilot_not_final_economic_inference', runs_verified=len(rows)//12,
                replica_rows_verified=len(rows), paired_rows_verified=len(_paired(rows, c, frozen)),
                native_fee_conservation=True, calibration_evaluation_disjoint=True,
                mean_matching='calibration_time_mean_equal_seed_weight', shared_input_hashes=True,
                SD_ddof=1, matched_static_not_global_optimum=True)


def run_benchmark(c, output, resume=False):
    source = validate_design(c)
    root = Path(output).resolve()
    if root.exists() and not resume:
        raise FileExistsError(root)
    if not root.exists():
        _, base = load_simulation_parameters(source, simulate)
        sources = sorted(_sources(c))
        root.mkdir(parents=True)
        for rel in sources:
            dest = root/'source_snapshot'/rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((ROOT/rel).read_bytes())
        _write(root/'manifest.json', dict(design=c, source_hashes={rel: _hash(ROOT/rel) for rel in sources},
                    python=sys.version, numpy=np.__version__,
                    git_head=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                    calibration_plan={m: list(_policies(c)) for m in c['models']},
                    evaluation_plan_rule=EVALUATION_RULE,
                    selection_before_evaluation=True))
        (root/'design.yml').write_text(yaml.safe_dump(c, sort_keys=False))
    manifest = json.loads((root/'manifest.json').read_text())
    if manifest['design'] != c or any(_hash(ROOT/rel) != sha for rel, sha in manifest['source_hashes'].items()):
        raise ValueError('Resume design or producer changed')
    _check_manifest(root, manifest, c)
    if ((root/'runs/evaluation').exists() and
            (not (root/'evaluation_plan.json').is_file() or not (root/'benchmarks_frozen.json').is_file())):
        raise ValueError('Missing frozen plan for previously started evaluation')
    base, seeds = _frozen_base(root, c['source_scenario'])
    calibration = _collect(root, c, base, seeds, 'calibration', execute=True)
    frozen = freeze_benchmarks(c, [r for r in calibration
                                  if r['cohort'] == 'ordinary' and r['estimator'] == 'analysis_window'])
    lock = root/'benchmarks_frozen.json'
    if lock.exists():
        if json.loads(lock.read_text()) != frozen:
            raise ValueError('Frozen benchmarks changed')
    else:
        _write(lock, frozen)  # no evaluation call occurs before this durable freeze
    evaluation_plan = {m: _policies(c, frozen, m) for m in c['models']}
    plan = root/'evaluation_plan.json'
    if plan.exists():
        if json.loads(plan.read_text()) != evaluation_plan:
            raise ValueError('Frozen evaluation plan changed')
    else:
        _write(plan, evaluation_plan)
    evaluation = _collect(root, c, base, seeds, 'evaluation', frozen, execute=True)
    rows = calibration+evaluation
    tables = [('replicas.csv', rows), ('summary.csv', _summary(rows)), ('paired.csv', _paired(rows, c, frozen))]
    for name, values in tables:
        path = root/name
        if path.exists():
            _compare_csv(path, values)
        else:
            write_replica_csv(path, values)
    if any(_hash(ROOT/rel) != sha for rel, sha in manifest['source_hashes'].items()):
        raise ValueError('Producer changed during benchmark')
    result = verify_benchmark(root, expected_design=c)
    _write(root/'verification.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    c = yaml.safe_load(args.config.read_text())
    result = verify_benchmark(args.output, c) if args.verify else run_benchmark(c, args.output, args.resume)
    print(_json(result))


if __name__ == '__main__':
    main()
