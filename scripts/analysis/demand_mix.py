"""A06a demand-mix evaluation; frozen A05 controls, PnL and DEX share.

Complete paths are process-isolated. The A03 observer is composed with a passive
slippage-counter probe; no numerical producer or RNG is changed. Pilot horizons
stay <=200; the separately approved long scope fixes T13000/start3000 and seeds.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import shutil
import tempfile
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import yaml

from core import accounting
from core.accounting import write_replica_csv
from core.accounting_indexed import verify_accounting
from scripts.analysis import arrival_observer_selective as arrivals
from scripts.analysis import benchmark_fees as b
from scripts.analysis import close_fee_benchmarks as windows
from scripts.analysis import parallel_fee_benchmarks as parallel

NATIVE = b.NATIVE_KEYS+['total_smart_router_swaps', 'total_noise_trader_swaps']
FILES = ('effective_config.json', 'native.json', 'ledger.json', 'rng_receipt.json', 'funnel.json', 'draws.json')
DYNAMICS = ['volatility_dex', 'volatility_cex', 'toxicity']
METRICS = b.METRICS+['mean_fee']


def mix_rates(q, total):
    if (isinstance(q, bool) or not isinstance(q, (int, float)) or not math.isfinite(q) or not 0 < q < 1
            or isinstance(total, bool) or not isinstance(total, (int, float))
            or not math.isfinite(total) or total <= 0):
        raise ValueError('Require interior noise share and finite positive total intensity')
    qd, rate = Decimal(str(q)), Decimal(str(total))
    return dict(smart_trades_per_second=float((1-qd)*rate), noise_trades_per_second=float(qd*rate))


def baseline_inputs(root):
    """Bind controls to the completed A05 evidence, not a new calibration."""
    root = Path(root).resolve()
    m = json.loads((root/'manifest.json').read_text())
    b._check_manifest(root, m, m['design'])
    if any(windows.sha(b.ROOT/k) != v for k, v in m['source_hashes'].items()):
        raise ValueError('A05 scientific source changed')
    readback_path = root/'parent_readback.json'
    closure_path = root/'card_closure.json'
    if not readback_path.exists():
        readback_path = root.parent/'execution_parallel8_20261031_v1/completed_parent_readback.json'
        closure_path = root.parent/'execution_A05_closure_v1/closure.json'
    closure = json.loads(closure_path.read_text())
    readback = json.loads(readback_path.read_text())
    if (closure['state'] != 'A05_closed_scoped_joint_PnL_DEX_share'
            or windows.sha(root/'manifest.json') != closure['scientific_bundle_manifest_sha256']
            or windows.sha(readback_path) != closure['readback_sha256']):
        raise ValueError('A05 baseline closure identity mismatch')
    for name in ['benchmarks_frozen.json', 'replicas.csv', 'verification.json']:
        if windows.sha(root/name) != readback['artifact_hashes'][name]:
            raise ValueError('A05 baseline artifact changed')
    rows = []
    for r in csv.DictReader((root/'replicas.csv').open()):
        if r['split'] == 'calibration' and r['cohort'] == 'ordinary' and r['estimator'] == 'analysis_window':
            rows.append(r | dict(seed=int(r['seed']), H_y=float(r['H_y']), mean_fee=float(r['mean_fee'])))
    frozen = json.loads((root/'benchmarks_frozen.json').read_text())
    if frozen != b.freeze_benchmarks(m['design'], rows):
        raise ValueError('A05 baseline freeze mismatch')
    base, seeds = b._frozen_base(root, m['design']['source_scenario'])
    return frozen, base, seeds


def policies(frozen, model):
    selected = frozen[model]['selected_static']
    fee = float(selected.removeprefix('static_').removesuffix('bps'))
    return {selected: b.static_overrides(fee)} | {p: dict(fee_mode=p) for p in DYNAMICS} | {
        'matched_'+p: dict(fee_mode='static', f0=f, f_min=f, f_max=f)
        for p, f in frozen[model]['matched_fees'].items()}


def validate_design(c):
    keys = {'schema_version', 'scope', 'baseline', 'models', 'noise_shares', 'total_rate',
            'policies', 'seeds', 'blocks', 'start_block', 'workers'}
    if (set(c) != keys or type(c['schema_version']) is not int or c['schema_version'] != 1
            or c['scope'] not in ('pilot_only', 'long_13000_3000_v1')
            or c['policies'] != 'three_dynamic_selected_and_baseline_matched'):
        raise ValueError('Require exact A06a pilot or approved long design')
    if (not c['models'] or len(set(c['models'])) != len(c['models'])
            or any(x not in b.MODELS for x in c['models'])):
        raise ValueError('Invalid models')
    if (not c['noise_shares'] or len(set(c['noise_shares'])) != len(c['noise_shares'])
            or any(type(x) not in [int, float] or x not in [.25, .5, .75] for x in c['noise_shares'])):
        raise ValueError('Unapproved noise shares')
    for q in c['noise_shares']:
        mix_rates(q, c['total_rate'])
    if c['total_rate'] != .32:
        raise ValueError('Keep total potential intensity .32/s')
    if (type(c['blocks']) is not int or type(c['start_block']) is not int
            or not 0 <= c['start_block'] < c['blocks']):
        raise ValueError('Require integer horizon and valid burn-in')
    if c['scope'] == 'pilot_only' and not 2 <= c['blocks'] <= 200:
        raise ValueError('Pilot only: 2..200 blocks, valid burn-in')
    if c['scope'] == 'long_13000_3000_v1' and (
            c['blocks'] != 13000 or c['start_block'] != 3000 or c['seeds'] != [910, 911, 912]
            or c['models'] != ['Model1', 'Model0'] or c['noise_shares'] != [.25, .5, .75]
            or c['baseline'] != 'abm_results/scenarios/jedc_revision_A05_benchmarks/long_13000_3000_parallel8_v1'):
        raise ValueError('Require approved long design: full matrix, T13000/start3000, seeds910-912, frozen A05')
    parallel._workers(c['workers'])
    path = b._inside(b.ROOT, c['baseline'])
    manifest = json.loads((path/'manifest.json').read_text())
    used = set(manifest['design']['calibration_seeds']+manifest['design']['evaluation_seeds'])
    if (not c['seeds'] or any(type(s) is not int or s < 0 for s in c['seeds'])
            or len(set(c['seeds'])) != len(c['seeds']) or used & set(c['seeds'])):
        raise ValueError('Require fresh disjoint evaluation seeds')
    return path


def plan(c, frozen):
    return [dict(model=m, q=q, policy=p, seed=s) for m in c['models'] for q in c['noise_shares']
            for p in policies(frozen, m) for s in c['seeds']]


def parameters(c, base, job, overrides):
    return b._run_params(base | mix_rates(job['q'], c['total_rate']), c, job['model'], job['seed'], overrides) | {
        'record_keys': NATIVE, 'config_name': 'jedc_revision_A06a_'+job['model']}


def observe(params):
    """Process-local selective scheduler observation with unchanged indexed audit."""
    with patch.object(accounting, 'verify_accounting', verify_accounting):
        return arrivals.observe_simulation(params, include_slippage=True)


def check_funnel(rows, draws, native, params):
    n, B = params['T'], params['block_time']
    if [r['block'] for r in rows] != list(range(n)):
        raise ValueError('Funnel block coverage mismatch')
    for role in ['smart', 'noise']:
        selected = [d for d in draws if d['domain'] == role+'_arrivals']
        if ([d['second'] for d in selected] != list(range(n*B))
                or any(d['mean'] != params[role+'_trades_per_second'] for d in selected)):
            raise ValueError('Arrival clock/rate mismatch')
        block_totals = defaultdict(int)
        for draw in selected:
            block_totals[draw['block']] += draw['value']
        for row in rows:
            counts = {k: row[role+'_'+k] for k in ['arrivals', 'queued', 'cex_exec', 'dex_exec',
                                                  'prequeue_noop', 'postqueue_noop', 'slippage_reject']}
            if any(type(v) is not int or v < 0 for v in counts.values()):
                raise ValueError('Invalid funnel count')
            if (counts['arrivals'] != counts['queued']+counts['cex_exec']+counts['prequeue_noop']
                    or counts['queued'] != counts['dex_exec']+counts['postqueue_noop']
                    or counts['slippage_reject'] > counts['postqueue_noop']
                    or counts['arrivals'] != block_totals[row['block']]):
                raise ValueError('Funnel conservation failed')
        if role == 'smart':
            if any(row['smart_'+venue+'_exec'] != native['smart_router_'+venue+'_exec_count'][row['block']]
                   for row in rows for venue in ['dex', 'cex']):
                raise ValueError('Funnel/native smart count mismatch')
        if sum(row[role+'_dex_exec']+row[role+'_cex_exec'] for row in rows) != native[
                'total_smart_router_swaps' if role == 'smart' else 'total_noise_trader_swaps']:
            raise ValueError('Total execution mismatch')


def policy_pairs(rows, dynamics=DYNAMICS, metrics=METRICS):
    result = []
    for model, q, cohort in sorted({(r['model'], r['q'], r['cohort']) for r in rows
                                   if r['estimator'] == 'analysis_window'}):
        picked = [r for r in rows if (r['model'], r['q'], r['cohort'], r['estimator']) ==
                  (model, q, cohort, 'analysis_window')]
        static = next(r['policy'] for r in picked if r['policy'].startswith('static_'))
        for dynamic in dynamics:
            for reference in [static, 'matched_'+dynamic]:
                for metric in metrics:
                    result.append(b.paired_summary(picked, model, cohort, dynamic, reference, metric) | dict(q=q))
    return result


def _sources(c):
    original = json.loads((b.ROOT/c['baseline']/'manifest.json').read_text())['source_hashes']
    return set(original) | {'scripts/analysis/demand_mix.py', 'scripts/analysis/audit_arrivals.py',
                           'scripts/analysis/arrival_observer_selective.py',
                           'scripts/analysis/arrival_observer_indexed.py', 'core/accounting_indexed.py',
                           'scripts/analysis/close_fee_benchmarks.py', 'scripts/analysis/parallel_fee_benchmarks.py',
                           'scripts/analysis/screen_horizons.py', 'scripts/analysis/plot_fee_benchmarks.py'}


def mix_pairs(rows, metrics=METRICS):
    """Shared-seed composition contrasts, not an isolated routing intervention."""
    result = []
    for model, policy, cohort in sorted({(r['model'], r['policy'], r['cohort']) for r in rows}):
        picked = [r for r in rows if (r['model'], r['policy'], r['cohort'], r['estimator']) ==
                  (model, policy, cohort, 'analysis_window')]
        shares = sorted({r['q'] for r in picked})
        for first, second in combinations(shares, 2):
            maps = []
            for q in [first, second]:
                selected = [r for r in picked if r['q'] == q]
                mapping = {r['seed']: r for r in selected}
                if len(mapping) != len(selected):
                    raise ValueError('Duplicate mix seed')
                maps.append(mapping)
            if set(maps[0]) != set(maps[1]):
                raise ValueError('Missing mix seed')
            for metric in metrics:
                differences = [maps[1][s][metric]-maps[0][s][metric]
                               if maps[1][s][metric] is not None and maps[0][s][metric] is not None else None
                               for s in sorted(maps[0])]
                stat = b._stats(differences)
                result.append(dict(model=model, policy=policy, cohort=cohort, first_q=first, second_q=second,
                    metric=metric, n=stat['n'], available_pairs=stat['available'], status=stat['status'],
                    mean_difference=stat['mean'], SD_difference=stat['SD'],
                    MCSE_difference=stat['SD']/math.sqrt(stat['n']) if stat['SD'] is not None else None,
                    ddof=1, interpretation='composition_effect_not_isolated_routing'))
    return result


def _setup(root, c, origin):
    frozen, _, _ = baseline_inputs(origin)
    stage = Path(tempfile.mkdtemp(prefix='.'+root.name+'.init-', dir=root.parent))
    try:
        dest = stage/'baseline'
        shutil.copytree(origin/'source_snapshot', dest/'source_snapshot')
        for name in ['manifest.json', 'design.yml', 'benchmarks_frozen.json', 'replicas.csv', 'verification.json']:
            shutil.copyfile(origin/name, dest/name)
        shutil.copyfile(origin.parent/'execution_parallel8_20261031_v1/completed_parent_readback.json',
                        dest/'parent_readback.json')
        shutil.copyfile(origin.parent/'execution_A05_closure_v1/closure.json', dest/'card_closure.json')
        sources = sorted(_sources(c))
        for rel in sources:
            path = stage/'source_snapshot'/rel
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(b.ROOT/rel, path)
        b._write(stage/'manifest.json', dict(design=c, frozen=frozen, jobs=plan(c, frozen),
            source_hashes={k: windows.sha(b.ROOT/k) for k in sources},
            baseline_hashes={str(f.relative_to(dest)): windows.sha(f) for f in dest.rglob('*') if f.is_file()},
            git_head=json.loads((origin/'manifest.json').read_text())['git_head'],
            contract='A06a_mix_not_elasticity_frozen_A05_controls_joint_H_share'))
        (stage/'design.yml').write_text(yaml.safe_dump(c, sort_keys=False))
        stage.rename(root)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def _context(root, expected=None):
    m = json.loads((root/'manifest.json').read_text())
    c = m['design']
    validate_design(c)
    if expected is not None and b._json(c) != b._json(expected):
        raise ValueError('Resume design changed')
    if set(m['source_hashes']) != _sources(c):
        raise ValueError('Source set mismatch')
    for k, digest in m['source_hashes'].items():
        if windows.sha(root/'source_snapshot'/k) != digest or windows.sha(b.ROOT/k) != digest:
            raise ValueError('Producer changed')
    for k, digest in m['baseline_hashes'].items():
        if windows.sha(b._inside(root/'baseline', k)) != digest:
            raise ValueError('Baseline snapshot changed')
    frozen, base, seed_count = baseline_inputs(root/'baseline')
    if m['frozen'] != frozen or m['jobs'] != plan(c, frozen) or yaml.safe_load((root/'design.yml').read_text()) != c:
        raise ValueError('Frozen job/control identity mismatch')
    return c, frozen, base, seed_count


def _home(root, job):
    return root/'runs'/job['model']/('q'+str(job['q']))/job['policy']/f"seed{job['seed']}"


def _job(args):
    root, c, frozen, base, seed_count, job, execute = args
    root = Path(root)
    home = _home(root, job)
    params = parameters(c, base, job, policies(frozen, job['model'])[job['policy']])
    params['results_root'] = str(home/'attempt')
    created = False
    if execute and not (home/'complete.json').exists():
        if home.exists():
            raise ValueError('Partial attempt retained; inspect before reuse, no overwrite')
        home.mkdir(parents=True)
        t = time.perf_counter()
        native, draws, funnel = observe(params)
        path = home/'attempt'
        b._write(path/'effective_config.json', params)
        b._write(path/'native.json', {key: native[key].tolist() if hasattr(native[key], 'tolist')
                                     else native[key] for key in NATIVE})
        shutil.copyfile(native['accounting']['path'], path/'ledger.json')
        shutil.copyfile(native['rng_protocol']['receipt_path'], path/'rng_receipt.json')
        b._write(path/'draws.json', draws)
        b._write(path/'funnel.json', funnel)
        b._write(home/'complete.json', dict(hashes={'attempt/'+name: windows.sha(path/name) for name in FILES},
                                           simulation_observer_seconds=time.perf_counter()-t))
        created = True
    load_started = time.perf_counter()
    done = json.loads((home/'complete.json').read_text())
    if set(done['hashes']) != {'attempt/'+name for name in FILES}:
        raise ValueError('Missing required evidence')
    for rel, digest in done['hashes'].items():
        if windows.sha(b._inside(home, rel)) != digest:
            raise ValueError('Raw evidence changed')
    path = home/'attempt'
    actual = json.loads((path/'effective_config.json').read_text())
    if b._json(actual) != b._json(params):
        raise ValueError('Effective configuration mismatch')
    ledger = json.loads((path/'ledger.json').read_text())
    native = json.loads((path/'native.json').read_text())
    receipt = json.loads((path/'rng_receipt.json').read_text())
    funnel = json.loads((path/'funnel.json').read_text())
    draws = json.loads((path/'draws.json').read_text())
    audit_started = time.perf_counter()
    verify_accounting(ledger)  # one complete audit per read, not once per window
    semantic_started = time.perf_counter()
    b._check_population(ledger, params, seed_count)
    if ledger['completed_blocks'] != c['blocks'] or ledger['seed'] != job['seed'] or ledger['block_time'] != 5:
        raise ValueError('Ledger horizon/identity mismatch')
    b._native_check(dict(seed=job['seed']), ledger, native, c['start_block'])
    b._check_receipt(receipt, params, seed_count)
    b.check_fee_schedule(native, ledger['swaps'], c['start_block'], c['blocks'],
                         params['f0'] if params['fee_mode'] == 'static' else None)
    check_funnel(funnel, draws, native, params)
    windows_started = time.perf_counter()
    rows = []
    for start in [0, c['start_block']]:
        for row in windows.window_rows(ledger, native, [(start, c['blocks'])],
                                       job['model'], job['policy'], job['seed']):
            rows.append(row | dict(q=job['q'], estimator='lifetime_final' if start == 0 else 'analysis_window',
                                   information=b.INFO[params['fee_mode']]))
    tag = {k: job[k] for k in ['model', 'q', 'policy', 'seed']}
    flow = []
    for taker in ['smart', 'noise', 'arb']:
        for estimator, start in [('lifetime_final', 0), ('analysis_window', c['start_block'])]:
            events = [r for r in ledger['paid'] if r['taker'] == taker and r['block'] >= start]
            flow.append(tag | dict(estimator=estimator, taker=taker,
                **{key: sum(r[key] for r in events) for key in ['fees0', 'fees1', 'fee_flow_y',
                                                               'gross_input_value_y', 'pool_swaps']}))
    if created:
        # Operational timing is outside the authenticated scientific bundle.
        telemetry = root.parent/(root.name+'_telemetry')
        telemetry.mkdir(exist_ok=True)
        elapsed = dict(observe_publish_copy_seconds=done['simulation_observer_seconds'],
                       raw_integrity_load_seconds=audit_started-load_started,
                       accounting_verify_seconds=semantic_started-audit_started,
                       native_receipt_funnel_seconds=windows_started-semantic_started,
                       window_taker_aggregation_seconds=time.perf_counter()-windows_started)
        b._write(telemetry/f"{job['model']}_q{job['q']}_{job['policy']}_seed{job['seed']}.json",
                 dict(job=job, phases=elapsed))
    return rows, [tag | row for row in funnel], flow, receipt, done['simulation_observer_seconds']


def _collect(root, c, frozen, base, seed_count, execute):
    jobs = plan(c, frozen)
    results = {}
    with ProcessPoolExecutor(max_workers=c['workers'], mp_context=multiprocessing.get_context('spawn'),
                             initializer=parallel._worker_init) as pool:
        iterator = iter(enumerate(jobs))
        pending = {}
        def submit():
            item = next(iterator, None)
            if item:
                i, job = item
                pending[pool.submit(_job, (str(root), c, frozen, base, seed_count, job, execute))] = i
        for _ in range(min(c['workers'], len(jobs))):
            submit()
        try:
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    index = pending.pop(future)
                    results[index] = future.result()
                    if execute:
                        print(f'[A06a] validated {len(results)}/{len(jobs)} trajectories', flush=True)
                    submit()
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    receipts = defaultdict(list)
    rows, funnel, flows, seconds = [], [], [], []
    for i, job in enumerate(jobs):
        new, counts, flow, receipt, elapsed = results[i]
        rows.extend(new)
        funnel.extend(counts)
        flows.extend(flow)
        seconds.append(elapsed)
        receipts[job['model'], job['q'], job['seed']].append(receipt)
    b._check_coupling(receipts)
    # Only these potential domains retain a common specification when q changes.
    invariant = ['market', 'initial_lp_role', 'initial_review', 'initial_kout', 'width_noise',
                 'theta_schedule', 'jit_attempt', 'lp_narrow_count', 'lp_passive_count', 'lp_burn_count']
    for model in c['models']:
        for seed in c['seeds']:
            groups = [receipts[model, q, seed][0] for q in c['noise_shares']]
            for other in groups[1:]:
                for domain in invariant:
                    if groups[0]['domains'].get(domain) != other['domains'].get(domain):
                        raise ValueError('Cross-mix invariant input mismatch '+domain)
    return rows, funnel, flows, seconds


def _tables(rows, funnel, flows):
    grouped = defaultdict(list)
    for row in rows:
        if row['estimator'] == 'analysis_window':
            grouped[row['model'], row['q'], row['policy'], row['cohort']].append(row)
    summary = [dict(model=m, q=q, policy=p, cohort=cohort, metric=metric,
                    **b._stats([r[metric] for r in values]))
               for (m, q, p, cohort), values in sorted(grouped.items()) for metric in METRICS]
    return [('replicas.csv', rows), ('summary.csv', summary), ('paired_policy.csv', policy_pairs(rows)),
            ('paired_mix.csv', mix_pairs(rows)), ('arrival_funnel.csv', funnel), ('taker_flows.csv', flows)]


def _result(c, rows, seconds):
    scope = ('A06a_bounded_pilot_not_long_economic_closure' if c['scope'] == 'pilot_only'
             else 'A06a_long_evaluation_not_reviewed_economic_closure')
    return dict(scope=scope, runs=len(rows)//12,
                workers=c['workers'], replica_rows=len(rows), full_accounting_verified=True,
                no_refit=True, within_mix_coupling=True, cross_mix_invariant_inputs_only=True,
                observer_seconds_total=sum(seconds), observer_seconds_max=max(seconds),
                SD_ddof=1, joint_primary_outcomes=['H_y', 'smart_dex_share'])


def verify(output):
    root = Path(output).resolve()
    c, frozen, base, seeds = _context(root)
    expected = {_home(root, job)/'complete.json' for job in plan(c, frozen)}
    if set(root.glob('runs/*/*/*/seed*/complete.json')) != expected:
        raise ValueError('Run matrix mismatch')
    rows, funnel, flows, seconds = _collect(root, c, frozen, base, seeds, False)
    for name, values in _tables(rows, funnel, flows):
        b._compare_csv(root/name, values)
    result = _result(c, rows, seconds)
    if json.loads((root/'verification.json').read_text()) != result:
        raise ValueError('Verification record mismatch')
    return result


def run(c, output, resume=False):
    origin = validate_design(c)
    root = Path(output).resolve()
    with parallel.exclusive_writer(root):
        if root.exists() and not resume:
            raise FileExistsError(root)
        if not root.exists():
            _setup(root, c, origin)
        c, frozen, base, seeds = _context(root, c)
        rows, funnel, flows, seconds = _collect(root, c, frozen, base, seeds, True)
        for name, values in _tables(rows, funnel, flows):
            if (root/name).exists():
                b._compare_csv(root/name, values)
            else:
                write_replica_csv(root/name, values)
        result = _result(c, rows, seconds)
        if (root/'verification.json').exists():
            if json.loads((root/'verification.json').read_text()) != result:
                raise ValueError('Completion changed')
        else:
            b._write(root/'verification.json', result)
        _context(root, c)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    c = yaml.safe_load(args.config.read_text())
    if args.verify:
        _context(args.output.resolve(), c)
    print(json.dumps(verify(args.output) if args.verify else run(c, args.output, args.resume), indent=2))


if __name__ == '__main__':
    main()
