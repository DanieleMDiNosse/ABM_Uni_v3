"""A07 paired JIT counterfactuals with immutable historical A05 controls.

Separate exact authorization scopes for smoke, T200 pilot and T13000 evaluation.
No refit, simulator mutation, or reinterpretation of historical results.
"""
from __future__ import annotations

import argparse
import ast
import csv
import inspect
import json
import multiprocessing
import os
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

from core.accounting import COHORTS, TAKERS, write_replica_csv
from core.accounting_indexed import verify_accounting
from scripts.analysis import benchmark_fees as b
from scripts.analysis import close_fee_benchmarks as windows
from scripts.analysis import demand_mix as d
from scripts.analysis import parallel_fee_benchmarks as parallel
from scripts.analysis.parallel_fee_benchmarks import _workers

ROOT = b.ROOT
BASELINE = 'abm_results/scenarios/jedc_revision_A05_benchmarks/long_13000_3000_parallel8_v1'
POLICIES = ['toxicity', 'matched_toxicity', 'static_100bps']
ENVIRONMENTS = ['off', 'on']
NATIVE = d.NATIVE + ['total_jit_trades_executed']
FILES = ('effective_config.json', 'native.json', 'ledger.json', 'rng_receipt.json', 'funnel.json', 'draws.json')
CONTRACT = 'A07_inventory_aware_atomic_JIT_frozen_A05_controls_v1'
sha = windows.sha
A06 = 'abm_results/scenarios/jedc_revision_A06_demand_mix/long_13000_3000_parallel8_v1'
HISTORICAL_PINS = {
    BASELINE+'/manifest.json': '55251b6652685e9006607505324382a6a01a3b67b57cc3d2e6908177200efaf9',
    str(Path(BASELINE).parent/'execution_A05_closure_v1/closure.json'):
        '3ca9ef79195388904eb13a8b43e28c87c3c38c485533f6e5090f5be9254c593e',
    str(Path(BASELINE).parent/'execution_parallel8_20261031_v1/completed_parent_readback.json'):
        'ee2263dd0d7734793daff72c49d63ecd2614aa7c298ef835f0db13ff20fafa6b',
    A06+'/manifest.json': '505756bc9831f6bf57e3def4146b2fab1d3f95e60d935d0ce4b5038b43b1683e',
    A06+'/verification.json': '208ec1909ed8816fc008502cf9d79ea337488e32a70f60b80830671500dae54d',
}


def historical_inputs(origin):
    """Accept only the pinned historical graph, never pretend it is current code.

    Reconstruct calibration controls and literal defaults without importing or
    executing archived Python. This deliberately separate reader does not relax
    A05/A06 current-source guards. It validates retained control evidence, not a
    fresh replay of all historical raw trajectories.
    """
    origin = Path(origin).resolve()
    if tuple(origin.parts[-len(Path(BASELINE).parts):]) != Path(BASELINE).parts:
        raise ValueError('Unapproved historical baseline identity')
    anchor = origin.parents[len(Path(BASELINE).parts)-1]
    files = dict(HISTORICAL_PINS)
    for rel, digest in files.items():
        if sha(b._inside(anchor, rel)) != digest:
            raise ValueError('Historical identity pin mismatch: '+rel)
    m = json.loads((origin/'manifest.json').read_text())
    c = m['design']
    b.validate_design(c)
    if (set(m['source_hashes']) != b._sources(c)-{'core/jit.py', 'core/noise_demand.py'}
            or yaml.safe_load((origin/'design.yml').read_text()) != c
            or m['selection_before_evaluation'] is not True or m['evaluation_plan_rule'] != b.EVALUATION_RULE):
        raise ValueError('Unsupported historical source/design contract')
    files[BASELINE+'/design.yml'] = sha(origin/'design.yml')
    for rel, digest in m['source_hashes'].items():
        path = b._inside(origin/'source_snapshot', rel)
        if sha(path) != digest:
            raise ValueError('Historical frozen source changed')
        files[BASELINE+'/source_snapshot/'+rel] = digest
    closure_rel = str(Path(BASELINE).parent/'execution_A05_closure_v1/closure.json')
    readback_rel = str(Path(BASELINE).parent/'execution_parallel8_20261031_v1/completed_parent_readback.json')
    closure = json.loads((anchor/closure_rel).read_text())
    readback = json.loads((anchor/readback_rel).read_text())
    if (closure['state'] != 'A05_closed_scoped_joint_PnL_DEX_share'
            or closure['scientific_bundle_manifest_sha256'] != sha(origin/'manifest.json')
            or closure['readback_sha256'] != sha(anchor/readback_rel)
            or set(readback['artifact_hashes']) != windows.ARTIFACTS):
        raise ValueError('Historical closure graph mismatch')
    for rel, digest in readback['artifact_hashes'].items():
        if sha(b._inside(origin, rel)) != digest:
            raise ValueError('Historical control artifact changed')
        files[BASELINE+'/'+rel] = digest
    a06 = json.loads((anchor/A06/'manifest.json').read_text())
    expected_baseline = {'manifest.json', 'design.yml', 'benchmarks_frozen.json', 'replicas.csv',
                         'verification.json', 'card_closure.json', 'parent_readback.json'} | {
                             'source_snapshot/'+rel for rel in m['source_hashes']}
    if (set(a06['baseline_hashes']) != expected_baseline
            or a06['frozen'] != json.loads((origin/'benchmarks_frozen.json').read_text())):
        raise ValueError('Historical A06 baseline graph mismatch')
    for rel, digest in a06['baseline_hashes'].items():
        if sha(b._inside(anchor/A06/'baseline', rel)) != digest:
            raise ValueError('Historical A06 baseline dependency changed')
        files[A06+'/baseline/'+rel] = digest
    freeze_rel = 'baseline/benchmarks_frozen.json'
    afile = anchor/A06/freeze_rel
    if (sha(afile) != a06['baseline_hashes']['benchmarks_frozen.json']
            or afile.read_bytes() != (origin/'benchmarks_frozen.json').read_bytes()):
        raise ValueError('A05/A06 frozen controls disagree')
    files[A06+'/'+freeze_rel] = sha(afile)
    used = set(c['calibration_seeds']+c['evaluation_seeds']+a06['design']['seeds'])
    if used & {1009, 1010, 1011, 1012}:
        raise ValueError('A07 proposed seeds already present in baseline evidence')
    with (origin/'replicas.csv').open() as stream:
        calibration = [r | dict(seed=int(r['seed']), H_y=float(r['H_y']), mean_fee=float(r['mean_fee']))
                       for r in csv.DictReader(stream) if r['split'] == 'calibration'
                       and r['cohort'] == 'ordinary' and r['estimator'] == 'analysis_window']
    frozen = json.loads((origin/'benchmarks_frozen.json').read_text())
    if b.freeze_benchmarks(c, calibration) != frozen or frozen['Model1']['selected_static'] != 'static_100bps':
        raise ValueError('Historical calibration-derived freeze mismatch')
    base, seed_count = b._frozen_base(origin, c['source_scenario'])
    # The archived producer explicitly disabled JIT in each arm, not just its YAML.
    tree = ast.parse((origin/'source_snapshot/scripts/analysis/benchmark_fees.py').read_text())
    builder = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_run_params')
    disabled = {k.arg: ast.literal_eval(k.value) for n in ast.walk(builder) if isinstance(n, ast.Call)
                for k in n.keywords if k.arg in ['p_jit', 'N_jit']}
    if disabled != {'p_jit': 0., 'N_jit': 0} or base['p_jit'] != 0 or base['N_jit'] != 0:
        raise ValueError('Historical benchmark was not explicitly JIT off')
    # Explicit neutral optional defaults only: no response, legacy impact, fee-only demand.
    # Archives/effective configs remain unchanged; current loading records all three.
    # Unknown parameters and changed/wrong-type defaults still fail closed.
    migration = {'noise_fee_kappa': 0.0, 'external_impact_scale': 1.0, 'noise_demand_mode': 'fee_only'}
    signature = inspect.signature(b.simulate)
    if (set(signature.parameters)-set(base) != set(migration) or set(base)-set(signature.parameters)
            or any(type(signature.parameters[key].default) is not type(value)
                   or signature.parameters[key].default != value for key, value in migration.items())):
        raise ValueError('Historical parameter signature requires an explicit migration')
    base = base | migration
    evidence = dict(contract='pinned_historical_controls_not_current_producer',
                    artifact_hashes=dict(sorted(files.items())),
                    historical_source_hashes=m['source_hashes'], historical_producer_equals_current=False,
                    no_refit=True, baseline_JIT_disabled=True, parameter_migration=migration,
                    fresh_reserved_seeds=[1009, 1010, 1011, 1012],
                    validation_scope='retained_closure_sources_calibration_not_full_raw_replay')
    return frozen, base, seed_count, evidence


def validate_design(c):
    fields = {'schema_version', 'scope', 'model', 'noise_share', 'policies', 'environments',
              'seeds', 'blocks', 'start_block', 'workers', 'baseline'}
    if (not isinstance(c, dict) or set(c) != fields or type(c['schema_version']) is not int
            or c['schema_version'] != 1 or c['model'] != 'Model1'
            or type(c['noise_share']) not in (int, float) or c['noise_share'] != .5
            or c['policies'] != POLICIES or c['environments'] != ENVIRONMENTS
            or c['baseline'] != BASELINE):
        raise ValueError('Require exact versioned A07 Model1/q0.5 three-policy off/on design')
    if c['scope'] not in ['technical_smoke', 'pilot_200_40_v1', 'long_13000_3000_v1']:
        raise ValueError('Require an explicitly authorized A07 scope')
    if c['scope'] == 'technical_smoke':
        if (type(c['blocks']) is not int or not 2 <= c['blocks'] <= 16
                or type(c['start_block']) is not int or not 0 < c['start_block'] < c['blocks']):
            raise ValueError('Technical smoke requires 2..16 integer blocks and positive burn-in')
    else:
        horizon = (200, 40) if c['scope'] == 'pilot_200_40_v1' else (13000, 3000)
        if (type(c['blocks']) is not int or c['blocks'] != horizon[0]
                or type(c['start_block']) is not int or c['start_block'] != horizon[1]
                or type(c['workers']) is not int or c['workers'] != 2):
            raise ValueError('Require exact authorized horizon/burn-in with two workers')
    seeds = [1010, 1011, 1012] if c['scope'] == 'long_13000_3000_v1' else [1009]
    if c['seeds'] != seeds or any(type(s) is not int for s in c['seeds']):
        raise ValueError('Require exact fresh seeds for authorized A07 scope')
    _workers(c['workers'])
    return ROOT/BASELINE


def plan(c):
    validate_design(c)
    return [dict(model=c['model'], q=c['noise_share'], policy=p, jit=j, seed=s)
            for p in POLICIES for j in ENVIRONMENTS for s in c['seeds']]


def _scope_metadata(c):
    """Label execution scope; long completion is not economic review closure."""
    validate_design(c)
    pilot = c['scope'] == 'pilot_200_40_v1'
    long = c['scope'] == 'long_13000_3000_v1'
    label = ('A07_long_evaluation_not_reviewed_economic_closure' if long else
             'A07_bounded_pilot_not_long_economic_evidence' if pilot else
             'A07_technical_smoke_not_economic_evidence')
    return dict(scope=label, economic_pilot_run=pilot, long_campaign_run=long)


def parameters(c, base, frozen, job):
    if job not in plan(c):
        raise ValueError('Unknown A07 cell')
    params = b._run_params(base, c, job['model'], job['seed'], d.policies(frozen, job['model'])[job['policy']])
    return params | dict(config_name='jedc_revision_A07_Model1', record_keys=NATIVE,
                         smart_trades_per_second=.16, noise_trades_per_second=.16,
                         liquidity_perc_jit=.9, jit_flash_loan_fee=.0001,
                         p_jit=1. if job['jit'] == 'on' else 0., N_jit=3 if job['jit'] == 'on' else 0)


def _home(root, job):
    return b._inside(root, Path('runs')/job['model']/job['jit']/job['policy']/f"seed{job['seed']}")


def _cell_paths(root, job):
    """Reject resolved escapes before any cell read, staging or publication."""
    home = _home(root, job)
    for name in FILES + ('complete.json', 'simulation'):
        b._inside(root, home.relative_to(root)/name)
    return home


def _sources():
    return b._sources({'source_scenario': 'configs/scenarios/jedc_revision_A05_long_horizon_v1.yml'}) | {
        'core/accounting_indexed.py', 'scripts/analysis/jit_counterfactuals.py',
        'scripts/analysis/jit_contrasts.py', 'scripts/analysis/demand_mix.py',
        'scripts/analysis/close_fee_benchmarks.py', 'scripts/analysis/screen_horizons.py',
        'scripts/analysis/plot_fee_benchmarks.py', 'scripts/analysis/parallel_fee_benchmarks.py',
        'scripts/analysis/arrival_observer_selective.py', 'scripts/analysis/arrival_observer_indexed.py',
        'scripts/analysis/audit_arrivals.py'}


def _producer_hashes():
    return {name: sha(ROOT/name) for name in sorted(_sources())}


def _validate_raw(path, params, job, seed_count, start):
    """Audit original-token flows and semantic identity before COMPLETE publication."""
    for name in FILES:
        b._inside(path, name)
    actual = json.loads((path/'effective_config.json').read_text())
    if b._json(actual) != b._json(params):
        raise ValueError('Effective configuration mismatch')
    ledger = json.loads((path/'ledger.json').read_text())
    native = json.loads((path/'native.json').read_text())
    receipt = json.loads((path/'rng_receipt.json').read_text())
    draws = json.loads((path/'draws.json').read_text())
    funnel = json.loads((path/'funnel.json').read_text())
    verify_accounting(ledger)
    b._check_population(ledger, params, seed_count)
    n = params['T']
    if ledger['seed'] != job['seed'] or ledger['completed_blocks'] != n or ledger['block_time'] != 5:
        raise ValueError('Ledger cell/horizon identity mismatch')
    for key in NATIVE:
        if key.startswith('total_'):
            if type(native[key]) is not int or native[key] < 0:
                raise ValueError('Invalid native execution total')
        elif len(native[key]) != n:
            raise ValueError('Invalid native series length')
    snap = {(r['block'], r['cohort']): r for r in ledger['snapshots']}
    for cohort, key in [('active', 'lp_pnl_active'), ('passive', 'lp_pnl_passive'),
                        ('jit', 'jiter_pnl_series')]:
        for t, value in enumerate(native[key]):
            windows._close(value, snap[t, cohort]['H_y'])
    for t in range(n):
        windows._close(native['lp_pnl_total'][t], sum(snap[t, c]['H_y'] for c in ['active', 'passive']))
        windows._close(native['lp_fee_value_total_series'][t],
                       sum(snap[t, c]['fee_mtm_y'] for c in ['active', 'passive']))
        windows._close(native['jiter_flash_fee_paid_series'][t], snap[t, 'jit']['flash_cost_y'])
        if snap[t, 'jit']['wealth_y'] < snap[t-1, 'jit']['wealth_y']:
            raise ValueError('Atomic JIT accepted a negative realized cash increment')
    mints = sum(r['cohort'] == 'jit' and r['kind'] == 'mint' for r in ledger['activity'])
    burns = sum(r['cohort'] == 'jit' and r['kind'] == 'burn' for r in ledger['activity'])
    if mints != burns or burns != native['total_jit_trades_executed']:
        raise ValueError('Unclosed JIT round trip or native count mismatch')
    if job['jit'] == 'off' and (mints or ledger['financing']):
        raise ValueError('JIT activity in disabled environment')
    b._check_receipt(receipt, params, seed_count)
    if receipt['receipt_path'] != str(Path(params['results_root']).parent/'rng_receipt.json'):
        raise ValueError('Receipt location does not resolve to final cell')
    b.check_fee_schedule(native, ledger['swaps'], start, n,
                         params['f0'] if params['fee_mode'] == 'static' else None)
    d.check_funnel(funnel, draws, native, params)
    rows, payers, makers = [], [], []
    tag = job
    for estimator, a in [('lifetime_final', 0), ('analysis_window', start)]:
        paid = [r for r in ledger['paid'] if a <= r['block'] < n]
        transfers = [r for r in ledger['transfers'] if a <= r['block'] < n]
        denominator = sum(r['fee_flow_y'] for r in paid)
        finance = [r for r in ledger['financing'] if a <= r['block'] < n]
        for row in windows.window_rows(ledger, native, [(a, n)], job['model'], job['policy'], job['seed']):
            windows._close(row['H_y'], row['fee_flow_y']-row['lvr_flow_residual_y']-row['flash_cost_y'])
            members = {'ordinary': ['active', 'passive'], 'all_lp': list(COHORTS)}.get(
                row['cohort'], [row['cohort']])
            first = {key: sum(snap[a-1, cohort][key] for cohort in members)
                     for key in ['wealth_y', 'benchmark_y', 'fees0', 'fees1']}
            last = {key: sum(snap[n-1, cohort][key] for cohort in members)
                    for key in ['wealth_y', 'benchmark_y', 'fees0', 'fees1']}
            rows.append(row | tag | dict(estimator=estimator,
                wealth_start_y=first['wealth_y'], wealth_end_y=last['wealth_y'],
                benchmark_start_y=first['benchmark_y'], benchmark_end_y=last['benchmark_y'],
                fees0=last['fees0']-first['fees0'], fees1=last['fees1']-first['fees1'],
                fee_share_total_event_flow=row['fee_flow_y']/denominator if denominator > 0 else None,
                financing_principal_value_y=sum(r['principal_value_y'] for r in finance)
                if row['cohort'] in ['jit', 'all_lp'] else 0.,
                information=b.INFO[params['fee_mode']]))
        for taker in TAKERS:
            events = [r for r in paid if r['taker'] == taker]
            total = sum(r['fee_flow_y'] for r in events)
            payers.append(tag | dict(estimator=estimator, taker=taker,
                **{key: sum(r[key] for r in events) for key in
                   ['fees0', 'fees1', 'fee_flow_y', 'gross_input_value_y', 'pool_swaps']}))
            for cohort in COHORTS:
                selected = [r for r in transfers if r['taker'] == taker and r['cohort'] == cohort]
                values = {key: sum(r[key] for r in selected) for key in ['fees0', 'fees1', 'fee_flow_y']}
                makers.append(tag | dict(estimator=estimator, taker=taker, cohort=cohort,
                    fee_share_within_payer=values['fee_flow_y']/total if total > 0 else None, **values))
    diagnostic = job | dict(jit_mints=mints, jit_burns=burns,
        positive_jit_observed=burns > 0, financing_events=len(ledger['financing']),
        final_jit_wealth_y=snap[n-1, 'jit']['wealth_y'],
        inventory_closure_witness='matched_mint_burn_counts_plus_atomic_runner_contract_not_independent_position_trace',
        fee_token0_observed=any(r['cohort'] == 'jit' and r['fees0'] > 0 for r in ledger['transfers']),
        fee_token1_observed=any(r['cohort'] == 'jit' and r['fees1'] > 0 for r in ledger['transfers']))
    return rows, [tag | r for r in funnel], payers, makers, receipt, diagnostic


def _job(args):
    root, c, frozen, base, seed_count, job, source_hashes, execute = args
    root = Path(root)
    home = _cell_paths(root, job)
    params = parameters(c, base, frozen, job) | dict(results_root=str(home/'simulation'))
    if _producer_hashes() != source_hashes:
        raise ValueError('Producer drift before run/reuse')
    if not home.exists():
        if not execute:
            raise ValueError('Missing cell completion')
        home.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix='.'+home.name+'.inprogress-', dir=home.parent))
        started = time.perf_counter()
        # Runtime storage is private; only location fields are canonicalized for publication.
        native, draws, funnel = d.observe(params | dict(results_root=str(stage/'simulation')))
        b._write(stage/'effective_config.json', params)
        b._write(stage/'native.json', {k: native[k].tolist() if hasattr(native[k], 'tolist') else native[k]
                                      for k in NATIVE})
        shutil.copyfile(native['accounting']['path'], stage/'ledger.json')
        receipt = json.loads(Path(native['rng_protocol']['receipt_path']).read_text())
        receipt['receipt_path'] = str(home/'rng_receipt.json')
        b._write(stage/'rng_receipt.json', receipt)
        b._write(stage/'draws.json', draws)
        b._write(stage/'funnel.json', funnel)
        audit = time.perf_counter()
        result = _validate_raw(stage, params, job, seed_count, c['start_block'])
        if _producer_hashes() != source_hashes:
            raise ValueError('Producer drift during run')
        # Marker precedes atomic directory publication; no unvalidated public cell.
        b._write(stage/'complete.json', dict(contract=CONTRACT, job=job, source_hashes=source_hashes,
            hashes={name: sha(stage/name) for name in FILES},
            phases=dict(simulation_observer_write_seconds=audit-started,
                        audit_aggregate_seconds=time.perf_counter()-audit),
            location_normalization='effective_results_root_and_receipt_path_only'))
        _cell_paths(root, job)
        stage.rename(home)
        return result
    done = json.loads((home/'complete.json').read_text())
    if (done['contract'] != CONTRACT or done['job'] != job or done['source_hashes'] != source_hashes
            or set(done['hashes']) != set(FILES)):
        raise ValueError('Cell completion identity mismatch')
    if any(sha(home/name) != digest for name, digest in done['hashes'].items()):
        raise ValueError('Cell artifact changed')
    return _validate_raw(home, params, job, seed_count, c['start_block'])


def _initialize(root, c):
    frozen, base, seeds, evidence = historical_inputs(ROOT/c['baseline'])
    hashes = _producer_hashes()
    stage = Path(tempfile.mkdtemp(prefix='.'+root.name+'.init-', dir=root.parent))
    try:
        for rel, digest in evidence['artifact_hashes'].items():
            target = stage/'historical'/rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/rel, target)
            if sha(target) != digest:
                raise ValueError('Historical input changed during initialization')
        for rel, digest in hashes.items():
            target = stage/'source_snapshot'/rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/rel, target)
            if sha(target) != digest:
                raise ValueError('Producer changed during initialization')
        b._write(stage/'manifest.json', dict(schema_version=1, contract=CONTRACT, design=c,
            frozen=frozen, historical=evidence, source_hashes=hashes, jobs=plan(c),
            git_head=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
            historical_producer_equals_current=False, no_refit=True))
        (stage/'design.yml').write_text(yaml.safe_dump(c, sort_keys=False))
        if _producer_hashes() != hashes or historical_inputs(ROOT/c['baseline'])[3] != evidence:
            raise ValueError('Dependency drift before initialization publication')
        stage.rename(root)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def _context(root, expected=None):
    m = json.loads(b._inside(root, 'manifest.json').read_text())
    c = m['design']
    validate_design(c)
    # Validate the entire requested namespace before reusing or computing a cell.
    for job in plan(c):
        _cell_paths(root, job)
    if expected is not None and b._json(expected) != b._json(c):
        raise ValueError('Expected design changed')
    if (m['contract'] != CONTRACT or m['schema_version'] != 1 or m['no_refit'] is not True
            or m['historical_producer_equals_current'] is not False
            or m['jobs'] != plan(c) or yaml.safe_load(b._inside(root, 'design.yml').read_text()) != c):
        raise ValueError('Design/contract identity mismatch')
    if m['source_hashes'] != _producer_hashes():
        raise ValueError('Current producer changed')
    for rel, digest in m['source_hashes'].items():
        if sha(b._inside(root/'source_snapshot', rel)) != digest:
            raise ValueError('Producer snapshot changed')
    # Both the original evidence and the retained copy must still validate.
    frozen, base, seed_count, evidence = historical_inputs(ROOT/c['baseline'])
    copied = historical_inputs(b._inside(root, Path('historical')/c['baseline']))
    if (m['historical'] != evidence or copied[3] != evidence or m['frozen'] != frozen
            or copied[:3] != (frozen, base, seed_count)):
        raise ValueError('Historical control dependency changed')
    return c, frozen, base, seed_count, m['source_hashes']


def _collect(root, context, execute):
    c, frozen, base, seed_count, source_hashes = context
    args = [(str(root), c, frozen, base, seed_count, job, source_hashes, execute) for job in plan(c)]
    if c['workers'] == 1:
        results = [_job(arg) for arg in args]
    else:
        with ProcessPoolExecutor(max_workers=c['workers'], mp_context=multiprocessing.get_context('spawn'),
                                 initializer=parallel._worker_init) as pool:
            results = list(pool.map(_job, args))
    receipts = defaultdict(list)
    rows, funnels, payers, makers, diagnostics = [], [], [], [], []
    for job, result in zip(plan(c), results):
        new, funnel, payer, maker, receipt, diagnostic = result
        rows.extend(new)
        funnels.extend(funnel)
        payers.extend(payer)
        makers.extend(maker)
        diagnostics.append(diagnostic)
        receipts[job['seed']].append(receipt)
    b._check_coupling(receipts)
    from scripts.analysis.jit_contrasts import tables

    output = [('replicas.csv', rows)] + tables(rows, c['seeds']) + [
        ('arrival_funnel.csv', funnels), ('taker_flows.csv', payers),
        ('maker_by_taker.csv', makers), ('jit_support.csv', diagnostics)]
    result = dict(contract=CONTRACT, **_scope_metadata(c),
        runs=len(args), replica_rows=len(rows), cell_identity_axes=['model', 'q', 'policy', 'jit', 'seed'],
        cross_environment_exogenous_coupling=True, no_refit=True, accounting_verified=True,
        source_and_controls_verified=True, SD_ddof=1,
        jit_positive_cells=sum(r['positive_jit_observed'] for r in diagnostics))
    return output, result


def _matrix(root, c):
    expected = {_home(root, job)/'complete.json' for job in plan(c)}
    if set(root.glob('runs/*/*/*/seed*/complete.json')) != expected:
        raise ValueError('Incomplete/extra JIT run matrix')


def verify(output, expected=None):
    root = Path(output).resolve()
    context = _context(root, expected)
    _matrix(root, context[0])
    tables, result = _collect(root, context, False)
    for name, rows in tables:
        b._compare_csv(b._inside(root, name), rows)
    if json.loads(b._inside(root, 'verification.json').read_text()) != result:
        raise ValueError('Verification record mismatch')
    _context(root, expected)
    return result


def _publish_table(path, rows):
    """Publish a complete CSV atomically without overwriting an existing record.

    A private sibling keeps interruption bytes out of the final namespace.
    Hard-link publication is atomic and fails if the target already exists;
    unlike replace/rename it never silently overwrites a scientific table.
    """
    path = b._inside(path.parent, path.name)
    if path.exists():
        b._compare_csv(path, rows)
        return
    stage = Path(tempfile.mkdtemp(prefix='.'+path.name+'.inprogress-', dir=path.parent))
    try:
        temporary = stage/path.name
        write_replica_csv(temporary, rows)
        b._compare_csv(temporary, rows)
        os.link(temporary, path)
    finally:
        shutil.rmtree(stage)


def run(c, output, resume=False):
    validate_design(c)
    # Validate historical inputs before even creating output/lock directories.
    historical_inputs(ROOT/c['baseline'])
    root = Path(output).resolve()
    with parallel.exclusive_writer(root):
        if root.exists() and not resume:
            raise FileExistsError(root)
        if not root.exists():
            _initialize(root, c)
        context = _context(root, c)
        tables, result = _collect(root, context, True)
        _matrix(root, c)
        _context(root, c)
        for name, rows in tables:
            _publish_table(root/name, rows)
        verification = b._inside(root, 'verification.json')
        if verification.exists():
            if json.loads(verification.read_text()) != result:
                raise ValueError('Completion changed')
        else:
            _context(root, c)
            b._write(verification, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    c = yaml.safe_load(args.config.read_text())
    if args.validate_only:
        validate_design(c)
        evidence = historical_inputs(ROOT/c['baseline'])[3]
        if args.output.exists():
            raise FileExistsError(args.output)
        result = dict(scope='A07_preflight_only_no_simulation', historical=evidence,
                      jobs=plan(c), source_hashes=_producer_hashes())
    else:
        result = verify(args.output, c) if args.verify else run(c, args.output, args.resume)
    print(b._json(result))


if __name__ == '__main__':
    main()
