"""A06b fee-elastic noise experiments; frozen A05 controls, JIT off.

Authorized: exact T200/start40/seed1109 pilot, T2..8 technical smokes,
or T13000/start3000/three-seed/10-worker long21. No static-100bps execution.
CLI: python -m scripts.analysis.elastic_demand --config CONFIG --output ROOT
Add --validate-only (no writes), --verify (read-only), or --resume.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import shutil
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import yaml

from core.accounting import COHORTS, TAKERS
from core.accounting_indexed import verify_accounting
from core.noise_demand import noise_arrival_rate
from scripts.analysis import benchmark_fees as b
from scripts.analysis import close_fee_benchmarks as windows
from scripts.analysis import demand_mix as d
from scripts.analysis import jit_counterfactuals as j
from scripts.analysis import parallel_fee_benchmarks as parallel

ROOT = b.ROOT
BASELINE = j.BASELINE
POLICIES = ['toxicity', 'matched_toxicity', 'static_1bps']
SENSITIVITIES = dict(zero=0., half_at_10bps=math.log(2)/9, tenth_at_10bps=math.log(10)/9)
MATCHED = .0005572202735677404
NATIVE = j.NATIVE + ['noise_arrival_rate_series']
FILES = j.FILES
CONTRACT = 'A06b_elastic_noise_committed_fee_1bps_pilot_v1'
METRICS = b.METRICS + ['mean_fee', 'noise_arrivals', 'noise_dex_execs', 'noise_dex_share']
A07_CONFIGS = ['configs/experiments/jedc_A07_jit_'+x+'_v1.yml' for x in ['technical_smoke', 'pilot', 'long']]
NOISE_DOMAINS = {'noise_arrivals', 'noise_side', 'noise_notional'}
LONG_SCOPE = 'long_13000_3000_v1'
LONG_SEEDS = [1201, 1202, 1203]
PILOT = 'abm_results/scenarios/jedc_revision_A06b_elastic/pilot_200_40_v1'
PILOT_READBACK = 'abm_results/provenance/jedc_A06b_pilot_200_40_v1/completion_readback.json'
PILOT_MANIFEST_SHA = '3966a78f9f75b01120c63aa9330398b799ec4038b6f10cf769f8bc7b25045480'
PILOT_VERIFICATION_SHA = '1133502ce726ffecaa1446916cc88c5f1ee5f25be2b556e593ae92e773d8234b'
PILOT_READBACK_SHA = 'cc9bca7507a4c143851684c6fc0ca22fca23188c7736fb6f518c807020e7dd88'
COUPLED = ['market', 'smart_arrivals', 'initial_lp_role', 'initial_review', 'initial_kout',
           'lp_narrow_count', 'lp_passive_count', 'lp_burn_count']
sha = windows.sha


def validate_design(c):
    fields = {'schema_version', 'scope', 'model', 'noise_share', 'policies', 'sensitivities',
              'seeds', 'blocks', 'start_block', 'workers', 'baseline'}
    if (not isinstance(c, dict) or set(c) != fields or type(c['schema_version']) is not int
            or c['schema_version'] != 1 or c['model'] != 'Model1'
            or type(c['noise_share']) not in (int, float) or c['noise_share'] != .5
            or c['policies'] != POLICIES or c['sensitivities'] != list(SENSITIVITIES)
            or c['baseline'] != BASELINE or not isinstance(c['seeds'], list)
            or any(type(s) is not int for s in c['seeds'])
            or any(type(c[k]) is not int for k in ['blocks', 'start_block', 'workers'])):
        raise ValueError('Require exact versioned A06b Model1/q-reference .5 design')
    if c['scope'] == 'technical_smoke':
        valid = 2 <= c['blocks'] <= 8 and c['start_block'] == 1 and c['workers'] in [1, 2]
    elif c['scope'] == 'pilot_200_40_v1':
        valid = (c['blocks'], c['start_block'], c['workers']) == (200, 40, 2)
    elif c['scope'] == LONG_SCOPE:
        valid = (c['blocks'], c['start_block'], c['workers']) == (13000, 3000, 10)
    else:
        raise ValueError('Unapproved A06b scope')
    if not valid or c['seeds'] != (LONG_SEEDS if c['scope'] == LONG_SCOPE else [1109]):
        raise ValueError('Require exact authorized horizon/burn-in/workers')
    return ROOT/BASELINE


def plan(c):
    validate_design(c)
    return [dict(model='Model1', policy=p, sensitivity=s, seed=seed)
            for p in POLICIES for s in SENSITIVITIES for seed in c['seeds']
            if c['scope'] != LONG_SCOPE or p != 'static_1bps' or s == 'zero']


def _retained_pilot(anchor):
    """Validate archived producer evidence, not replay with current source code.

    The manifest, verification and completion readback are pinned. Raw files
    are checked against their archived completion markers; all nine published
    tables against the pinned readback. Ancillary simulation files are copied
    and content-addressed, not promoted to independently validated evidence.
    """
    root = b._inside(anchor, PILOT)
    readback_path = b._inside(anchor, PILOT_READBACK)
    if (sha(b._inside(root, 'manifest.json')) != PILOT_MANIFEST_SHA
            or sha(b._inside(root, 'verification.json')) != PILOT_VERIFICATION_SHA
            or sha(readback_path) != PILOT_READBACK_SHA):
        raise ValueError('Retained pilot pinned identity changed')
    manifest = json.loads((root/'manifest.json').read_text())
    readback = json.loads(readback_path.read_text())
    old_design = manifest['design']
    validate_design(old_design)
    if (old_design['scope'] != 'pilot_200_40_v1' or manifest['jobs'] != plan(old_design)
            or readback['manifest_sha256'] != PILOT_MANIFEST_SHA
            or readback['verification_sha256'] != PILOT_VERIFICATION_SHA
            or readback['static_1bps_invariant'] is not True
            or readback['raw_artifacts'] != 54 or len(readback['artifact_hashes']) != 9):
        raise ValueError('Retained pilot provenance contract changed')
    for folder, mapping in [('source_snapshot', manifest['source_hashes']),
                            ('historical', manifest['historical']['artifact_hashes'])]:
        for rel, digest in mapping.items():
            if sha(b._inside(root, Path(folder)/rel)) != digest:
                raise ValueError('Retained pilot source/historical hash changed')
    for rel, digest in readback['artifact_hashes'].items():
        if sha(b._inside(root, rel)) != digest:
            raise ValueError('Retained pilot table hash changed')
    for job in manifest['jobs']:
        home = _cell_paths(root, job)
        marker = json.loads((home/'complete.json').read_text())
        if (set(marker) != {'contract', 'job', 'source_hashes', 'hashes'}
                or marker['contract'] != CONTRACT or marker['job'] != job
                or marker['source_hashes'] != manifest['source_hashes']
                or set(marker['hashes']) != set(FILES)
                or any(sha(b._inside(home, rel)) != digest for rel, digest in marker['hashes'].items())):
            raise ValueError('Retained pilot raw completion hash changed')
    files = {PILOT+'/'+str(p.relative_to(root)): sha(b._inside(root, p.relative_to(root)))
             for p in sorted(root.rglob('*')) if p.is_file()}
    if len(files) != readback['readonly_verify_resume_files_unchanged']:
        raise ValueError('Retained pilot file coverage changed')
    return files | {PILOT_READBACK: PILOT_READBACK_SHA}


def historical_inputs(origin):
    """Extend the AST-only historical bridge with pre-freeze seed disjointness."""
    frozen, base, seed_count, evidence = j.historical_inputs(origin)
    anchor = Path(origin).resolve().parents[len(Path(BASELINE).parts)-1]
    a05 = json.loads(b._inside(anchor, BASELINE+'/manifest.json').read_text())['design']
    a06 = json.loads(b._inside(anchor, j.A06+'/manifest.json').read_text())['design']
    used = set(a05['calibration_seeds'] + a05['evaluation_seeds'] + a06['seeds'])
    extra = {}
    reserved = set()
    for rel in A07_CONFIGS:
        path = b._inside(anchor, rel)
        config = yaml.safe_load(path.read_text())
        reserved.update(config['seeds'])
        extra[rel] = sha(path)
    if reserved != {1009, 1010, 1011, 1012} or 1109 in used | reserved:
        raise ValueError('A06b seed is not fresh relative to historical A05/A06/A07')
    if set(LONG_SEEDS) & (used | reserved | {1109}):
        raise ValueError('A06b long seeds overlap historical A05/A06/A07/pilot seeds')
    if (frozen['Model1']['matched_fees']['toxicity'] != MATCHED
            or base.get('noise_fee_kappa') != 0):
        raise ValueError('Unexpected historical control or explicit parameter migration')
    evidence = deepcopy(evidence)
    evidence['artifact_hashes'].update(extra)
    evidence['artifact_hashes'].update(_retained_pilot(anchor))
    evidence.update(fresh_seed=1109, a07_reserved_seeds=sorted(reserved),
                    historical_used_seeds=sorted(used), fresh_long_seeds=list(LONG_SEEDS),
                    pilot_seed=1109,
                    pilot_validation_scope='retained_pinned_provenance_not_current_producer')
    return frozen, base, seed_count, evidence


def parameters(c, base, frozen, job):
    if job not in plan(c) or type(job.get('seed')) is not int:
        raise ValueError('Unknown A06b canonical cell')
    if frozen['Model1']['matched_fees']['toxicity'] != MATCHED:
        raise ValueError('Frozen mean-matched fee changed; no refit permitted')
    overrides = {'toxicity': dict(fee_mode='toxicity'),
                 'matched_toxicity': dict(fee_mode='static', f0=MATCHED, f_min=MATCHED, f_max=MATCHED),
                 'static_1bps': b.static_overrides(1)}[job['policy']]
    return b._run_params(base, c, job['model'], job['seed'], overrides) | dict(
        config_name='jedc_revision_A06b_Model1', record_keys=NATIVE,
        smart_trades_per_second=.16, noise_trades_per_second=.16,
        noise_fee_kappa=SENSITIVITIES[job['sensitivity']], p_jit=0., N_jit=0)


def _sources():
    return j._sources() | {'core/noise_demand.py', 'scripts/analysis/elastic_demand.py',
                           'configs/experiments/jedc_A06b_elastic_pilot_v1.yml',
                           'configs/experiments/jedc_A06b_elastic_long_v1.yml'}


def _producer_hashes():
    return {rel: sha(ROOT/rel) for rel in sorted(_sources())}


def _home(root, job):
    if (set(job) != {'model', 'policy', 'sensitivity', 'seed'} or job['model'] != 'Model1'
            or job['policy'] not in POLICIES or job['sensitivity'] not in SENSITIVITIES
            or type(job['seed']) is not int or job['seed'] not in [1109, *LONG_SEEDS]):
        raise ValueError('Invalid canonical job identity')
    return b._inside(root, Path('runs')/job['model']/job['sensitivity']/job['policy']/f"seed{job['seed']}")


def _cell_paths(root, job):
    home = _home(root, job)
    for name in FILES + ('complete.json', 'simulation'):
        b._inside(root, home.relative_to(root)/name)
    return home


def _check_receipt(receipt, params, seed_count, rates):
    """Validate declared endogenous scope before checking a legacy projection.

    Only the noise-model descriptor and shared-domain declaration are projected;
    original domains, counts, hashes and all other spec fields are untouched.
    Zero-rate underflow is refused explicitly, never certified with false counts.
    """
    projection = deepcopy(receipt)
    kappa = params['noise_fee_kappa']
    spec = projection.get('effective_exogenous_spec', {})
    if kappa > 0:
        expected = dict(model='exponential_committed_fee_1bps_v1', kappa=kappa,
                        reference_fee_bps=1., reference_rate_per_second=.16, rate_is_endogenous=True)
        if (b._json(spec.get('noise_demand')) != b._json(expected)
                or receipt.get('shared_exogenous_domains') != [x for x in b.SHARED if x not in NOISE_DOMAINS]):
            raise ValueError('Endogenous noise descriptor/shared scope mismatch')
        if any(rate == 0 for rate in rates):
            raise ValueError('Noise underflow: zero-rate receipt audit unsupported; fail closed')
        del spec['noise_demand']
        projection['shared_exogenous_domains'] = list(b.SHARED)
    elif 'noise_demand' in spec:
        raise ValueError('Unexpected zero-kappa noise descriptor')
    b._check_receipt(projection, params, seed_count)
    if receipt['receipt_path'] != str(Path(params['results_root']).parent/'rng_receipt.json'):
        raise ValueError('Receipt final location mismatch')


def check_demand(funnel, draws, native, params):
    """Recompute every per-second mean from the fee committed for that block."""
    n, B = params['T'], params['block_time']
    rates = [noise_arrival_rate(.16, fee, params['noise_fee_kappa']) for fee in native['fee_series']]
    if native['noise_arrival_rate_series'] != rates:
        raise ValueError('Native noise rate differs from applied fee/pure kernel')
    # Reuse funnel conservation without changing raw rows or the old constant-rate validator.
    if [r['block'] for r in funnel] != list(range(n)):
        raise ValueError('Funnel block coverage mismatch')
    for role in ['smart', 'noise']:
        selected = [r for r in draws if r['domain'] == role+'_arrivals']
        expected_seconds = [t*B+k for t in range(n) for k in range(B)
                            if role == 'smart' or rates[t] > 0]
        if [r['second'] for r in selected] != expected_seconds:
            raise ValueError('Arrival draw clock/coverage mismatch')
        totals = defaultdict(int)
        for draw in selected:
            second = draw['second']
            block = second//B
            expected = .16 if role == 'smart' else rates[block]
            if (draw['block'] != block or draw['mean'] != expected
                    or type(draw['value']) is not int or draw['value'] < 0):
                raise ValueError('Arrival draw mean/value mismatch')
            totals[block] += draw['value']
        for row in funnel:
            counts = {key: row[role+'_'+key] for key in ['arrivals', 'queued', 'cex_exec', 'dex_exec',
                        'prequeue_noop', 'postqueue_noop', 'slippage_reject']}
            if (any(type(v) is not int or v < 0 for v in counts.values())
                    or counts['arrivals'] != counts['queued']+counts['cex_exec']+counts['prequeue_noop']
                    or counts['queued'] != counts['dex_exec']+counts['postqueue_noop']
                    or counts['slippage_reject'] > counts['postqueue_noop']
                    or counts['arrivals'] != totals[row['block']]):
                raise ValueError('Funnel conservation mismatch')
            if role == 'smart' and any(row['smart_'+v+'_exec'] != native['smart_router_'+v+'_exec_count'][row['block']]
                                       for v in ['dex', 'cex']):
                raise ValueError('Funnel/native routing mismatch')
            if role == 'noise' and row['noise_cex_exec'] != 0:
                raise ValueError('Noise must remain DEX-only')
        key = 'total_smart_router_swaps' if role == 'smart' else 'total_noise_trader_swaps'
        if sum(r[role+'_dex_exec']+r[role+'_cex_exec'] for r in funnel) != native[key]:
            raise ValueError('Funnel/native total mismatch')
    return rates


def _validate_raw(path, params, job, seed_count, start):
    raw = {name: json.loads(b._inside(path, name).read_text()) for name in FILES}
    if b._json(raw['effective_config.json']) != b._json(params):
        raise ValueError('Effective configuration mismatch')
    ledger, native = raw['ledger.json'], raw['native.json']
    receipt, draws, funnel = raw['rng_receipt.json'], raw['draws.json'], raw['funnel.json']
    verify_accounting(ledger)
    b._check_population(ledger, params, seed_count)
    n = params['T']
    if ledger['seed'] != job['seed'] or ledger['completed_blocks'] != n or ledger['block_time'] != 5:
        raise ValueError('Ledger identity/horizon mismatch')
    if set(native) != set(NATIVE):
        raise ValueError('Native key coverage mismatch')
    for key in NATIVE:
        if key.startswith('total_'):
            if type(native[key]) is not int or native[key] < 0:
                raise ValueError('Invalid native execution total')
        elif len(native[key]) != n or any(type(v) not in [int, float] or not math.isfinite(v) for v in native[key]):
            raise ValueError('Invalid native series')
    b._native_check(job, ledger, native, start)
    snap = {(r['block'], r['cohort']): r for r in ledger['snapshots']}
    for t in range(n):
        for cohort, key in [('active', 'lp_pnl_active'), ('passive', 'lp_pnl_passive'), ('jit', 'jiter_pnl_series')]:
            windows._close(native[key][t], snap[t, cohort]['H_y'])
        windows._close(native['lp_pnl_total'][t], sum(snap[t, c]['H_y'] for c in ['active', 'passive']))
        windows._close(native['lp_fee_value_total_series'][t],
                       sum(snap[t, c]['fee_mtm_y'] for c in ['active', 'passive']))
        windows._close(native['jiter_flash_fee_paid_series'][t], snap[t, 'jit']['flash_cost_y'])
    if (params['p_jit'] != 0 or params['N_jit'] != 0 or ledger['financing']
            or any(r['cohort'] == 'jit' for r in ledger['activity'])
            or native['total_jit_trades_executed'] != 0
            or any(native['jiter_pnl_series']) or any(native['jiter_flash_fee_paid_series'])):
        raise ValueError('JIT must remain disabled')
    b.check_fee_schedule(native, ledger['swaps'], start, n, params['f0'] if params['fee_mode'] == 'static' else None)
    rates = check_demand(funnel, draws, native, params)
    _check_receipt(receipt, params, seed_count, rates)
    rows, payers, makers, diagnostics = [], [], [], []
    for estimator, a in [('lifetime_final', 0), ('analysis_window', start)]:
        selected_funnel = funnel[a:]
        noise_arrivals = sum(r['noise_arrivals'] for r in selected_funnel)
        noise_dex = sum(r['noise_dex_exec'] for r in selected_funnel)
        smart_dex = sum(r['smart_dex_exec'] for r in selected_funnel)
        smart_cex = sum(r['smart_cex_exec'] for r in selected_funnel)
        paid = [r for r in ledger['paid'] if a <= r['block'] < n]
        transfers = [r for r in ledger['transfers'] if a <= r['block'] < n]
        for row in windows.window_rows(ledger, native, [(a, n)], job['model'], job['policy'], job['seed']):
            windows._close(row['H_y'], row['fee_flow_y']-row['lvr_flow_residual_y']-row['flash_cost_y'])
            rows.append(row | job | dict(estimator=estimator, q_reference=.5,
                mean_fee=b._stats(native['fee_series'][a:])['mean'],
                gross_input_value_y=sum(r['gross_input_value_y'] for r in paid),
                smart_dex_share=smart_dex/(smart_dex+smart_cex) if smart_dex+smart_cex else None,
                noise_arrivals=noise_arrivals, noise_dex_execs=noise_dex,
                noise_dex_share=noise_dex/noise_arrivals if noise_arrivals else None))
        for taker in TAKERS:
            events = [r for r in paid if r['taker'] == taker]
            total = sum(r['fee_flow_y'] for r in events)
            payers.append(job | dict(estimator=estimator, taker=taker, **{
                key: sum(r[key] for r in events)
                for key in ['fees0', 'fees1', 'fee_flow_y', 'gross_input_value_y', 'pool_swaps']}))
            for cohort in COHORTS:
                selected = [r for r in transfers if r['taker'] == taker and r['cohort'] == cohort]
                values = {key: sum(r[key] for r in selected) for key in ['fees0', 'fees1', 'fee_flow_y']}
                makers.append(job | dict(estimator=estimator, taker=taker, cohort=cohort,
                    fee_share_within_payer=values['fee_flow_y']/total if total else None, **values))
        expected = sum(rates[a:])*params['block_time']
        diagnostics.append(job | dict(estimator=estimator, kappa=params['noise_fee_kappa'],
            reference_rate_per_second=.16, expected_noise_arrivals=expected, observed_noise_arrivals=noise_arrivals,
            noise_arrival_to_expected_ratio=noise_arrivals/expected if expected else None,
            noise_dex_execs=noise_dex, noise_dex_share=noise_dex/noise_arrivals if noise_arrivals else None,
            rate_min=min(rates[a:]), rate_max=max(rates[a:]),
            interpretation='paired_seed_pilot_not_economic_superiority_or_elasticity_estimation'))
    return rows, [job | r for r in funnel], payers, makers, receipt, diagnostics


def contrast_tables(rows, seeds, *, deduplicate_static=False):
    """Pair within seeds; sample SD/MCSE across seeds, not blocks or LP agents.

    Long21 retains only actual zero-kappa static replicas. Nonzero-kappa
    statistical references resolve to that same run within each seed; no rows
    or effective configurations are manufactured. G = Htox - Href and
    D = G(kappa) - G(0), with nulls propagated before across-seed statistics.
    """
    if (not seeds or any(type(seed) is not int for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('Require unique integer independent seed identities')
    if deduplicate_static and len(seeds) != 3:
        raise ValueError('Shared-reference long21 requires three independent seeds / 21 cells per cohort')
    picked = [r for r in rows if r['estimator'] == 'analysis_window']
    index = {}
    cohorts = sorted({r['cohort'] for r in picked})
    for r in picked:
        key = (r['model'], r['cohort'], r['policy'], r['sensitivity'], r['seed'])
        if key in index:
            raise ValueError('Duplicate paired replica')
        index[key] = r
    expected = {('Model1', c, p, s, seed) for c in cohorts for p in POLICIES
                for s in SENSITIVITIES for seed in seeds
                if not deduplicate_static or p != 'static_1bps' or s == 'zero'}
    if not expected or set(index) != expected:
        raise ValueError('Missing/extra paired replica matrix')

    def source(p, s):
        return 'zero' if deduplicate_static and p == 'static_1bps' else s

    def lookup(cohort, p, s, seed):
        return index['Model1', cohort, p, source(p, s), seed]

    def reuse(p, s):
        return (dict(reference_reused=source(p, s) != s, source_sensitivity=source(p, s))
                if deduplicate_static else {})

    def stats(values):
        result = b._stats(values)
        return result | dict(MCSE=result['SD']/math.sqrt(result['n']) if result['SD'] is not None else None, ddof=1)

    policy, sensitivity, summary = [], [], []
    for cohort in cohorts:
        for p in POLICIES:
            for s in SENSITIVITIES:
                for metric in METRICS:
                    summary.append(dict(model='Model1', cohort=cohort, policy=p, sensitivity=s, metric=metric,
                        **reuse(p, s), **stats([lookup(cohort, p, s, seed)[metric] for seed in seeds])))
        for metric in METRICS:
            for s in SENSITIVITIES:
                for first, second in combinations(POLICIES, 2):
                    values = [(lookup(cohort, second, s, seed)[metric],
                               lookup(cohort, first, s, seed)[metric]) for seed in seeds]
                    policy.append(dict(model='Model1', cohort=cohort, sensitivity=s, first_policy=first,
                        second_policy=second, metric=metric, **reuse(second, s),
                        **stats([z-a if a is not None and z is not None else None for z, a in values])))
            for p in POLICIES:
                for first, second in combinations(SENSITIVITIES, 2):
                    values = [(lookup(cohort, p, second, seed)[metric],
                               lookup(cohort, p, first, seed)[metric]) for seed in seeds]
                    sensitivity.append(dict(model='Model1', cohort=cohort, policy=p, first_sensitivity=first,
                        second_sensitivity=second, metric=metric, **reuse(p, second),
                        **(dict(first_source_sensitivity=source(p, first)) if deduplicate_static else {}),
                        **stats([z-a if a is not None and z is not None else None for z, a in values])))
    advantage = []
    for cohort in cohorts:
        for reference in POLICIES[1:]:
            for metric in METRICS:
                def gap(sensitivity, seed):
                    dynamic = lookup(cohort, 'toxicity', sensitivity, seed)[metric]
                    constant = lookup(cohort, reference, sensitivity, seed)[metric]
                    return dynamic-constant if dynamic is not None and constant is not None else None

                baseline = [gap('zero', seed) for seed in seeds]
                for setting in SENSITIVITIES:
                    current = [gap(setting, seed) for seed in seeds]
                    change = [a-z if a is not None and z is not None else None
                              for a, z in zip(current, baseline)]
                    for label, values in [('advantage', current), ('change_in_advantage', change)]:
                        advantage.append(dict(model='Model1', cohort=cohort, reference_policy=reference,
                            sensitivity=setting, metric=metric, contrast=label,
                            **reuse(reference, setting), **stats(values)))
    return [('paired_policy.csv', policy), ('paired_sensitivity.csv', sensitivity),
            ('paired_advantage.csv', advantage), ('summary.csv', summary)]


def _job(args):
    root, c, frozen, base, seed_count, job, hashes, execute = args
    root = Path(root)
    home = _cell_paths(root, job)
    params = parameters(c, base, frozen, job) | dict(results_root=str(home/'simulation'))
    if _producer_hashes() != hashes:
        raise ValueError('Producer drift before cell')
    if home.exists():
        done = json.loads((home/'complete.json').read_text())
        if (set(done) != {'contract', 'job', 'source_hashes', 'hashes'} or done['contract'] != CONTRACT
                or done['job'] != job or done['source_hashes'] != hashes or set(done['hashes']) != set(FILES)
                or any(sha(b._inside(home, name)) != digest for name, digest in done['hashes'].items())):
            raise ValueError('Cell completion identity/hash mismatch')
        return _validate_raw(home, params, job, seed_count, c['start_block'])
    if not execute:
        raise ValueError('Missing completed cell')
    home.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.'+home.name+'.inprogress-', dir=home.parent))
    try:
        native, draws, funnel = d.observe(params | dict(results_root=str(stage/'simulation')))
        b._write(stage/'effective_config.json', params)
        b._write(stage/'native.json',
                 {k: native[k].tolist() if hasattr(native[k], 'tolist') else native[k] for k in NATIVE})
        shutil.copyfile(native['accounting']['path'], stage/'ledger.json')
        receipt = json.loads(Path(native['rng_protocol']['receipt_path']).read_text())
        receipt['receipt_path'] = str(home/'rng_receipt.json')
        b._write(stage/'rng_receipt.json', receipt)
        b._write(stage/'draws.json', draws)
        b._write(stage/'funnel.json', funnel)
        result = _validate_raw(stage, params, job, seed_count, c['start_block'])
        if _producer_hashes() != hashes:
            raise ValueError('Producer drift during cell')
        b._write(stage/'complete.json', dict(contract=CONTRACT, job=job, source_hashes=hashes,
                                           hashes={name: sha(stage/name) for name in FILES}))
        _cell_paths(root, job)
        if home.exists():
            raise FileExistsError(home)
        stage.rename(home)
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def _initialize(root, c):
    frozen, base, seed_count, evidence = historical_inputs(ROOT/c['baseline'])
    hashes = _producer_hashes()
    stage = Path(tempfile.mkdtemp(prefix='.'+root.name+'.init-', dir=root.parent))
    try:
        for folder, mapping in [('historical', evidence['artifact_hashes']), ('source_snapshot', hashes)]:
            for rel, digest in mapping.items():
                dest = b._inside(stage, Path(folder)/rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(b._inside(ROOT, rel), dest)
                if sha(dest) != digest:
                    raise ValueError('Dependency drift during snapshot')
        b._write(stage/'manifest.json', dict(schema_version=1, contract=CONTRACT, design=c, frozen=frozen,
            historical=evidence, source_hashes=hashes, jobs=plan(c), base_parameters=base, seed_count=seed_count,
            git_head=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
            no_refit=True, historical_producer_equals_current=False))
        (stage/'design.yml').write_text(yaml.safe_dump(c, sort_keys=False))
        if _producer_hashes() != hashes or historical_inputs(ROOT/c['baseline'])[3] != evidence:
            raise ValueError('Dependency drift before publication')
        if root.exists():
            raise FileExistsError(root)
        stage.rename(root)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def _context(root, expected=None):
    manifest = json.loads(b._inside(root, 'manifest.json').read_text())
    c = manifest['design']
    validate_design(c)
    if expected is not None and b._json(expected) != b._json(c):
        raise ValueError('Expected design changed')
    for job in plan(c):
        _cell_paths(root, job)
    for name in ['replicas.csv', 'paired_policy.csv', 'paired_sensitivity.csv', 'paired_advantage.csv', 'summary.csv',
                 'arrival_funnel.csv', 'taker_flows.csv', 'maker_by_taker.csv',
                 'demand_diagnostics.csv', 'verification.json', 'verification.json.partial']:
        b._inside(root, name)
    if (manifest['schema_version'] != 1 or manifest['contract'] != CONTRACT
            or manifest['jobs'] != plan(c) or manifest['no_refit'] is not True
            or manifest['historical_producer_equals_current'] is not False
            or yaml.safe_load(b._inside(root, 'design.yml').read_text()) != c
            or manifest['source_hashes'] != _producer_hashes()):
        raise ValueError('Producer/design contract changed')
    for rel, digest in manifest['source_hashes'].items():
        if sha(b._inside(root, Path('source_snapshot')/rel)) != digest:
            raise ValueError('Producer snapshot changed')
    current = historical_inputs(ROOT/c['baseline'])
    copied = historical_inputs(b._inside(root, Path('historical')/c['baseline']))
    frozen, base, count, evidence = current
    if (copied != current or evidence != manifest['historical'] or frozen != manifest['frozen']
            or base != manifest['base_parameters'] or count != manifest['seed_count']):
        raise ValueError('Historical identity snapshot changed')
    return c, frozen, base, count, manifest['source_hashes']


def _collect(root, context, execute):
    c, frozen, base, count, hashes = context
    args = [(str(root), c, frozen, base, count, job, hashes, execute) for job in plan(c)]
    if c['workers'] == 1 or not execute:
        results = [_job(arg) for arg in args]
    else:
        with ProcessPoolExecutor(max_workers=c['workers'], mp_context=multiprocessing.get_context('spawn'),
                                 initializer=parallel._worker_init) as pool:
            results = list(pool.map(_job, args))
    rows, funnels, payers, makers, diagnostics = [], [], [], [], []
    receipts = []
    for result in results:
        new, funnel, payer, maker, receipt, diagnostic = result
        rows.extend(new)
        funnels.extend(funnel)
        payers.extend(payer)
        makers.extend(maker)
        receipts.append(receipt)
        diagnostics.extend(diagnostic)
    for seed in c['seeds']:
        selected = [r for job, r in zip(plan(c), receipts) if job['seed'] == seed]
        for receipt in selected[1:]:
            for domain in COUPLED:
                if receipt['domains'].get(domain) != selected[0]['domains'].get(domain):
                    raise ValueError('Shared exogenous domain mismatch: '+domain)
        static = [job for job in plan(c) if job['policy'] == 'static_1bps' and job['seed'] == seed]
        homes = [_cell_paths(root, job) for job in static]
        for name in ['native.json', 'ledger.json', 'draws.json', 'funnel.json']:
            if any((home/name).read_bytes() != (homes[0]/name).read_bytes() for home in homes[1:]):
                raise ValueError('Static 1bps trajectory invariance failed: '+name)
        static_receipts = [json.loads((home/'rng_receipt.json').read_text()) for home in homes]
        if any(r['domains'] != static_receipts[0]['domains'] for r in static_receipts[1:]):
            raise ValueError('Static 1bps RNG domain invariance failed')
    long = c['scope'] == LONG_SCOPE
    tables = [('replicas.csv', rows)] + contrast_tables(rows, c['seeds'], deduplicate_static=long) + [
        ('arrival_funnel.csv', funnels), ('taker_flows.csv', payers),
        ('maker_by_taker.csv', makers), ('demand_diagnostics.csv', diagnostics)]
    result = dict(contract=CONTRACT, scope=c['scope'], runs=len(args), replica_rows=len(rows),
        accounting_verified=True, source_and_controls_verified=True, no_refit=True,
        static_1bps_invariant=True, common_market_smart_arrivals_lp_counts_initial_draws=True,
        economic_pilot_run=c['scope'] == 'pilot_200_40_v1', long_campaign_run=long,
        cell_identity_axes=['model', 'policy', 'sensitivity', 'seed'], SD_ddof=1,
        independent_seeds=len(c['seeds']),
        static_1bps_invariance_evidence=(
            'retained_pilot_three_kappa_plus_single_zero_reference_per_long_seed' if long
            else 'three_kappa_trajectories_compared_within_seed'),
        uncertainty=('paired_seed_level_N3_SD_ddof1_MCSE_not_economic_closure' if long
                     else 'single_seed_pilot_SD_MCSE_null_not_economic_superiority'))
    return tables, result


def _matrix(root, c):
    expected = {_home(root, job)/'complete.json' for job in plan(c)}
    if set(root.glob('runs/*/*/*/seed*/complete.json')) != expected:
        raise ValueError('Incomplete/extra A06b matrix')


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


def preflight(c, output):
    validate_design(c)
    frozen, base, count, evidence = historical_inputs(ROOT/c['baseline'])
    if Path(output).exists():
        raise FileExistsError(output)
    jobs = plan(c)
    for job in jobs:
        parameters(c, base, frozen, job)
    return dict(scope='A06b_preflight_only_no_simulation', historical=evidence,
                jobs=jobs, source_hashes=_producer_hashes(), seed_count=count)


def _publish_record(path, value):
    """Atomically publish JSON from a private sibling, never overwrite a record.

    The deterministic public .partial path is not opened. Existing files and
    symlinks at the final target are rejected by atomic hard-link publication.
    """
    path = b._inside(path.parent, path.name)
    if path.exists():
        raise FileExistsError(path)
    stage = Path(tempfile.mkdtemp(prefix='.'+path.name+'.inprogress-', dir=path.parent))
    try:
        temporary = stage/path.name
        temporary.write_text(b._json(value))
        if json.loads(temporary.read_text()) != value:
            raise ValueError('Final record serialization mismatch')
        os.link(temporary, path)
    finally:
        shutil.rmtree(stage)


def run(c, output, resume=False):
    validate_design(c)
    if type(resume) is not bool:
        raise ValueError('resume must be Boolean')
    historical_inputs(ROOT/c['baseline'])
    root = Path(output).resolve()
    if root.exists() and not resume:
        raise FileExistsError(root)
    # A completed resume is a strictly read-only verification (not even a lock).
    if root.exists() and b._inside(root, 'verification.json').exists():
        return verify(root, c)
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
            j._publish_table(b._inside(root, name), rows)
        _publish_record(b._inside(root, 'verification.json'), result)
    return verify(root, c)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--resume', action='store_true')
    mode.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    c = yaml.safe_load(args.config.read_text())
    if args.validate_only:
        result = preflight(c, args.output)
    elif args.verify:
        validate_design(c)
        result = verify(args.output, c)
    else:
        result = run(c, args.output, args.resume)
    print(b._json(result))


if __name__ == '__main__':
    main()
