"""Common passive recorder and fail-closed scientific audit for revision runs.

No historical design guard is relaxed. The existing selective arrival observer,
indexed accounting audit and fee/RNG validators are reused. Values use token1
as numeraire; absolute reconciliation tolerance is 1e-7 token1 with rtol=1e-9.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np

from core.accounting_indexed import verify_accounting
from scripts.analysis import benchmark_fees as b
from scripts.analysis import close_fee_benchmarks as windows
from scripts.analysis import demand_mix as demand
from scripts.analysis import elastic_demand as elastic
from scripts.analysis import lp_composition as composition
from scripts.analysis.signal_diagnostics import extract_block_signal_and_lvr

NATIVE = list(dict.fromkeys(b.NATIVE_KEYS+[
    'total_smart_router_swaps', 'total_noise_trader_swaps', 'total_jit_trades_executed',
    'noise_arrival_rate_series', 'DEX_price', 'CEX_price']))
FILES = ('effective_config.json', 'native.json', 'ledger.json', 'rng_receipt.json', 'funnel.json', 'draws.json')
COHORTS = ('active', 'passive', 'seed', 'jit')


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def produce(path, params):
    """Save raw witnesses, never publish a completion marker."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any((path/name).exists() for name in FILES):
        raise FileExistsError('Raw evidence already exists')
    native, draws, funnel = demand.observe(params)
    b._write(path/'effective_config.json', _plain(params))
    b._write(path/'native.json', _plain({key: native[key] for key in NATIVE}))
    shutil.copyfile(native['accounting']['path'], path/'ledger.json')
    # Archive a self-locating copy, as the versioned JIT/elastic drivers do.
    # The original simulator receipt remains untouched under simulation/.
    # No domains, hashes, counts or effective exogenous fields are changed.
    receipt = _load(native['rng_protocol']['receipt_path'])
    receipt['receipt_path'] = str(path.resolve()/'rng_receipt.json')
    b._write(path/'rng_receipt.json', receipt)
    b._write(path/'draws.json', _plain(draws))
    b._write(path/'funnel.json', _plain(funnel))


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key: '+key)
        result[key] = value
    return result


def _load(path):
    def nonfinite(value):
        raise ValueError('Non-finite JSON number: '+value)
    return json.loads(Path(path).read_text(), object_pairs_hook=_unique, parse_constant=nonfinite)


def _native(native, n):
    if set(native) != set(NATIVE):
        raise ValueError('Native field coverage mismatch')
    for key in NATIVE:
        value = native[key]
        if key.startswith('total_'):
            if type(value) is not int or value < 0:
                raise ValueError('Invalid native execution total')
        elif (not isinstance(value, list) or len(value) != n
              or any(type(v) not in [int, float] or not math.isfinite(v) for v in value)):
            raise ValueError('Invalid native series: '+key)
    for key in ['smart_router_cex_exec_count', 'smart_router_dex_exec_count']:
        if any(type(v) is not int or v < 0 for v in native[key]):
            raise ValueError('Invalid native execution counter')
    if any(value <= 0 for key in ['DEX_price', 'CEX_price'] for value in native[key]):
        raise ValueError('Invalid retained price series')


def _snapshot_checks(ledger, native, params):
    snap = {(r['block'], r['cohort']): r for r in ledger['snapshots']}
    for t in range(params['T']):
        for cohort, key in [('active', 'lp_pnl_active'), ('passive', 'lp_pnl_passive'),
                            ('jit', 'jiter_pnl_series')]:
            windows._close(native[key][t], snap[t, cohort]['H_y'])
        windows._close(native['lp_pnl_total'][t], sum(snap[t, c]['H_y'] for c in ['active', 'passive']))
        windows._close(native['lp_fee_value_total_series'][t],
                       sum(snap[t, c]['fee_mtm_y'] for c in ['active', 'passive']))
        windows._close(native['jiter_flash_fee_paid_series'][t], snap[t, 'jit']['flash_cost_y'])
        before, after = snap[t-1, 'jit']['wealth_y'], snap[t, 'jit']['wealth_y']
        if after < before and not math.isclose(after, before, abs_tol=1e-7, rel_tol=1e-9):
            raise ValueError('Non-atomic JIT loss')
    mints = sum(r['cohort'] == 'jit' and r['kind'] == 'mint' for r in ledger['activity'])
    burns = sum(r['cohort'] == 'jit' and r['kind'] == 'burn' for r in ledger['activity'])
    if mints != burns or burns != native['total_jit_trades_executed']:
        raise ValueError('Unclosed JIT round trip/native count mismatch')
    if not (params['p_jit'] > 0 and params['N_jit'] > 0) and (mints or ledger['financing']):
        raise ValueError('JIT activity when disabled')


def _native_check_linear(job, ledger, native, start_block):
    """Linear O(T) equivalent of audit_accounting._native_check after verify_accounting.

    Reuses the already-validated ledger snapshots without invoking legacy quadratic
    core.accounting.verify_accounting via replica_rows/summarize_window, while
    enforcing the exact same tolerances (abs_tol=1e-7, rel_tol=1e-9) and identities.
    """
    if ledger['seed'] != job['seed']:
        raise ValueError('Ledger seed identity mismatch')
    n = ledger['completed_blocks']
    snap = {(r['block'], r['cohort']): r for r in ledger['snapshots']}

    def delta(cohort, field, a, z):
        if cohort == 'ordinary':
            return sum(snap[z - 1, c][field] - snap[a - 1, c][field] for c in ('active', 'passive'))
        return snap[z - 1, cohort][field] - snap[a - 1, cohort][field]

    keys = {'active': 'lp_pnl_active', 'passive': 'lp_pnl_passive',
            'ordinary': 'lp_pnl_total', 'jit': 'jiter_pnl_series'}
    for a in (0, start_block):
        for cohort, key in keys.items():
            values = native[key]
            expected = values[-1] - (values[a - 1] if a else 0.)
            if not math.isclose(delta(cohort, 'H_y', a, n), expected, abs_tol=1e-7, rel_tol=1e-9):
                raise ValueError('Native/ledger hedged PnL mismatch')
    if not math.isclose(delta('ordinary', 'fee_mtm_y', 0, n), native['lp_fee_value_total_series'][-1],
                        abs_tol=1e-7, rel_tol=1e-9):
        raise ValueError('Native ordinary fee mismatch')
    if not math.isclose(delta('jit', 'flash_cost_y', 0, n), native['jiter_flash_fee_paid_series'][-1],
                        abs_tol=1e-7, rel_tol=1e-9):
        raise ValueError('Native JIT cost mismatch')


def validate(path, params, job, seed_count, start_block):
    """Read-only scientific audit of a complete raw cell, before COMPLETE."""
    path = Path(path).resolve()
    raw = {name: _load(b._inside(path, name)) for name in FILES}
    if b._json(raw['effective_config.json']) != b._json(_plain(params)):
        raise ValueError('Effective configuration mismatch')
    n = params['T']
    if type(start_block) is not int or not 1 <= start_block < n:
        raise ValueError('Invalid analysis window')
    ledger, native = raw['ledger.json'], raw['native.json']
    receipt, funnel, draws = raw['rng_receipt.json'], raw['funnel.json'], raw['draws.json']
    _native(native, n)
    verify_accounting(ledger)
    b._check_population(ledger, params, seed_count)
    if (ledger['seed'] != job['seed'] or ledger['completed_blocks'] != n
            or ledger['block_time'] != params['block_time']):
        raise ValueError('Ledger cell/horizon identity mismatch')
    _native_check_linear(job, ledger, native, start_block)
    _snapshot_checks(ledger, native, params)
    b.check_fee_schedule(native, ledger['swaps'], start_block, n,
                         params['f0'] if params['fee_mode'] == 'static' else None)
    if params['noise_fee_kappa'] > 0:
        rates = elastic.check_demand(funnel, draws, native, params)
        elastic._check_receipt(receipt, params, seed_count, rates)
    else:
        demand.check_funnel(funnel, draws, native, params)
        rates = [params['noise_trades_per_second']]*n
        if native['noise_arrival_rate_series'] != rates:
            raise ValueError('Noise rate does not match configured constant intensity')
        b._check_receipt(receipt, params, seed_count)
    if receipt.get('receipt_path') != str(Path(params['results_root']).parent/'rng_receipt.json'):
        raise ValueError('Receipt final location mismatch')
    initial = composition.initial_conditions(ledger, params, seed_count, job)
    intervals = [('lifetime_final', 0, n), ('analysis_window', start_block, n)]
    if n-start_block >= 4:
        boundaries = [start_block+i*(n-start_block)//4 for i in range(5)]
        intervals.extend(('temporal_band', a, z) for a, z in zip(boundaries, boundaries[1:]))
    rows, payers, makers, diagnostics = [], [], [], []
    for estimator, a, z in intervals:
        tag = job | dict(estimator=estimator, start_block=a, end_block_exclusive=z)
        paid = [r for r in ledger['paid'] if a <= r['block'] < z]
        transfers = [r for r in ledger['transfers'] if a <= r['block'] < z]
        for row in windows.window_rows(ledger, native, [(a, z)], job['model'], job['policy'], job['seed']):
            windows._close(row['H_y'], row['fee_flow_y']-row['lvr_flow_residual_y']-row['flash_cost_y'])
            for metric in ['H_y', 'fee_flow_y', 'lvr_flow_residual_y', 'flash_cost_y']:
                row[metric+'_per_capita'] = row[metric]/row['agents'] if row['agents'] else None
                capital = row['capital_initial_y']
                row[metric+'_per_initial_capital'] = row[metric]/capital if capital > 0 else None
            rows.append(row | tag)
        for taker in ['smart', 'noise', 'arb']:
            events = [r for r in paid if r['taker'] == taker]
            values = {key: sum(r[key] for r in events) for key in
                      ['fees0', 'fees1', 'fee_flow_y', 'gross_input_value_y', 'pool_swaps']}
            payers.append(tag | dict(taker=taker, **values))
            for cohort in COHORTS:
                selected = [r for r in transfers if r['taker'] == taker and r['cohort'] == cohort]
                amounts = {key: sum(r[key] for r in selected) for key in ['fees0', 'fees1', 'fee_flow_y']}
                makers.append(tag | dict(taker=taker, cohort=cohort,
                    fee_share_within_payer=amounts['fee_flow_y']/values['fee_flow_y'] if values['fee_flow_y'] else None,
                    **amounts))
        expected = sum(rates[a:z])*params['block_time']
        observed = sum(r['noise_arrivals'] for r in funnel[a:z])
        executed = sum(r['noise_dex_exec'] for r in funnel[a:z])
        diagnostics.append(tag | dict(kappa=params['noise_fee_kappa'], expected_noise_arrivals=expected,
            observed_noise_arrivals=observed, noise_dex_execs=executed,
            observed_to_expected_noise=observed/expected if expected else None,
            noise_dex_share=executed/observed if observed else None,
            rate_min=min(rates[a:z]), rate_max=max(rates[a:z])))
    signal = extract_block_signal_and_lvr(native, ledger, start_block, n)
    return dict(rows=rows, payers=payers, makers=makers, diagnostics=diagnostics,
                initial=[initial], signal=signal, receipt=receipt)
