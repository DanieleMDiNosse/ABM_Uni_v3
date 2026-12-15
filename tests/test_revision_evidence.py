"""Bounded real-simulator contracts for the common revision evidence API."""
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from core.utils import load_simulation_parameters
from scripts.analysis import benchmark_fees as b


def api():
    return importlib.import_module('scripts.analysis.revision_evidence')


def parameters(path, **overrides):
    _, base = load_simulation_parameters(
        b.ROOT/'configs/scenarios/jedc_revision_A04_accounting_pilot.yml', b.simulate)
    return b._run_params(base, dict(blocks=6, start_block=1), 'Model1', 1501,
                         b.static_overrides(1)) | dict(
        results_root=str(path/'simulation'), record_keys=api().NATIVE,
        cex_heston_substeps=1, smart_trades_per_second=.16,
        noise_trades_per_second=.16, noise_fee_kappa=0., external_impact_scale=1.) | overrides


def job(params):
    return dict(model='Model0' if params['passive_lp_share'] == 1 else 'Model1',
                policy='static_1bps', seed=params['seed'])


def test_api_contract():
    a = api()
    assert a.NATIVE == b.NATIVE_KEYS + ['total_smart_router_swaps', 'total_noise_trader_swaps',
        'total_jit_trades_executed', 'noise_arrival_rate_series', 'DEX_price', 'CEX_price']
    assert len(a.NATIVE) == len(set(a.NATIVE))
    assert a.FILES == ('effective_config.json','native.json','ledger.json',
                       'rng_receipt.json','funnel.json','draws.json')


@pytest.mark.parametrize('overrides', [dict(passive_lp_share=1., T=3),
    dict(passive_lp_share=.5), dict(passive_lp_share=.2),
    dict(p_jit=1., N_jit=1), dict(noise_fee_kappa=2.),
    dict(noise_trades_per_second=.08, smart_trades_per_second=.24),
    dict(noise_trades_per_second=.24, smart_trades_per_second=.08),
    dict(external_impact_scale=0., T=8), dict(passive_lp_share=0.)])
def test_real_record_validate_and_read_only(tmp_path, overrides):
    a = api()
    p = parameters(tmp_path, **overrides)
    a.produce(tmp_path, p)
    before = {f: (tmp_path/f).read_bytes() for f in a.FILES}
    # The current simulator bootstraps 20 seed LPs, independently of N_LP.
    result = a.validate(tmp_path, p, job(p), 20, 1)
    assert before == {f: (tmp_path/f).read_bytes() for f in a.FILES}
    assert set(result) == {'rows','payers','makers','diagnostics','initial','signal','receipt'}
    json.dumps(result, allow_nan=False)
    assert not (tmp_path/'complete.json').exists()
    assert result['receipt']['receipt_path'] == str(tmp_path/'rng_receipt.json')
    assert len(result['signal']) == p['T']-1
    assert len(result['rows']) == (36 if p['T']-1 >= 4 else 12)
    assert len(result['initial']) == 1
    assert result['initial'][0]['active_agents']+result['initial'][0]['passive_agents'] == p['N_LP']
    for r in result['rows']:
        assert r['H_y'] == pytest.approx(r['fee_flow_y']-r['lvr_flow_residual_y']-r['flash_cost_y'], abs=1e-7)
        if r['agents'] == 0:
            assert r['H_y_per_capita'] is None
    for r in result['diagnostics']:
        assert r['expected_noise_arrivals'] == pytest.approx(
            sum(json.loads(before['native.json'])['noise_arrival_rate_series'][r['start_block']:r['end_block_exclusive']])*p['block_time'])


@pytest.fixture
def evidence(tmp_path):
    a = api()
    p = parameters(tmp_path)
    a.produce(tmp_path,p)
    return a,tmp_path,p


@pytest.mark.parametrize('corruption', ['count', 'price', 'receipt', 'ledger', 'config',
                                      'missing', 'draw', 'duplicate', 'nan', 'jit_count'])
def test_fail_closed_corruption(evidence, corruption):
    a,path,p = evidence
    filename = {'receipt':'rng_receipt.json','ledger':'ledger.json','config':'effective_config.json',
                'draw':'draws.json'}.get(corruption,'native.json')
    f = path/filename
    data = json.loads(f.read_text())
    if corruption == 'count':
        data['smart_router_dex_exec_count'][0] = -1
    elif corruption == 'price':
        data['DEX_price'][0] = 0.
    elif corruption == 'receipt':
        data['receipt_path'] = '/wrong/rng_receipt.json'
    elif corruption == 'ledger':
        data['snapshots'][0]['wealth_y'] += 1.
    elif corruption == 'config':
        data['seed'] += 1
    elif corruption == 'missing':
        del data['CEX_price']
    elif corruption == 'draw':
        data[0]['value'] = -1
    elif corruption == 'jit_count':
        data['total_jit_trades_executed'] += 1
    elif corruption == 'nan':
        data['DEX_price'][0] = float('nan')
    if corruption == 'duplicate':
        f.write_text(f.read_text().rstrip()[:-1]+',"DEX_price": [1,1,1,1,1,1]}')
    else:
        f.write_text(json.dumps(data))
    with pytest.raises((ValueError, AssertionError)):
        a.validate(path,p,job(p),20,1)


def test_observer_economic_and_rng_passivity(tmp_path):
    a = api()
    p = parameters(tmp_path/'observed', T=3, p_jit=1., N_jit=1)
    normal = b.simulate(**(p | dict(results_root=str(tmp_path/'normal'/'simulation'))))
    a.produce(tmp_path/'observed',p)
    observed = json.loads((tmp_path/'observed'/'native.json').read_text())
    for k in a.NATIVE:
        np.testing.assert_array_equal(normal[k], observed[k])
    for name, source in [('ledger.json',normal['accounting']['path']),
                         ('rng_receipt.json',normal['rng_protocol']['receipt_path'])]:
        left = json.loads(Path(source).read_text())
        right = json.loads((tmp_path/'observed'/name).read_text())
        left.pop('receipt_path',None)
        right.pop('receipt_path',None)
        assert left == right


def test_validate_never_invokes_legacy_quadratic_verify_accounting(tmp_path, monkeypatch):
    import core.accounting as legacy_accounting

    a = api()
    p = parameters(tmp_path, T=6, p_jit=1., N_jit=1)
    a.produce(tmp_path, p)

    def forbidden(*args, **kwargs):
        raise AssertionError('Legacy quadratic core.accounting.verify_accounting must not run in revision_evidence')

    monkeypatch.setattr(legacy_accounting, 'verify_accounting', forbidden)
    result = a.validate(tmp_path, p, job(p), 20, 1)
    assert result['rows']


@pytest.mark.parametrize('mutation', [
    'none', 'seed', 'active_lifetime', 'passive_window', 'ordinary_lifetime',
    'jit_window', 'ordinary_fee_mtm', 'jit_flash',
])
def test_linear_native_check_matches_legacy_native_check(tmp_path, mutation):
    from copy import deepcopy

    a = api()
    p = parameters(tmp_path, T=6, p_jit=1., N_jit=1)
    a.produce(tmp_path, p)
    ledger = json.loads((tmp_path/'ledger.json').read_text())
    native = json.loads((tmp_path/'native.json').read_text())
    j = job(p)
    l_mut, n_mut = deepcopy(ledger), deepcopy(native)
    if mutation == 'seed':
        j = j | {'seed': j['seed'] + 1}
    elif mutation == 'active_lifetime':
        n_mut['lp_pnl_active'][-1] += 1e-3
    elif mutation == 'passive_window':
        n_mut['lp_pnl_passive'][0] += 1e-3
    elif mutation == 'ordinary_lifetime':
        n_mut['lp_pnl_total'][-1] += 1e-3
    elif mutation == 'jit_window':
        n_mut['jiter_pnl_series'][0] += 1e-3
    elif mutation == 'ordinary_fee_mtm':
        n_mut['lp_fee_value_total_series'][-1] += 1e-3
    elif mutation == 'jit_flash':
        n_mut['jiter_flash_fee_paid_series'][-1] += 1e-3

    if mutation == 'none':
        b._native_check(j, l_mut, n_mut, 1)
        a._native_check_linear(j, l_mut, n_mut, 1)
    else:
        with pytest.raises(ValueError) as legacy_err:
            b._native_check(j, l_mut, n_mut, 1)
        with pytest.raises(ValueError) as linear_err:
            a._native_check_linear(j, l_mut, n_mut, 1)
        assert str(linear_err.value) == str(legacy_err.value)
