"""Real-simulator checks of A06b rate semantics and passive observation."""
import json
import math
import random
from pathlib import Path

import numpy as np
import pytest

from scripts.analysis import demand_mix as d
from scripts.run import load_simulation_parameters, simulate


def parameters(root, **changes):
    _, params = load_simulation_parameters(Path('configs/scenarios/jedc_jit_atomic_smoke_v1.yml'), simulate)
    return params | dict(T=4, skip_step=1, light_mode=False, record_keys=None,
                         p_jit=0., N_jit=0, seed=1109, results_root=str(root),
                         smart_trades_per_second=.3, noise_trades_per_second=.8) | changes


def economic_identity(out):
    keys = d.NATIVE + ['DEX_price', 'CEX_price']
    return {k: np.asarray(out[k]).tolist() for k in keys}


def receipt(out):
    return json.loads(Path(out['rng_protocol']['receipt_path']).read_text())


@pytest.mark.parametrize('fee', [.00005, .0001, .001])
@pytest.mark.parametrize('protocol', ['legacy', 'indexed_v1'])
def test_applied_rate_matches_fee_and_original_poisson_draws(tmp_path, fee, protocol):
    kappa = math.log(2)/9
    params = parameters(tmp_path/'run', fee_mode='static', f0=fee, f_min=fee, f_max=fee,
                        noise_fee_kappa=kappa, rng_protocol=protocol)
    native, draws, funnel = d.observe(params)
    expected = .8*math.exp(-kappa*(10000*fee-1))
    assert native['noise_arrival_rate_series'] == pytest.approx([expected]*4, rel=1e-14)
    selected = [x for x in draws if x['domain'] == 'noise_arrivals']
    assert len(selected) == 20
    assert [x['mean'] for x in selected] == pytest.approx([expected]*20, rel=1e-14)
    assert sum(x['value'] for x in selected) == sum(x['noise_arrivals'] for x in funnel)
    assert all(x['noise_cex_exec'] == 0 for x in funnel)


@pytest.mark.parametrize('protocol', ['legacy', 'indexed_v1'])
def test_explicit_zero_preserves_default_outputs_ledger_and_rng(tmp_path, protocol):
    common = dict(rng_protocol=protocol, f0=.001, f_min=.001, f_max=.001)
    random.seed(71)
    np.random.seed(71)
    a = simulate(**parameters(tmp_path/'omitted', **common))
    random.seed(71)
    np.random.seed(71)
    z = simulate(**parameters(tmp_path/'zero', noise_fee_kappa=0., **common))
    assert economic_identity(a) == economic_identity(z)
    assert json.loads(Path(a['accounting']['path']).read_text()) == json.loads(
        Path(z['accounting']['path']).read_text())
    if protocol == 'indexed_v1':
        ra, rz = receipt(a), receipt(z)
        ra.pop('receipt_path')
        rz.pop('receipt_path')
        assert ra == rz


@pytest.mark.parametrize('kappa', [math.log(2)/9, math.log(10)/9])
def test_one_bps_is_exact_invariance_control(tmp_path, kappa):
    common = dict(fee_mode='static', f0=.0001, f_min=.0001, f_max=.0001)
    a, ad, af = d.observe(parameters(tmp_path/'zero', noise_fee_kappa=0., **common))
    z, zd, zf = d.observe(parameters(tmp_path/'positive', noise_fee_kappa=kappa, **common))
    assert economic_identity(a) == economic_identity(z)
    assert ad == zd and af == zf
    assert receipt(a)['domains'] == receipt(z)['domains']
    assert a['noise_arrival_rate_series'] == z['noise_arrival_rate_series'] == [.8]*4


def test_dynamic_rate_uses_current_committed_fee_before_intake(tmp_path):
    kappa = math.log(2)/9
    params = parameters(tmp_path/'dynamic', noise_fee_kappa=kappa, fee_mode='toxicity',
                        f0=.0001, f_min=.00001, f_max=.01)
    out, draws, _ = d.observe(params)
    for t, fee in enumerate(out['fee_series']):
        expected = .8*math.exp(-kappa*(10000*fee-1))
        assert out['noise_arrival_rate_series'][t] == pytest.approx(expected, rel=1e-14)
        assert all(x['mean'] == pytest.approx(expected, rel=1e-14) for x in draws
                   if x['domain'] == 'noise_arrivals' and x['block'] == t)
    assert any(f != params['f0'] for f in out['fee_series'])


def test_observer_does_not_change_elastic_native_ledger_or_rng(tmp_path):
    params = parameters(tmp_path/'direct', noise_fee_kappa=math.log(2)/9)
    direct = simulate(**params)
    observed, _, _ = d.observe(params | dict(results_root=str(tmp_path/'observed')))
    assert economic_identity(direct) == economic_identity(observed)
    assert direct['noise_arrival_rate_series'] == observed['noise_arrival_rate_series']
    assert receipt(direct)['domains'] == receipt(observed)['domains']
    assert json.loads(Path(direct['accounting']['path']).read_text()) == json.loads(
        Path(observed['accounting']['path']).read_text())


def test_directional_fee_mode_requires_positive_kappa_and_applies_directional_rates(tmp_path):
    with pytest.raises(ValueError, match='noise_fee_kappa > 0'):
        simulate(**parameters(tmp_path/'invalid', noise_fee_kappa=0.0, fee_mode='linear_asymmetric'))
    assert not (tmp_path/'invalid').exists()

    from core.noise_demand import directional_noise_arrival_rates
    kappa = math.log(2)/9
    out = simulate(**parameters(
        tmp_path/'directional',
        noise_fee_kappa=kappa,
        fee_mode='linear_asymmetric',
        f0=0.0013,
        f_min=0.00001,
        f_max=0.05,
        fee_step_bps_min=0.0,
        fee_step_bps_max=500.0,
    ))
    for t in range(4):
        r_xy, r_yx, total, _ = directional_noise_arrival_rates(
            .8, out['fee_x_to_y_series'][t], out['fee_y_to_x_series'][t], kappa
        )
        assert out['noise_x_to_y_arrival_rate_series'][t] == pytest.approx(r_xy, rel=1e-14)
        assert out['noise_y_to_x_arrival_rate_series'][t] == pytest.approx(r_yx, rel=1e-14)
        assert out['noise_arrival_rate_series'][t] == pytest.approx(total, rel=1e-14)
    meta = receipt(out)
    assert meta['effective_exogenous_spec']['noise_demand']['model'] == 'exponential_committed_directional_fee_1bps_v1'
    assert not {'noise_arrivals', 'noise_side', 'noise_notional'} & set(meta['shared_exogenous_domains'])


@pytest.mark.parametrize('kappa', [True, -.1, float('nan'), float('inf')])
def test_invalid_kappa_fails_before_output_creation(tmp_path, kappa):
    with pytest.raises(ValueError, match='kappa'):
        simulate(**parameters(tmp_path/'invalid', noise_fee_kappa=kappa))
    assert not (tmp_path/'invalid').exists()


def test_positive_kappa_receipt_does_not_certify_noise_as_shared_exogenous(tmp_path):
    out = simulate(**parameters(tmp_path/'elastic', noise_fee_kappa=.1))
    metadata = receipt(out)
    assert not {'noise_arrivals', 'noise_side', 'noise_notional'} & set(metadata['shared_exogenous_domains'])
    assert metadata['effective_exogenous_spec']['noise_demand']['kappa'] == .1


def test_new_keyword_does_not_shift_existing_positional_parameters():
    import inspect

    names = list(inspect.signature(simulate).parameters)
    assert names[-4:] == ['log_flush_every', 'noise_fee_kappa', 'external_impact_scale', 'noise_demand_mode']


def test_historical_bridge_explicitly_migrates_only_neutral_defaults():
    from scripts.analysis import jit_counterfactuals as j

    _, base, _, evidence = j.historical_inputs(j.ROOT/j.BASELINE)
    assert base['noise_fee_kappa'] == 0.
    assert base['noise_demand_mode'] == 'fee_only'
    assert evidence['parameter_migration'] == {
        'noise_fee_kappa': 0.,
        'external_impact_scale': 1.,
        'noise_demand_mode': 'fee_only',
    }
    assert evidence['historical_producer_equals_current'] is False


def test_all_in_cex_noise_demand_mode_integration_and_validation(tmp_path):
    from core.noise_demand import all_in_cex_noise_arrival_rates

    kappa = math.log(2.0) / 9.0
    sim_params = parameters(
        tmp_path / 'all_in_cex',
        T=6,
        fee_mode='linear_asymmetric',
        f0=0.0013,
        f_min=1e-5,
        f_max=0.05,
        noise_fee_kappa=kappa,
        noise_demand_mode='all_in_cex',
        noise_trades_per_second=0.4,
    )
    out = simulate(**sim_params)
    dex = out['DEX_price']
    cex = out['CEX_price']
    f_xy = out['fee_x_to_y_series']
    f_yx = out['fee_y_to_x_series']
    for t in range(1, 6):
        exp_xy, exp_yx, exp_tot, _ = all_in_cex_noise_arrival_rates(
            0.4, f_xy[t], f_yx[t], kappa, dex_price=dex[t - 1], oracle_price=cex[t - 1]
        )
        assert out['noise_x_to_y_arrival_rate_series'][t] == pytest.approx(exp_xy, rel=1e-12)
        assert out['noise_y_to_x_arrival_rate_series'][t] == pytest.approx(exp_yx, rel=1e-12)
        assert out['noise_arrival_rate_series'][t] == pytest.approx(exp_tot, rel=1e-12)
    meta = json.loads(Path(out['rng_protocol']['receipt_path']).read_text())
    assert meta['effective_exogenous_spec']['noise_demand']['model'] == 'exponential_committed_all_in_cex_1bps_v1'

    with pytest.raises(ValueError, match='noise_demand_mode'):
        simulate(**parameters(tmp_path / 'bad_mode', noise_demand_mode='invalid_mode'))
