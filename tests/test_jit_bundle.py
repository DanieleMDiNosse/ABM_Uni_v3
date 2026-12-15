"""Inventory-aware JIT decisions against independent raw-pool round trips."""
import numpy as np
import pytest

from core.agents import Position
from core.uniswapv3_pool import V3Pool
from core.utils import minted_amounts_at_S


def parameters(side='Y_to_X', **overrides):
    g = 1.01
    return dict(side=side, amount_in=100., fee_rate=.003, cex_price=1.02**2,
                flash_rate=.0001, sqrt_price=1.02, lower_sqrt=1., upper_sqrt=g**10,
                existing_liquidity=10000.) | overrides


def raw_round_trip(liquidity, params):
    """Independent oracle: execute a real pool swap and value withdrawn tokens."""
    pool = V3Pool(g=1.01, base_s=1., tick=0, S=params['sqrt_price'],
                  f=params['fee_rate'], tick_spacing=10)
    pool.add_liquidity_range(-20, 30, params['existing_liquidity'])
    pool.add_liquidity_range(0, 10, liquidity)
    x, y = minted_amounts_at_S(liquidity, params['lower_sqrt'], params['upper_sqrt'], pool.S)
    pos = Position(owner=1, lower=0, upper=10, L=liquidity, sa=params['lower_sqrt'],
                   sb=params['upper_sqrt'], amt0_init=x, amt1_init=y)
    fees = [0., 0.]

    def receive(token, fee, tick, total):
        if 0 <= tick < 10:
            fees[token == 'y'] += fee * liquidity / total

    swap = pool.swap_y_to_x if params['side'] == 'Y_to_X' else pool.swap_x_to_y
    swap(params['amount_in'], receive)
    after_x, after_y = pos.current_amounts(pool.S)
    inventory = (after_x-x)*params['cex_price'] + after_y-y
    fee = fees[0]*params['cex_price']+fees[1]
    cost = (x*params['cex_price']+y)*params['flash_rate']
    return inventory, fee, cost, inventory+fee-cost


@pytest.mark.parametrize('side', ['X_to_Y', 'Y_to_X'])
@pytest.mark.parametrize('amount', [10., 5000.])
def test_inventory_quote_matches_actual_pool_round_trip(side, amount):
    from core.jit import evaluate_jit_liquidity
    p = parameters(side, amount_in=amount)
    actual = evaluate_jit_liquidity(2000., **p)
    inventory, fee, cost, profit = raw_round_trip(2000., p)
    assert actual.inventory_y == pytest.approx(inventory, abs=1e-10)
    assert actual.fees_y == pytest.approx(fee, abs=1e-10)
    assert actual.flash_cost_y == pytest.approx(cost, abs=1e-10)
    assert actual.profit_y == pytest.approx(profit, abs=1e-10)


@pytest.mark.parametrize('side,mark', [('Y_to_X', 4.), ('X_to_Y', .1)])
def test_fee_positive_but_inventory_loss_rejects_bundle(side, mark):
    from core.jit import choose_jit_liquidity, evaluate_jit_liquidity
    p = parameters(side, cex_price=mark, flash_rate=.00001)
    candidate = evaluate_jit_liquidity(1000., **p)
    assert candidate.fees_y > candidate.flash_cost_y
    assert candidate.profit_y < 0
    chosen = choose_jit_liquidity(max_liquidity=90000., **p)
    assert chosen.liquidity == 0 and chosen.profit_y == 0


@pytest.mark.parametrize('side,mark,amount', [
    ('Y_to_X', .9, 100.), ('X_to_Y', 1.2, 100.),
    ('Y_to_X', 1.02**2, 4000.), ('X_to_Y', 1.02**2, 4000.),
])
def test_chosen_size_dominates_independent_dense_pool_grid(side, mark, amount):
    from core.jit import choose_jit_liquidity
    p = parameters(side, cex_price=mark, amount_in=amount)
    chosen = choose_jit_liquidity(max_liquidity=90000., **p)
    grid_best = max(raw_round_trip(float(liquidity), p)[-1]
                    for liquidity in np.linspace(0., 90000., 1001))
    assert 0 <= chosen.liquidity <= 90000.
    assert chosen.profit_y >= grid_best-1e-7
    assert chosen.profit_y == pytest.approx(raw_round_trip(chosen.liquidity, p)[-1], abs=1e-8)


def test_zero_cap_and_cost_are_explicit_and_no_randomness_is_used():
    from core.jit import choose_jit_liquidity
    before = np.random.get_state()
    zero = choose_jit_liquidity(max_liquidity=0., **parameters())
    no_cost = choose_jit_liquidity(max_liquidity=90000., **parameters(cex_price=.5, flash_rate=0.))
    assert zero.liquidity == zero.profit_y == 0
    assert no_cost.liquidity > 0
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


@pytest.mark.parametrize('key,value', [
    ('amount_in', float('nan')), ('cex_price', float('inf')), ('fee_rate', 1.),
    ('flash_rate', -1.), ('existing_liquidity', 0.), ('sqrt_price', .5),
    ('amount_in', True), ('max_liquidity', -1.),
])
def test_invalid_economic_domains_fail_before_optimization(key, value):
    from core.jit import choose_jit_liquidity
    p = parameters() | dict(max_liquidity=90000.) | {key: value}
    with pytest.raises(ValueError):
        choose_jit_liquidity(**p)


def run_bundle_fixture(tmp_path, **overrides):
    from pathlib import Path

    from core.utils import load_simulation_parameters
    from scripts.run import simulate
    _, p = load_simulation_parameters(Path('configs/scenarios/jedc_revision_A04_accounting_pilot.yml'), simulate)
    p.update(T=6, cex_heston_substeps=4, rng_protocol='indexed_v1', rng_trace=False,
             results_root=str(tmp_path), record_keys=None, light_mode=False,
             accounting_trace=True, p_jit=1., N_jit=1, jit_flash_loan_fee=.0001)
    p.update(overrides)
    return simulate(**p)


def compare_bundle_outcomes(first, second):
    import json
    from pathlib import Path
    keys = ['lp_pnl_active', 'lp_pnl_passive', 'lp_pnl_total', 'jiter_pnl_series',
            'jiter_wallet_series', 'jiter_wealth_series', 'fee_series',
            'smart_router_cex_exec_count', 'smart_router_dex_exec_count',
            'total_jit_trades_executed', 'total_noise_trader_swaps',
            'total_smart_router_swaps', 'jiter_flash_fee_paid_series']
    for key in keys:
        np.testing.assert_equal(first[key], second[key], err_msg=key)
    for key, field in [('accounting', 'path'), ('rng_protocol', 'receipt_path')]:
        if key not in first:
            assert key not in second
            continue
        if field not in first[key]:
            assert first[key] == second[key]
            continue
        a = json.loads(Path(first[key][field]).read_text())
        b = json.loads(Path(second[key][field]).read_text())
        if key == 'rng_protocol':
            assert a.pop('receipt_path') == str(Path(first[key][field]))
            assert b.pop('receipt_path') == str(Path(second[key][field]))
        assert a == b


@pytest.mark.parametrize('failure', ['swap_noop', 'unprofitable_close'])
@pytest.mark.parametrize('protocol', ['legacy', 'indexed_v1'])
@pytest.mark.parametrize('recording', [False, True])
def test_aborted_real_bundle_is_exactly_target_execution_without_jit(
        tmp_path, monkeypatch, failure, protocol, recording):
    import scripts.run as runner
    from core.jit import JITQuote
    zero = JITQuote(0., 0., 0., 0., 0.)
    monkeypatch.setattr(runner, 'choose_jit_liquidity', lambda **_: zero)
    cost = 100. if failure == 'unprofitable_close' else .0001
    options = dict(jit_flash_loan_fee=cost, rng_protocol=protocol, accounting_trace=recording)
    baseline = run_bundle_fixture(tmp_path/'baseline', **options)
    flags = dict(armed=False, attempts=0, blocked=0)

    def force_candidate(**params):
        flags['armed'] = True
        flags['attempts'] += 1
        return JITQuote(params['max_liquidity']*.1, 0., 1., 0., 1.)

    monkeypatch.setattr(runner, 'choose_jit_liquidity', force_candidate)
    if failure == 'swap_noop':
        for name in ['swap_x_to_y', 'swap_y_to_x']:
            original = getattr(V3Pool, name)

            def fail_once(pool, amount, fee_cb=None, original=original):
                if flags['armed']:
                    flags['armed'] = False
                    flags['blocked'] += 1
                    return 0., 0., 0.
                return original(pool, amount, fee_cb)

            monkeypatch.setattr(V3Pool, name, fail_once)
    actual = run_bundle_fixture(tmp_path/'actual', **options)
    assert flags['attempts'] > 0
    if failure == 'swap_noop':
        assert flags['blocked'] == flags['attempts']
    compare_bundle_outcomes(baseline, actual)


@pytest.mark.parametrize('stage', ['mint', 'swap', 'burn'])
def test_mutating_bundle_exception_restores_objects_and_propagates(tmp_path, monkeypatch, stage):
    import pickle

    import scripts.run as runner
    from core.jit import AtomicJITCheckpoint, JITQuote
    observed = []

    def fingerprint(args):
        ref = args['reference']
        ref_state = {k: v for k, v in vars(ref).items() if k != 'random_source'}
        return pickle.dumps((args['pool'], ref_state, id(ref.random_source), args['agents'], args['buckets'],
                             args['shadow_arrays'], args['pending_ids'], args['accounting'],
                             args['accumulators'], args['append_only'], args['mappings']))

    class RecordingCheckpoint(AtomicJITCheckpoint):
        def __init__(self, **kwargs):
            self.arguments = kwargs
            self.before = fingerprint(kwargs)
            super().__init__(**kwargs)

        def restore(self):
            super().restore()
            assert fingerprint(self.arguments) == self.before
            observed.append(True)

    monkeypatch.setattr(runner, 'AtomicJITCheckpoint', RecordingCheckpoint)
    armed = [False]

    def candidate(**params):
        armed[0] = True
        return JITQuote(params['max_liquidity']*.1, 0., 1., 0., 1.)

    monkeypatch.setattr(runner, 'choose_jit_liquidity', candidate)
    original = V3Pool.add_liquidity_range

    def mutate_then_fail(pool, lower, upper, liquidity):
        original(pool, lower, upper, liquidity)
        if armed[0] and ((stage == 'mint' and liquidity > 0) or (stage == 'burn' and liquidity < 0)):
            raise RuntimeError('injected partial mint')

    monkeypatch.setattr(V3Pool, 'add_liquidity_range', mutate_then_fail)
    if stage == 'swap':
        for name in ['swap_x_to_y', 'swap_y_to_x']:
            swap = getattr(V3Pool, name)

            def fail_after_swap(pool, amount, fee_cb=None, swap=swap):
                result = swap(pool, amount, fee_cb)
                if armed[0]:
                    raise RuntimeError('injected partial mint')
                return result

            monkeypatch.setattr(V3Pool, name, fail_after_swap)
    with pytest.raises(RuntimeError, match='injected partial mint'):
        run_bundle_fixture(tmp_path)
    assert observed == [True]


def test_new_jit_source_is_bound_by_benchmark_provenance():
    from scripts.analysis import benchmark_fees as b
    assert 'core/jit.py' in b._sources(dict(source_scenario='configs/scenarios/jedc_revision_A05_long_horizon_v1.yml'))


@pytest.mark.parametrize('side', ['X_to_Y', 'Y_to_X'])
def test_interior_inventory_optimum_matches_independent_grid(side):
    from core.jit import choose_jit_liquidity
    p = parameters(side, amount_in=10., flash_rate=.00001)
    chosen = choose_jit_liquidity(max_liquidity=90000., **p)
    assert 0 < chosen.liquidity < 90000
    assert chosen.profit_y >= max(raw_round_trip(float(L), p)[-1] for L in np.linspace(0., 90000., 1001))-1e-7


def test_successful_real_bundles_close_debt_and_increase_cash(tmp_path):
    out = run_bundle_fixture(tmp_path, T=8)
    assert out['total_jit_trades_executed'] > 0
    cash = np.asarray(out['jiter_wallet_series'])
    assert np.all(np.diff(np.r_[0., cash]) >= 0)
    assert np.all(np.asarray(out['jiter_position_value_series']) == 0)
    assert out['jiter_flash_fee_paid_series'][-1] > 0
