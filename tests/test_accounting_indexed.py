"""Exact oracle equivalence and row-visit complexity for the opt-in audit."""
from copy import deepcopy

import pytest

from core.accounting import COHORTS
from core.accounting import verify_accounting as oracle
from core.accounting_indexed import verify_accounting


class CountedList(list):
    def __init__(self, values):
        super().__init__(values)
        self.visits = 0

    def __iter__(self):
        for row in super().__iter__():
            self.visits += 1
            yield row


def ledger(n=8, zero=False):
    data = dict(schema_version=1, completed_blocks=n, snapshots=[], paid=[], transfers=[],
                segments=[], swaps=[], financing=[], activity=[])
    fees = [0., 0.]
    financed = 0.
    for b in range(-1, n):
        if b >= 0:
            token = 'x' if b % 2 else 'y'
            j = int(token == 'y')
            fee = 0. if zero else 0.125
            fees[j] += fee
            amounts = dict(fees0=fee if j == 0 else 0., fees1=fee if j == 1 else 0.,
                           fee_flow_y=fee)
            data['paid'].append(dict(block=b, taker='smart', **amounts,
                                     gross_input0=1. if j == 0 else 0.,
                                     gross_input1=1. if j == 1 else 0.,
                                     gross_input_value_y=1., pool_swaps=1))
            data['transfers'].append(dict(block=b, taker='smart', cohort='jit', **amounts))
            data['segments'].append(dict(block=b, taker='smart', token=token, fee=fee,
                                         active_L=1., bucket_L=1.))
            data['swaps'].append(dict(block=b, taker='smart', token=token,
                                      gross_input=1., m=1., fee_rate=fee))
            data['financing'].append(dict(block=b, principal_value_y=1., rate=0.125, cost_y=0.125))
            financed += 0.125
            data['activity'].append(dict(block=b, cohort='jit', kind='mint'))
        for c in COHORTS:
            f0, f1 = fees if c == 'jit' else (0., 0.)
            data['snapshots'].append(dict(block=b, cohort=c, m=1., agents=1.,
                                         capital_initial_y=0., wealth_y=0., benchmark_y=0.,
                                         benchmark_pnl_y=0., H_y=0., unhedged_y=0.,
                                         fees0=f0, fees1=f1, fee_flow_y=f0+f1,
                                         fee_mtm_y=f0+f1, flash_cost_y=financed if c == 'jit' else 0.))
    return data


@pytest.mark.parametrize('blocks', [10, 40, 160])
def test_canonical_row_visits_are_linear(blocks):
    data = ledger(blocks)
    expected = oracle(data)
    for key, rows in list(data.items()):
        if isinstance(rows, list):
            data[key] = CountedList(rows)
    assert verify_accounting(data) == expected
    for key, rows in data.items():
        if isinstance(rows, CountedList):
            assert rows.visits <= 12*len(rows), (key, rows.visits, len(rows))


@pytest.mark.parametrize('zero', [False, True])
def test_exact_valid_result_and_no_mutation(zero):
    data = ledger(zero=zero)
    before = deepcopy(data)
    assert verify_accounting(data) == oracle(data)
    assert data == before


@pytest.mark.parametrize('kind', [
    'native0', 'native1', 'flow', 'segment_fee', 'segment_token', 'bucket',
    'missing_snapshot', 'duplicate_snapshot', 'finance', 'jit_cost', 'population',
    'activity', 'swap_token', 'swap_domain', 'paid_domain', 'cohort', 'duplicate_paid',
    'duplicate_transfer', 'missing_paid', 'schema', 'blocks', 'snapshot_nan',
])
def test_corruptions_match_oracle_failure(kind):
    data = ledger()
    if kind in ('native0', 'native1', 'flow'):
        field = {'native0': 'fees0', 'native1': 'fees1', 'flow': 'fee_flow_y'}[kind]
        data['transfers'][0][field] += 1.
    elif kind == 'segment_fee':
        data['segments'][0]['fee'] += 1.
    elif kind == 'segment_token':
        data['segments'][0]['token'] = 'bad'
    elif kind == 'bucket':
        data['segments'][0]['bucket_L'] += 1.
    elif kind == 'missing_snapshot':
        data['snapshots'].pop()
    elif kind == 'duplicate_snapshot':
        data['snapshots'].append(data['snapshots'][0].copy())
    elif kind == 'finance':
        data['financing'][0]['cost_y'] += 1.
    elif kind == 'jit_cost':
        data['snapshots'][-1]['flash_cost_y'] += 1.
    elif kind == 'population':
        data['snapshots'][0]['agents'] = -1.
    elif kind == 'activity':
        data['activity'][0]['kind'] = 'bad'
    elif kind == 'swap_token':
        data['swaps'][0]['token'] = 'bad'
    elif kind == 'swap_domain':
        data['swaps'][0]['m'] = 0.
    elif kind == 'paid_domain':
        data['paid'][0]['fees0'] = -1.
    elif kind == 'cohort':
        data['transfers'][0]['cohort'] = 'bad'
    elif kind == 'duplicate_paid':
        data['paid'].append(data['paid'][0].copy())
    elif kind == 'duplicate_transfer':
        data['transfers'].append(data['transfers'][0].copy())
    elif kind == 'missing_paid':
        data['paid'].pop()
    elif kind == 'schema':
        data['schema_version'] = 2
    elif kind == 'blocks':
        data['completed_blocks'] = True
    elif kind == 'snapshot_nan':
        data['snapshots'][0]['wealth_y'] = float('nan')
    with pytest.raises(ValueError) as legacy:
        oracle(data)
    with pytest.raises(type(legacy.value)) as indexed:
        verify_accounting(data)
    assert str(indexed.value) == str(legacy.value)


@pytest.mark.parametrize('name', ['transfers', 'financing'])
@pytest.mark.parametrize('corrupt', [False, True])
def test_unordered_lists_use_original_verifier(monkeypatch, name, corrupt):
    import core.accounting_indexed as indexed

    data = ledger()
    data[name].reverse()
    if corrupt:
        data['snapshots'][-1]['flash_cost_y'] += 1.
    calls = []

    def recording_oracle(value):
        calls.append(value)
        return oracle(value)

    monkeypatch.setattr(indexed, '_legacy_verify', recording_oracle)
    if corrupt:
        with pytest.raises(ValueError) as original:
            oracle(data)
        with pytest.raises(ValueError, match='snapshot/financing events') as actual:
            indexed.verify_accounting(data)
        assert str(actual.value) == str(original.value)
    else:
        assert indexed.verify_accounting(data) == oracle(data)
    assert calls and all(value is data for value in calls)


def test_chronological_additions_keep_small_terms(monkeypatch):
    """Block-total regrouping would lose the two unit terms after 1e16."""
    import core.accounting_indexed as indexed

    data = ledger(3)
    values = [1e16, 1., 1.]
    for b, row in enumerate(data['transfers']):
        row.update(fees0=values[b], fees1=0., fee_flow_y=values[b])
    for b, row in enumerate(data['paid']):
        row.update(fees0=values[b], fees1=0., fee_flow_y=values[b], gross_input0=values[b]*2,
                   gross_input1=0., gross_input_value_y=values[b]*2)
    for b, row in enumerate(data['swaps']):
        row.update(token='x', gross_input=values[b]*2, fee_rate=0.5)
    for b, row in enumerate(data['segments']):
        row.update(token='x', fee=values[b])
    # Two rows in the same block must not first be combined into a block total.
    for name in ('paid', 'transfers', 'swaps', 'segments'):
        data[name][2].update(block=1, taker='noise')
    for row in data['snapshots']:
        if row['cohort'] == 'jit':
            total = sum(r['fees0'] for r in data['transfers'] if r['block'] <= row['block'])
            row.update(fees0=total, fees1=0., fee_flow_y=total, fee_mtm_y=total)
    import core.accounting as accounting

    original_close = accounting._close
    oracle_calls, indexed_calls = [], []

    def recorded(calls):
        def close(a, b, label):
            calls.append((a, b, label))
            return original_close(a, b, label)
        return close

    monkeypatch.setattr(accounting, '_close', recorded(oracle_calls))
    monkeypatch.setattr(indexed, '_close', recorded(indexed_calls))
    expected = oracle(data)
    # No fallback allowed for valid canonical input.
    def forbidden(_data):
        pytest.fail('canonical ledger unexpectedly fell back')

    monkeypatch.setattr(indexed, '_legacy_verify', forbidden)
    assert indexed.verify_accounting(data) == expected
    assert indexed_calls == oracle_calls


def test_real_eight_block_jit_both_native_directions(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    import core.accounting_indexed as indexed
    from core.utils import load_simulation_parameters
    from scripts.run import simulate

    root = Path(__file__).resolve().parents[1]
    _, params = load_simulation_parameters(
        root/'configs/scenarios/jedc_revision_A04_accounting_pilot.yml', simulate)
    params.update(T=8, cex_heston_substeps=4, results_root=tmp_path, rng_trace=False,
                  rng_protocol='legacy', light_mode=False, accounting_trace=True)
    output = simulate(**params)
    data = json.loads(Path(output['accounting']['path']).read_text())
    expected = oracle(data)
    assert data['financing'] and sum(e['cost_y'] for e in data['financing']) > 0
    jit = [r for r in data['transfers'] if r['cohort'] == 'jit']
    assert sum(r['fees0'] for r in jit) > 0
    assert sum(r['fees1'] for r in jit) > 0

    def forbidden(_data):
        pytest.fail('real chronological ledger unexpectedly fell back')

    monkeypatch.setattr(indexed, '_legacy_verify', forbidden)
    assert indexed.verify_accounting(data) == expected
