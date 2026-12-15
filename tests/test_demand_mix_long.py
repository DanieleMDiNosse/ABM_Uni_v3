"""Explicit authorization boundary for the frozen A06a long evaluation."""
from copy import deepcopy

import pytest

from scripts.analysis import demand_mix as d

pytestmark = pytest.mark.usefixtures('a06_baseline')


def long_design():
    return dict(schema_version=1, scope='long_13000_3000_v1',
                baseline='abm_results/scenarios/jedc_revision_A05_benchmarks/long_13000_3000_parallel8_v1',
                models=['Model1', 'Model0'], noise_shares=[.25, .5, .75], total_rate=.32,
                policies='three_dynamic_selected_and_baseline_matched', seeds=[910, 911, 912],
                blocks=13000, start_block=3000, workers=8)


def test_approved_long_design_has_exact_matrix_and_frozen_parameters():
    c = long_design()
    origin = d.validate_design(c)
    frozen, base, _ = d.baseline_inputs(origin)
    jobs = d.plan(c, frozen)
    assert len(jobs) == len({(j['model'], j['q'], j['policy'], j['seed']) for j in jobs}) == 126
    assert {j['seed'] for j in jobs} == {910, 911, 912}
    assert set(frozen) == {'Model1', 'Model0'}
    for job in jobs:
        params = d.parameters(c, base, job, d.policies(frozen, job['model'])[job['policy']])
        assert params['T'] == 13000 and params['skip_step'] == 3000
        assert params['block_time'] == 5 and params['cex_heston_substeps'] == 128
        assert params['N_jit'] == 0 and params['p_jit'] == 0
        assert params['rng_protocol'] == 'indexed_v1'
        assert params['N_LP'] == base['N_LP']
        assert params['smart_trades_per_second']+params['noise_trades_per_second'] == .32


@pytest.mark.parametrize('key,value', [
    ('scope', 'pilot_only'), ('scope', 'long'), ('blocks', 13001), ('blocks', True),
    ('start_block', 2999), ('start_block', True), ('seeds', [810, 811, 812]),
    ('seeds', [910]), ('seeds', [910, 910, 912]), ('seeds', [910., 911, 912]),
    ('models', ['Model1']), ('noise_shares', [.5]), ('workers', 9),
    ('workers', True), ('total_rate', .33), ('policies', 'toxicity_only'),
])
def test_long_design_rejects_unapproved_changes(key, value):
    c = deepcopy(long_design())
    c[key] = value
    with pytest.raises(ValueError):
        d.validate_design(c)


def test_long_completion_label_is_not_a_pilot_or_economic_review_closure():
    result = d._result(long_design(), [{}]*1512, [1.]*126)
    assert result['scope'] == 'A06a_long_evaluation_not_reviewed_economic_closure'
    assert result['runs'] == 126 and result['SD_ddof'] == 1
    assert result['joint_primary_outcomes'] == ['H_y', 'smart_dex_share']


def test_pilot_bounds_remain_unchanged():
    c = long_design() | dict(scope='pilot_only', blocks=200, start_block=40, seeds=[810, 811, 812])
    assert d.validate_design(c).is_dir()
    for horizon in [201, 13000]:
        with pytest.raises(ValueError, match='Pilot'):
            d.validate_design(c | dict(blocks=horizon))


def test_old_pilot_outputs_keep_their_pilot_label():
    c = long_design() | dict(scope='pilot_only', blocks=40, start_block=8, seeds=[810, 811, 812])
    assert d._result(c, [{}]*1512, [1.]*126)['scope'] == 'A06a_bounded_pilot_not_long_economic_closure'
