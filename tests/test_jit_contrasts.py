"""Pure A07 seed-paired statistics; no simulator or empirical campaigns."""
import copy
import importlib
import importlib.util
import random

import pytest

METRICS = ('H_y', 'fee_flow_y', 'lvr_flow_residual_y', 'flash_cost_y',
           'gross_input_value_y', 'smart_dex_share', 'mean_fee',
           'fee_share_total_event_flow', 'mint_count', 'burn_count')
COHORTS = ('active', 'passive', 'ordinary', 'seed', 'jit', 'all_lp')
POLICIES = ('toxicity', 'matched_toxicity', 'static_100bps')


def test_module_exists():
    assert importlib.util.find_spec('scripts.analysis.jit_contrasts') is not None


@pytest.fixture
def j():
    return importlib.import_module('scripts.analysis.jit_contrasts')


def replicas(seeds=(81, 82)):
    # G_off=[10,30], G_on=[3,7], E=[7,23]; ratio of means=.75,
    # whereas mean of per-replica ratios=.73333... .
    rows = []
    for i, seed in enumerate(seeds):
        for cohort in COHORTS:
            for estimator in ('analysis_window', 'lifetime_final'):
                for policy in POLICIES:
                    for jit in ('off', 'on'):
                        ref = 1000. * i + (2. if jit == 'on' else 0.)
                        gain = ((10., 30.)[i] if jit == 'off' else (3., 7.)[i])
                        value = ref + (gain if policy == 'toxicity' else 0.)
                        if estimator == 'lifetime_final':
                            value = -999999.
                        rows.append(dict(model='Model1', q=.5, policy=policy, jit=jit,
                                         seed=seed, cohort=cohort, estimator=estimator,
                                         **{m: value for m in METRICS}, harmless='ignored'))
    return rows


def pick(rows, **keys):
    selected = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    assert len(selected) == 1
    return selected[0]


def test_api_summary_counts_cohorts_and_window_only(j):
    rows = replicas()
    before = copy.deepcopy(rows)
    result = j.tables(rows, [81, 82])
    assert [name for name, _ in result] == ['summary.csv', 'paired_policy.csv',
        'paired_jit.csv', 'erosion_replicas.csv', 'erosion_summary.csv']
    out = dict(result)
    assert len(out['summary.csv']) == 6 * 6 * len(METRICS)
    assert len(out['paired_policy.csv']) == 6 * 4 * len(METRICS)
    assert len(out['paired_jit.csv']) == 6 * 3 * len(METRICS)
    assert len(out['erosion_replicas.csv']) == 6 * 2 * 2
    assert len(out['erosion_summary.csv']) == 6 * 2
    r = pick(out['summary.csv'], cohort='ordinary', policy='toxicity', jit='off', metric='H_y')
    assert r['mean'] == 520.
    assert r['SD'] == pytest.approx(1020. / 2**.5)
    assert r['MCSE'] == pytest.approx(510.)
    assert r['n'] == r['available'] == 2 and r['ddof'] == 1
    assert all(r['estimator'] == 'analysis_window' for _, table in result for r in table)
    assert rows == before
    assert tuple(j.METRICS) == METRICS


def test_paired_covariance_and_erosion_ratio_of_means(j):
    out = dict(j.tables(replicas(), [81, 82]))
    p = pick(out['paired_policy.csv'], cohort='ordinary', reference='static_100bps', jit='off', metric='H_y')
    assert p['mean_difference'] == 20.
    assert p['SD_difference'] == pytest.approx(20. / 2**.5)
    assert p['MCSE_difference'] == pytest.approx(10.)
    p = pick(out['paired_jit.csv'], cohort='ordinary', policy='toxicity', metric='H_y')
    assert p['mean_difference'] == -13.
    assert p['SD_difference'] == pytest.approx(16. / 2**.5)
    e = pick(out['erosion_replicas.csv'], cohort='ordinary', reference='static_100bps', seed=81)
    assert (e['G_off'], e['G_on'], e['E_y']) == (10., 3., 7.)
    e = pick(out['erosion_summary.csv'], cohort='ordinary', reference='static_100bps')
    assert e['mean_G_off'] == 20. and e['mean_G_on'] == 5.
    assert e['mean_E_y'] == 15.
    assert e['SD_E_y'] == pytest.approx(16. / 2**.5)
    assert e['MCSE_E_y'] == pytest.approx(8.)
    assert e['erosion_fraction'] == .75 and e['erosion_fraction_reason'] == 'defined'


@pytest.mark.parametrize('off,on,erosion,reason', [
    (10., 15., -5., 'defined'), (-10., -15., 5., 'nonpositive_mean_G_off'),
    (0., -5., 5., 'nonpositive_mean_G_off'),
    (1e-200, 0., 1e-200, 'defined')])
def test_signed_erosion_and_denominator_without_epsilon(j, off, on, erosion, reason):
    rows = replicas((81,))
    for r in rows:
        r['H_y'] = (off if r['jit'] == 'off' else on) if r['policy'] == 'toxicity' else 0.
    out = dict(j.tables(rows, [81]))
    e = pick(out['erosion_summary.csv'], cohort='ordinary', reference='matched_toxicity')
    assert e['mean_E_y'] == erosion
    assert e['SD_E_y'] is None and e['MCSE_E_y'] is None and e['n'] == 1
    assert e['erosion_fraction_reason'] == reason
    assert e['erosion_fraction'] == (erosion / off if off > 0 else None)


def test_missing_metric_value_preserves_total_n_and_no_complete_case_selection(j):
    rows = replicas()
    pick(rows, seed=81, cohort='ordinary', policy='toxicity', jit='on', estimator='analysis_window')['H_y'] = None
    out = dict(j.tables(rows, [81, 82]))
    s = pick(out['summary.csv'], cohort='ordinary', policy='toxicity', jit='on', metric='H_y')
    assert s['n'] == 2 and s['available'] == 1
    assert s['mean'] is s['SD'] is s['MCSE'] is None
    p = pick(out['paired_jit.csv'], cohort='ordinary', policy='toxicity', metric='H_y')
    assert p['n'] == 2 and p['available_pairs'] == 1
    assert p['mean_difference'] is p['SD_difference'] is p['MCSE_difference'] is None
    e = pick(out['erosion_summary.csv'], cohort='ordinary', reference='static_100bps')
    assert e['n'] == 2 and e['available'] == 1
    assert e['mean_E_y'] is e['SD_E_y'] is e['MCSE_E_y'] is None
    assert e['mean_G_off'] == 20.
    assert e['erosion_fraction'] is None
    assert e['erosion_fraction_reason'] == 'missing_replica_value'


def test_single_seed_summary_and_pairs_have_undefined_sd_mcse(j):
    out = dict(j.tables(replicas((81,)), [81]))
    assert all(r['n'] == 1 and r['SD'] is None and r['MCSE'] is None for r in out['summary.csv'])
    assert all(r['SD_difference'] is None and r['MCSE_difference'] is None
               for name in ('paired_policy.csv', 'paired_jit.csv') for r in out[name])


@pytest.mark.parametrize('damage', ['duplicate', 'missing_cell', 'missing_cohort',
    'missing_estimator', 'unknown_estimator', 'unknown_cohort', 'extra_seed',
    'wrong_model', 'wrong_q', 'wrong_policy', 'wrong_jit', 'missing_metric',
    'nan_metric', 'inf_lifetime', 'bool_seed', 'float_seed'])
def test_exact_matrix_validation_precedes_aggregation(j, damage):
    rows = replicas()
    if damage == 'duplicate':
        rows.append(dict(rows[0]))
    elif damage == 'missing_cell':
        rows.pop()
    elif damage == 'missing_cohort':
        rows = [r for r in rows if r['cohort'] != 'jit']
    elif damage == 'missing_estimator':
        rows = [r for r in rows if r['estimator'] != 'lifetime_final']
    else:
        field, value = {
            'unknown_estimator': ('estimator', 'other'), 'unknown_cohort': ('cohort', 'other'),
            'extra_seed': ('seed', 83), 'wrong_model': ('model', 'Model0'),
            'wrong_q': ('q', .25), 'wrong_policy': ('policy', 'static_1bps'),
            'wrong_jit': ('jit', True), 'nan_metric': ('H_y', float('nan')),
            'inf_lifetime': ('H_y', float('inf')), 'bool_seed': ('seed', True),
            'float_seed': ('seed', 81.), 'missing_metric': ('H_y', 0.)}[damage]
        target = rows[-1] if damage == 'inf_lifetime' else rows[0]
        if damage == 'missing_metric':
            del target[field]
        else:
            target[field] = value
    with pytest.raises(ValueError):
        j.tables(rows, [81, 82])


@pytest.mark.parametrize('seeds', [[], [81, 81], [True], [81.], [81, 82, 83]])
def test_invalid_declared_seeds_rejected(j, seeds):
    with pytest.raises(ValueError):
        j.tables(replicas(), seeds)


def test_validation_runs_before_any_statistic(j, monkeypatch):
    def forbidden(*args):
        pytest.fail('Statistics called before full matrix validation')
    monkeypatch.setattr(j.b, '_stats', forbidden)
    rows = replicas()
    rows.pop()
    with pytest.raises(ValueError, match='Missing matrix'):
        j.tables(rows, [81, 82])


def test_cohort_values_are_never_pooled(j):
    rows = replicas()
    for r in rows:
        if r['cohort'] == 'active' and r['estimator'] == 'analysis_window':
            r['H_y'] *= -2.
    out = dict(j.tables(rows, [81, 82]))
    ordinary = pick(out['erosion_summary.csv'], cohort='ordinary', reference='static_100bps')
    active = pick(out['erosion_summary.csv'], cohort='active', reference='static_100bps')
    assert ordinary['mean_E_y'] == 15. and active['mean_E_y'] == -30.
    assert active['mean_G_off'] == -40. and active['erosion_fraction'] is None


@pytest.mark.parametrize('metric', METRICS)
def test_all_null_metrics_remain_explicitly_unavailable(j, metric):
    rows = replicas()
    for r in rows:
        r[metric] = None
    out = dict(j.tables(rows, [81, 82]))
    for r in out['summary.csv']:
        if r['metric'] == metric:
            assert r['n'] == 2 and r['available'] == 0
            assert r['mean'] is r['SD'] is r['MCSE'] is None
    for name in ('paired_policy.csv', 'paired_jit.csv'):
        for r in out[name]:
            if r['metric'] == metric:
                assert r['n'] == 2 and r['available_pairs'] == 0
                assert r['mean_difference'] is r['SD_difference'] is r['MCSE_difference'] is None
    if metric == 'H_y':
        assert all(r['E_y'] is None for r in out['erosion_replicas.csv'])
        assert all(r['n'] == 2 and r['available'] == 0
                   and r['erosion_fraction_reason'] == 'missing_replica_value'
                   for r in out['erosion_summary.csv'])


def test_input_order_independence_including_seed_declaration(j):
    rows = replicas()
    expected = j.tables(rows, [81, 82])
    random.Random(7).shuffle(rows)
    assert j.tables(iter(rows), [82, 81]) == expected
