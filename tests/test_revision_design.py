"""Pure campaign contract: no historical benchmark constants or simulations."""
import ast
import hashlib
import inspect
import json
import math
from copy import deepcopy

import pytest
import yaml

from scripts.analysis import benchmark_fees as b


def module():
    from scripts.analysis import revision_design
    return revision_design


def design():
    return dict(schema_version=1, contract='revision_feller_v1', scope='long_13000_3000_v1',
                source_scenario='configs/scenarios/jedc_revision_feller_v1.yml',
                models=['Model1', 'Model0'], dynamic_policies=['volatility_dex', 'volatility_cex', 'toxicity'],
                static_bps=[1, 5, 10, 15, 30, 100], calibration_seeds=[21001, 21002],
                evaluation_seeds=list(range(22001, 22011)), blocks=13000, start_block=3000, workers=12)


def technical():
    return design() | dict(scope='technical_smoke', blocks=2, start_block=1, workers=1,
                           calibration_seeds=[24001, 24002], evaluation_seeds=list(range(24101, 24111)))


def frozen():
    return {m: dict(selected_static='static_10bps', matched_fees={
        'toxicity': .00237, 'volatility_dex': .00123, 'volatility_cex': .00341}) for m in design()['models']}


def test_contract_and_versioned_files():
    d = module()
    c = yaml.safe_load((d.ROOT/'configs/experiments/jedc_revision_feller_v1.yml').read_text())
    assert c == design()
    assert d.CONTRACT == c['contract']
    assert d.validate_design(c) == d.ROOT/c['source_scenario']
    assert set(b.NATIVE_KEYS) <= set(d.NATIVE)
    assert len(d.NATIVE) == len(set(d.NATIVE))
    assert {'total_smart_router_swaps', 'total_noise_trader_swaps', 'total_jit_trades_executed',
            'noise_arrival_rate_series', 'DEX_price', 'CEX_price'} <= set(d.NATIVE)


@pytest.mark.parametrize('key,value', [('schema_version', True), ('schema_version', 2), ('contract', 'old'),
    ('scope', 'pilot'), ('blocks', True), ('blocks', 12999), ('start_block', 0), ('workers', 10), ('workers', 24),
    ('workers', True), ('models', ['Model0', 'Model1']), ('dynamic_policies', ['toxicity']),
    ('static_bps', [True, 5, 10, 15, 30, 100]), ('static_bps', [1, 5, 10, 15, 30, float('nan')]),
    ('calibration_seeds', [21001, True]), ('evaluation_seeds', list(range(22000, 22010))),
    ('source_scenario', '../escape.yml'), ('unknown', 1)])
def test_rejects_invalid_production_design(key, value):
    with pytest.raises(ValueError):
        module().validate_design(design() | {key: value})


def test_v2_24w_production_design_contract():
    d = module()
    c = yaml.safe_load((d.ROOT/'configs/experiments/jedc_revision_feller_v2_24w.yml').read_text())
    assert c == (design() | dict(scope='long_13000_3000_v2_24w', workers=24))
    assert d.validate_design(c) == d.ROOT/c['source_scenario']
    for bad in [dict(workers=12), dict(workers=25), dict(workers=True), dict(blocks=12999)]:
        with pytest.raises(ValueError):
            d.validate_design(c | bad)


def test_v2_32w_production_design_contract():
    d = module()
    c = yaml.safe_load((d.ROOT/'configs/experiments/jedc_revision_feller_v2_32w.yml').read_text())
    assert c == (design() | dict(scope='long_13000_3000_v2_32w', workers=32))
    assert d.validate_design(c) == d.ROOT/c['source_scenario']
    for bad in [dict(workers=12), dict(workers=24), dict(workers=33), dict(workers=True), dict(blocks=12999)]:
        with pytest.raises(ValueError):
            d.validate_design(c | bad)


@pytest.mark.parametrize('key,value', [('blocks', 1), ('blocks', 41), ('blocks', float('inf')),
    ('start_block', 0), ('start_block', 2), ('workers', 0), ('workers', 33), ('workers', False),
    ('calibration_seeds', [24001, 24001]), ('calibration_seeds', [24101, 24002]),
    ('calibration_seeds', [21001, 24002]), ('evaluation_seeds', [24101]*10),
    ('evaluation_seeds', [True]+list(range(24102, 24111)))])
def test_rejects_invalid_technical_design(key, value):
    with pytest.raises(ValueError):
        module().validate_design(technical() | {key: value})


def test_technical_boundaries():
    d = module()
    for n, start, workers in [(2, 1, 1), (40, 39, 12), (40, 39, 24), (40, 39, 32)]:
        d.validate_design(technical() | dict(blocks=n, start_block=start, workers=workers))


def test_scenario_is_only_candidate_patch_seed_and_name():
    d = module()
    old = yaml.safe_load((d.ROOT/'configs/scenarios/jedc_revision_A05_long_horizon_v1.yml').read_text())
    candidate = d.ROOT/'abm_results/scenarios/heston_feller_informed_20261117_v1/estimates_v2/candidate_parameters.yml'
    patch = yaml.safe_load(candidate.read_text())
    expected = deepcopy(old)
    expected['simulate'].update(patch['simulate'], seed=21001, config_name='jedc_revision_feller_v1')
    assert yaml.safe_load(d.validate_design(design()).read_text()) == expected
    base, count = d.load_base(design())
    assert set(base) == set(inspect.signature(b.simulate).parameters)
    tree = ast.parse(inspect.getsource(b.simulate))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id == 'bootstrap_initial_binomial_hill_sharded']
    expected_count = next(ast.literal_eval(k.value) for k in calls[0].keywords if k.arg == 'num_seed_lps')
    assert count == expected_count
    assert (base['cex_heston_scheme'], base['cex_heston_substeps'], base['block_time'],
            base['N_LP'], base['initial_total_L']) == ('qe_m', 128, 5, 100, 500000.)
    assert 2*base['cex_heston_kappa']*base['cex_heston_theta']/base['cex_heston_sigma_v']**2 >= 1


@pytest.mark.parametrize('key,value', [('cex_heston_sigma_v', .1), ('cex_heston_theta', float('nan')),
    ('cex_heston_kappa', True), ('cex_heston_scheme', 'full_truncation'), ('cex_heston_substeps', 127),
    ('block_time', 4), ('N_LP', 99), ('initial_total_L', 1)])
def test_scenario_guards_at_entry(tmp_path, monkeypatch, key, value):
    d = module()
    data = yaml.safe_load((d.ROOT/design()['source_scenario']).read_text())
    data['simulate'][key] = value
    (tmp_path/'scenario.yml').write_text(yaml.safe_dump(data))
    monkeypatch.setattr(d, 'ROOT', tmp_path)
    with pytest.raises(ValueError):
        d.validate_design(technical() | dict(source_scenario='scenario.yml'))


def test_calibration_adapter_and_real_freeze():
    d = module()
    c = design()
    adapter = d.calibration_design(c)
    assert adapter['scope'] == 'pilot' and c['scope'] == 'long_13000_3000_v1'
    b.validate_design(adapter)
    jobs = d.calibration_jobs(c)
    assert len(jobs) == 36
    rows = [j | dict(H_y=10 if j['policy'] == 'static_5bps' else 0, mean_fee=.00237) for j in jobs]
    lock = b.freeze_benchmarks(adapter, rows)
    assert lock['Model1']['selected_static'] == 'static_5bps'
    assert lock['Model0']['matched_fees']['toxicity'] == .00237
    with pytest.raises(ValueError):
        b.freeze_benchmarks(adapter, rows[:-1])


def test_registry_exact_counts_exclusions_and_identity():
    d = module()
    c = design()
    memberships = d.evaluation_memberships(c, frozen())
    assert {k: len(v) for k, v in memberships.items()} == {
        'A05-E': 240, 'A06a': 420, 'A06b': 70, 'A07': 60, 'A08': 100, 'A09': 40, 'A12': 40}
    unique = d.unique_jobs(memberships)
    assert len(unique) == 690
    assert len(d.unique_jobs(memberships | {'calibration': d.calibration_jobs(c)})) == 726
    assert sum(map(len, memberships.values())) + len(d.calibration_jobs(c)) == 1006
    assert d.unique_jobs(dict(reversed(list(memberships.items())))) == unique
    for j in unique + d.calibration_jobs(c):
        assert set(j) == {'split', 'model', 'q', 'policy', 'seed', 'sensitivity', 'jit',
                          'passive_share', 'impact_scale'}
        encoded = json.dumps(j, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        assert d.job_id(j) == hashlib.sha256(encoded).hexdigest()
        assert d.job_id(dict(reversed(list(j.items())))) == d.job_id(j)
    assert {j['policy'] for j in memberships['A06b']} == {'toxicity', 'matched_toxicity', 'static_1bps'}
    assert all(j['sensitivity'] == 'zero' for j in memberships['A06b'] if j['policy'] == 'static_1bps')
    assert {j['policy'] for j in memberships['A06a'] if j['policy'].startswith('static_')} == {'static_10bps'}
    assert all(j['model'] == 'Model1' for k in ['A06b', 'A07', 'A08', 'A09', 'A12'] for j in memberships[k])
    assert {j['passive_share'] for j in memberships['A08']} == {.8, .6, .5, .4, .2}
    assert all(j['sensitivity'] == 'zero' for k in memberships if k != 'A06b' for j in memberships[k])


def test_all_parameters_complete_explicit_and_nonhistorical():
    d = module()
    c = technical()
    base, _ = d.load_base(c)
    original = deepcopy(base)
    jobs = d.calibration_jobs(c) + d.unique_jobs(d.evaluation_memberships(c, frozen()))
    for j in jobs:
        p = d.parameters(c, base, j, frozen())
        assert set(p) == set(inspect.signature(b.simulate).parameters) - {'results_root'}
        assert p['config_name'] == 'jedc_revision_feller_v1'
        assert p['record_keys'] == d.NATIVE
        assert p['passive_lp_share'] == j['passive_share']
        assert p['external_impact_scale'] == j['impact_scale']
        assert p['noise_trades_per_second'] == j['q']*.32
        sensitivities = {'zero': 0., 'moderate': math.log(2)/9, 'strong': math.log(10)/9}
        assert p['noise_fee_kappa'] == sensitivities[j['sensitivity']]
        assert (p['p_jit'], p['N_jit']) == ((1., 3) if j['jit'] == 'on' else (0., 0))
        assert p['liquidity_perc_jit'] == .9 and p['jit_flash_loan_fee'] == .0001
        if j['policy'].startswith('matched_'):
            assert p['f0'] == p['f_min'] == p['f_max'] == frozen()[j['model']]['matched_fees'][j['policy'][8:]]
        elif j['policy'].startswith('static_'):
            assert p['f0'] == p['f_min'] == p['f_max'] == float(j['policy'][7:-3])/10000
        else:
            assert p['fee_mode'] == j['policy']
    assert base == original


@pytest.mark.parametrize('key,value', [('q', True), ('q', float('nan')), ('impact_scale', 2),
    ('passive_share', False), ('sensitivity', 'other'), ('jit', 'yes'), ('seed', True),
    ('split', 'other'), ('model', 'other'), ('stage', 'A05-E'), ('policy', 'selected_static'),
    ('sensitivity', []), ('sensitivity', {}), ('q', float('inf')), ('impact_scale', True)])
def test_job_identity_rejects_noncanonical(key, value):
    d = module()
    job = d.calibration_jobs(design())[0] | {key: value}
    with pytest.raises(ValueError):
        d.job_id(job)
