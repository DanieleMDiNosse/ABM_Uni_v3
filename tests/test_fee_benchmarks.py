"""Calibration and evaluation must be causally separated in A05."""
import hashlib
import json
import shutil
from copy import deepcopy
from typing import Any

import numpy as np
import pytest

from scripts.analysis import benchmark_fees as b


def design() -> dict[str, Any]:
    return dict(schema_version=1, source_scenario='configs/scenarios/jedc_revision_A05_benchmark_pilot.yml',
                models=['Model1', 'Model0'], dynamic_policies=['volatility_dex', 'volatility_cex', 'toxicity'],
                static_bps=[1, 5, 10, 15, 30, 100], calibration_seeds=[110, 111],
                evaluation_seeds=[210, 211, 212], blocks=40, start_block=8,
                selection='mean_ordinary_H_y', information_scope='separate_onchain_and_oracle', scope='pilot')


@pytest.mark.parametrize('bps,expected', [(1, .0001), (100, .01), (0, 0.)])
def test_bps_conversion(bps, expected):
    assert b.bps_to_fee(bps) == expected


@pytest.mark.parametrize('value', [True, -1, float('inf'), float('nan'), 10000])
def test_invalid_bps_rejected(value):
    with pytest.raises(ValueError):
        b.bps_to_fee(value)


def test_static_overrides_cannot_be_clipped_or_adaptive():
    p = b.static_overrides(15)
    assert p == dict(fee_mode='static', f0=.0015, f_min=.0015, f_max=.0015)


def test_overlapping_split_rejected():
    c = design()
    c['evaluation_seeds'].append(110)
    with pytest.raises(ValueError, match='disjoint'):
        b.validate_design(c)


@pytest.mark.parametrize('key,value', [('calibration_seeds', [True]), ('static_bps', [1, 1]),
                                     ('blocks', True), ('dynamic_policies', ['linear_asymmetric']),
                                     ('selection', 'evaluation_max'), ('information_scope', 'onchain_only')])
def test_design_invalid_contract_rejected(key, value):
    c = design()
    c[key] = value
    with pytest.raises(ValueError):
        b.validate_design(c)


def calibration_rows(c) -> list[dict[str, Any]]:
    return [dict(model=model, policy=f'static_{bp}bps', seed=seed, split='calibration',
                 H_y=-(bp-10)**2, mean_fee=b.bps_to_fee(bp))
            for model in c['models'] for bp in c['static_bps'] for seed in c['calibration_seeds']] + [
                dict(model=model, policy=policy, seed=seed, split='calibration', H_y=0.,
                     mean_fee=.001 if seed == 110 else .003)
                for model in c['models'] for policy in c['dynamic_policies'] for seed in c['calibration_seeds']]


def test_freeze_uses_calibration_only_and_complete_population():
    c = design()
    rows = calibration_rows(c)
    lock = b.freeze_benchmarks(c, rows)
    assert all(v['selected_static'] == 'static_10bps' for v in lock.values())
    assert all(v['matched_fees']['toxicity'] == pytest.approx(.002) for v in lock.values())
    changed = deepcopy(rows)
    changed[0]['split'] = 'evaluation'
    with pytest.raises(ValueError):
        b.freeze_benchmarks(c, changed)
    with pytest.raises(ValueError):
        b.freeze_benchmarks(c, rows[:-1])
    with pytest.raises(ValueError):
        b.freeze_benchmarks(c, rows+[rows[0]])


def test_tie_break_uses_lower_fee_not_input_order():
    c = design()
    rows = calibration_rows(c)
    for row in rows:
        if row['policy'].startswith('static_'):
            row['H_y'] = 1.
    assert b.freeze_benchmarks(c, list(reversed(rows)))['Model1']['selected_static'] == 'static_1bps'


def test_pairing_by_seed_not_row_order_and_sd_is_not_mcse():
    rows = [dict(model='Model1', seed=s, policy=p, cohort='ordinary', metric=x)
            for s, a, z in [(1, 1., 0.), (2, 3., 0.), (3, 5., 0.)]
            for p, x in [('volatility_dex', a), ('static', z)]]
    result = b.paired_summary(list(reversed(rows)), 'Model1', 'ordinary', 'volatility_dex', 'static', 'metric')
    assert result['mean_difference'] == 3.
    assert result['SD_difference'] == 2.
    assert result['MCSE_difference'] == pytest.approx(2/np.sqrt(3))
    with pytest.raises(ValueError):
        b.paired_summary(rows[:-1], 'Model1', 'ordinary', 'volatility_dex', 'static', 'metric')


def test_schedule_is_time_average_not_volume_weighted_and_static_witnesses_checked():
    native = dict(fee_series=[.8, .001, .003], fee_x_to_y_series=[.8, .001, .003],
                  fee_y_to_x_series=[.8, .001, .003])
    assert b.check_fee_schedule(native, [], 1, 3) == pytest.approx(.002)
    with pytest.raises(ValueError, match='static'):
        b.check_fee_schedule(native, [], 1, 3, constant=.001)
    uniform = {key: [.001]*3 for key in native}
    assert b.check_fee_schedule(uniform, [dict(block=1, fee_rate=.001)], 1, 3, constant=.001) == .001
    with pytest.raises(ValueError):
        b.check_fee_schedule(uniform, [dict(block=1, fee_rate=.002)], 1, 3, constant=.001)


def test_real_benchmark_cli_bundle_and_resume(tmp_path):
    c = design() | dict(models=['Model1'], dynamic_policies=['volatility_dex'], static_bps=[1, 10],
                       calibration_seeds=[10], evaluation_seeds=[20, 21], blocks=3, start_block=1)
    out = tmp_path/'pilot'
    result = b.run_benchmark(c, out)
    assert result['runs_verified'] == 11  # calibration3 + evaluation4*2
    assert (out/'benchmarks_frozen.json').is_file()
    assert (out/'paired.csv').is_file()
    before = {p: p.read_bytes() for p in out.rglob('complete.json')}
    assert b.run_benchmark(c, out, resume=True) == result
    assert before == {p: p.read_bytes() for p in out.rglob('complete.json')}
    with pytest.raises(FileExistsError):
        b.run_benchmark(c, out)
    bad = deepcopy(c)
    bad['evaluation_seeds'] = [30, 31]
    with pytest.raises(ValueError):
        b.run_benchmark(bad, out, resume=True)


@pytest.fixture(scope='module')
def small_bundle(tmp_path_factory):
    c = design() | dict(models=['Model0'], dynamic_policies=['volatility_cex'], static_bps=[1],
                       calibration_seeds=[10], evaluation_seeds=[20], blocks=3, start_block=1)
    out = tmp_path_factory.mktemp('a05')/'bundle'
    b.run_benchmark(c, out)
    return c, out


def test_completion_hash_dictionary_must_cover_all_required_evidence(tmp_path, small_bundle):
    c, original = small_bundle
    out = tmp_path/'copy'
    shutil.copytree(original, out)
    path = next(out.rglob('complete.json'))
    done = json.loads(path.read_text())
    done['hashes'].pop(next(iter(done['hashes'])))
    path.write_text(json.dumps(done))
    with pytest.raises(ValueError, match='evidence'):
        b.verify_benchmark(out, c)


def test_rehashed_default_bool_does_not_equal_numeric_zero(tmp_path, small_bundle):
    c, original = small_bundle
    out = tmp_path/'copy'
    shutil.copytree(original, out)
    path = next(out.rglob('complete.json'))
    done = json.loads(path.read_text())
    rel = next(k for k in done['hashes'] if k.endswith('effective_config.json'))
    config = path.parent/rel
    params = json.loads(config.read_text())
    assert params['asymmetric_fee_slope'] == 0.
    params['asymmetric_fee_slope'] = False
    config.write_text(json.dumps(params))
    done['hashes'][rel] = hashlib.sha256(config.read_bytes()).hexdigest()
    path.write_text(json.dumps(done))
    with pytest.raises(ValueError, match='configuration'):
        b.verify_benchmark(out, c)


def test_context_volumes_and_routing_follow_each_exported_window(small_bundle):
    c, out = small_bundle
    base, seeds = b._frozen_base(out, c['source_scenario'])
    policy, overrides = next(iter(b._policies(c).items()))
    seed = c['calibration_seeds'][0]
    rows, _ = b._read_run(out, c, base, seeds, 'calibration', 'Model0', policy, seed, overrides)
    home = b._run_path(out, 'calibration', 'Model0', policy, seed)
    done = json.loads((home/'complete.json').read_text())
    ledger = json.loads((home/done['attempt']/'ledger.json').read_text())
    native = json.loads((home/done['attempt']/'native.json').read_text())
    for row in rows:
        a = row['start_block']
        assert row['gross_input_value_y'] == sum(e['gross_input_value_y'] for e in ledger['paid'] if e['block'] >= a)
        assert row['smart_dex_execs'] == sum(native['smart_router_dex_exec_count'][a:])
        assert row['smart_cex_execs'] == sum(native['smart_router_cex_exec_count'][a:])
        assert row['mean_fee'] == pytest.approx(np.mean(native['fee_series'][a:]))


@pytest.mark.parametrize('corruption', ['market', 'horizon', 'scope', 'spec', 'market_count', 'domain_hash'])
def test_rehashed_incomplete_or_wrong_rng_receipts_rejected(tmp_path, small_bundle, corruption):
    c, original = small_bundle
    out = tmp_path/'copy'
    shutil.copytree(original, out)
    for path in out.rglob('complete.json'):
        done = json.loads(path.read_text())
        rel = next(k for k in done['hashes'] if k.endswith('rng_receipt.json'))
        receipt_path = path.parent/rel
        receipt = json.loads(receipt_path.read_text())
        if corruption == 'market':
            receipt['domains'].pop('market')
        elif corruption == 'horizon':
            receipt['completed_blocks'] = 0
        elif corruption == 'scope':
            receipt['shared_exogenous_domains'] = []
        elif corruption == 'spec':
            receipt['effective_exogenous_spec']['cex_heston_theta'] = .01
        elif corruption == 'market_count':
            receipt['domains']['market']['draws'] = 1
        else:
            receipt['domains']['market']['sha256'] = 'not-a-hash'
        receipt_path.write_text(json.dumps(receipt))
        done['hashes'][rel] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
        path.write_text(json.dumps(done))
    with pytest.raises(ValueError, match='RNG'):
        b.verify_benchmark(out, c)


@pytest.mark.parametrize('artifact', ['core/uniswapv3_pool.py', 'scripts/run.py',
                                    'scripts/analysis/benchmark_fees.py'])
def test_required_source_cannot_be_removed_from_manifest_and_snapshot(tmp_path, small_bundle, artifact):
    c, original = small_bundle
    out = tmp_path/'copy'
    shutil.copytree(original, out)
    m = json.loads((out/'manifest.json').read_text())
    m['source_hashes'].pop(artifact)
    (out/'source_snapshot'/artifact).unlink()
    (out/'manifest.json').write_text(json.dumps(m))
    with pytest.raises(ValueError, match='source'):
        b.verify_benchmark(out, c)


@pytest.mark.parametrize('item', ['design.yml', 'evaluation_plan.json', 'calibration_plan',
                                'evaluation_plan_rule', 'selection_before_evaluation'])
def test_missing_or_wrong_frozen_design_plan_is_rejected(tmp_path, small_bundle, item):
    c, original = small_bundle
    out = tmp_path/'copy'
    shutil.copytree(original, out)
    if item.endswith(('.yml', '.json')):
        (out/item).unlink()
    else:
        path = out/'manifest.json'
        m = json.loads(path.read_text())
        m[item] = False if item == 'selection_before_evaluation' else {}
        path.write_text(json.dumps(m))
    with pytest.raises(ValueError, match='plan|design'):
        b.verify_benchmark(out, c)


def test_resume_does_not_recreate_or_overwrite_evaluation_lock(tmp_path, small_bundle):
    c, original = small_bundle
    out = tmp_path/'copy'
    shutil.copytree(original, out)
    plan = out/'evaluation_plan.json'
    before = '{}\n'
    plan.write_text(before)
    with pytest.raises(ValueError, match='plan'):
        b.run_benchmark(c, out, resume=True)
    assert plan.read_text() == before
    plan.unlink()
    with pytest.raises(ValueError, match='plan'):
        b.run_benchmark(c, out, resume=True)


def test_routing_differences_remain_undefined_if_any_paired_denominator_is_zero():
    rows = [dict(model='Model1', cohort='ordinary', seed=s, policy=p, smart_dex_share=value)
            for s, a, z in [(1, None, .5), (2, .2, .1)]
            for p, value in [('volatility_dex', a), ('static', z)]]
    result = b.paired_summary(rows, 'Model1', 'ordinary', 'volatility_dex', 'static', 'smart_dex_share')
    assert result['mean_difference'] is None
    assert result['n'] == 2
    assert result['available_pairs'] == 1
    assert result['status'] == 'undefined_pair_no_complete_case_selection'
