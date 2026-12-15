"""Long authorization and shared-reference estimators; no long simulations."""
import json
import math
import shutil
import statistics
from copy import deepcopy

import pytest
import yaml

from scripts.analysis import elastic_demand as e


def design():
    return dict(schema_version=1, scope='long_13000_3000_v1', model='Model1', noise_share=.5,
                policies=list(e.POLICIES), sensitivities=list(e.SENSITIVITIES),
                seeds=[1201, 1202, 1203], blocks=13000, start_block=3000, workers=10,
                baseline=e.BASELINE)


def jobs():
    return [dict(model='Model1', policy=p, sensitivity=s, seed=seed)
            for p in e.POLICIES for s in e.SENSITIVITIES for seed in [1201, 1202, 1203]
            if p != 'static_1bps' or s == 'zero']


def toy():
    # Deliberately seed-varying references prevent cross-seed or pooled pairing.
    levels = {'toxicity': [[10, 20, 40], [14, 26, 50], [7, 17, 36]],
              'matched_toxicity': [[3, 8, 12], [6, 11, 18], [5, 9, 15]],
              'static_1bps': [[2, 7, 13]]}
    return [job | dict(estimator='analysis_window', cohort='ordinary',
                      **{m: levels[job['policy']][list(e.SENSITIVITIES).index(job['sensitivity'])]
                         [job['seed']-1201] for m in e.METRICS}) for job in jobs()]


def test_exact_long21_plan_yaml_parameters_and_paths(tmp_path):
    c = design()
    assert e.plan(c) == jobs()
    assert yaml.safe_load((e.ROOT/'configs/experiments/jedc_A06b_elastic_long_v1.yml').read_text()) == c
    assert 'configs/experiments/jedc_A06b_elastic_long_v1.yml' in e._sources()
    frozen, base, _, _ = e.historical_inputs(e.ROOT/e.BASELINE)
    assert len({e._home(tmp_path, job) for job in jobs()}) == 21
    for job in jobs():
        p = e.parameters(c, base, frozen, job)
        assert p['T'] == 13000 and p['seed'] == job['seed']
        assert p['p_jit'] == p['N_jit'] == 0
        assert p['noise_fee_kappa'] == e.SENSITIVITIES[job['sensitivity']]
        assert p['smart_trades_per_second'] == p['noise_trades_per_second'] == .16
    with pytest.raises(ValueError):
        e.parameters(c, base, frozen, jobs()[-1] | {'sensitivity': 'half_at_10bps'})
    for job in jobs():
        home = e._home(tmp_path, job)
        home.mkdir(parents=True)
        (home/'complete.json').write_text('{}')
    e._matrix(tmp_path, c)
    extra = e._home(tmp_path, jobs()[-1] | {'sensitivity': 'half_at_10bps'})
    extra.mkdir(parents=True)
    (extra/'complete.json').write_text('{}')
    with pytest.raises(ValueError):
        e._matrix(tmp_path, c)


@pytest.mark.parametrize('key,value', [('scope', 'long_13000_3000_v2'), ('blocks', 8),
    ('start_block', 1), ('workers', 2), ('workers', True), ('seeds', [1109]),
    ('seeds', [1201., 1202, 1203]), ('seeds', [1201, 1201, 1203]), ('model', 'Model0')])
def test_long_gate_rejects_every_unauthorized_variant(key, value):
    with pytest.raises(ValueError):
        e.validate_design(design() | {key: value})


def test_three_seed_shared_reference_stats_are_not_fabricated():
    rows = toy()
    original = deepcopy(rows)
    tables = dict(e.contrast_tables(rows, design()['seeds'], deduplicate_static=True))
    assert rows == original and len(rows) == 21
    assert len({(r['policy'], r['sensitivity'], r['seed']) for r in rows}) == 21
    adv = {(r['reference_policy'], r['sensitivity'], r['contrast']): r
           for r in tables['paired_advantage.csv'] if r['metric'] == 'H_y'}
    expected = {
        ('matched_toxicity', 'zero'): ([7, 12, 28], [0, 0, 0]),
        ('matched_toxicity', 'half_at_10bps'): ([8, 15, 32], [1, 3, 4]),
        ('matched_toxicity', 'tenth_at_10bps'): ([2, 8, 21], [-5, -4, -7]),
        ('static_1bps', 'zero'): ([8, 13, 27], [0, 0, 0]),
        ('static_1bps', 'half_at_10bps'): ([12, 19, 37], [4, 6, 10]),
        ('static_1bps', 'tenth_at_10bps'): ([5, 10, 23], [-3, -3, -4]),
    }
    for (ref, sensitivity), (g, delta) in expected.items():
        for contrast, values in [('advantage', g), ('change_in_advantage', delta)]:
            r = adv[ref, sensitivity, contrast]
            assert r['n'] == 3 and r['ddof'] == 1
            assert r['mean'] == pytest.approx(statistics.mean(values))
            assert r['SD'] == pytest.approx(statistics.stdev(values))
            assert r['MCSE'] == pytest.approx(statistics.stdev(values)/math.sqrt(3))
            assert r['reference_reused'] == (ref == 'static_1bps' and sensitivity != 'zero')
            assert r['source_sensitivity'] == ('zero' if ref == 'static_1bps' else sensitivity)
    for r in tables['summary.csv']:
        assert r['n'] == 3
        if r['policy'] == 'static_1bps':
            assert r['mean'] == pytest.approx(statistics.mean([2, 7, 13]))
            assert r['source_sensitivity'] == 'zero'
            assert r['reference_reused'] == (r['sensitivity'] != 'zero')


@pytest.mark.parametrize('mode', ['duplicate', 'missing', 'fake_static', 'null'])
def test_shared_reference_matrix_and_null_coverage(mode):
    rows = toy()
    if mode == 'duplicate':
        rows.append(rows[0])
    elif mode == 'missing':
        rows.pop()
    elif mode == 'fake_static':
        rows.append(rows[-1] | {'sensitivity': 'half_at_10bps'})
    else:
        next(r for r in rows if r['policy'] == 'static_1bps' and r['seed'] == 1202)['H_y'] = None
        tables = dict(e.contrast_tables(rows, design()['seeds'], deduplicate_static=True))
        affected = [r for r in tables['paired_advantage.csv']
                    if r['reference_policy'] == 'static_1bps' and r['metric'] == 'H_y']
        assert all(r['n'] == 3 and r['available'] == 2 and r['mean'] is None
                   and r['SD'] is None and r['MCSE'] is None for r in affected)
        assert all(r['n'] == 3 for r in tables['paired_advantage.csv']
                   if r['reference_policy'] == 'matched_toxicity')
        return
    with pytest.raises(ValueError):
        e.contrast_tables(rows, design()['seeds'], deduplicate_static=True)


@pytest.mark.parametrize('seeds', [[1201, 1201, 1202, 1203], [1201, 1202, 1203]*3])
def test_shared_reference_does_not_count_duplicated_seed_ids(seeds):
    with pytest.raises(ValueError, match='seed'):
        e.contrast_tables(toy(), seeds, deduplicate_static=True)


@pytest.mark.parametrize('seeds', [[1201], [1201, 1202]])
def test_deduplicated_contract_requires_three_seeds_and_21_cells(seeds):
    with pytest.raises(ValueError, match='21|three'):
        e.contrast_tables([r for r in toy() if r['seed'] in seeds], seeds,
                          deduplicate_static=True)


def test_long_preflight_and_context_snapshot_without_simulation(tmp_path, monkeypatch):
    c = design()
    root = tmp_path/'long-no-simulation'
    monkeypatch.setattr(e.d, 'observe', lambda *a, **k: pytest.fail('no long simulation authorized in tests'))
    preflight = e.preflight(c, root)
    assert preflight['jobs'] == jobs() and not root.exists()
    e._initialize(root, c)
    context = e._context(root, c)
    assert context[0] == c and not (root/'runs').exists()
    manifest = json.loads((root/'manifest.json').read_text())
    assert manifest['jobs'] == jobs() and len(manifest['jobs']) == 21
    assert manifest['historical_producer_equals_current'] is False
    assert manifest['source_hashes'] == e._producer_hashes()
    (root/'source_snapshot/configs/experiments/jedc_A06b_elastic_long_v1.yml').write_text('tampered')
    with pytest.raises(ValueError, match='snapshot'):
        e._context(root, c)


def test_historical_pilot_is_pinned_copied_and_not_current_verified(tmp_path, monkeypatch):
    monkeypatch.setattr(e, 'verify', lambda *a, **k: pytest.fail('old producer cannot use current verifier'))
    current = e.historical_inputs(e.ROOT/e.BASELINE)
    evidence = current[3]
    assert evidence['fresh_long_seeds'] == [1201, 1202, 1203]
    assert evidence['pilot_seed'] == 1109
    assert evidence['pilot_validation_scope'] == 'retained_pinned_provenance_not_current_producer'
    hashes = evidence['artifact_hashes']
    pilot = 'abm_results/scenarios/jedc_revision_A06b_elastic/pilot_200_40_v1/'
    assert sum(rel.startswith(pilot) for rel in hashes) == 222
    for rel in hashes:
        dest = tmp_path/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(e.ROOT/rel, dest)
    assert e.historical_inputs(tmp_path/e.BASELINE) == current
    target = tmp_path/pilot/'summary.csv'
    target.write_bytes(target.read_bytes()+b'changed')
    with pytest.raises(ValueError):
        e.historical_inputs(tmp_path/e.BASELINE)


def test_collect_groups_coupling_by_seed_and_reports_actual_rows(tmp_path, monkeypatch):
    c = design()
    # Pure collection fixture: different seeds MUST have different domain hashes.
    def result(args):
        job = args[5]
        rows = [r | {'cohort': cohort, 'estimator': estimator}
                for r in toy() if all(r[k] == job[k] for k in job)
                for cohort in ['ordinary', 'active', 'passive', 'jit', 'narrow', 'total']
                for estimator in ['analysis_window', 'lifetime_final']]
        receipt = {'domains': {domain: str(job['seed']) for domain in e.COUPLED}}
        return rows, [], [], [], receipt, []
    monkeypatch.setattr(e, '_job', result)
    for job in jobs():
        home = e._home(tmp_path, job)
        home.mkdir(parents=True)
        (home/'rng_receipt.json').write_text(json.dumps({'domains': {'market': str(job['seed'])}}))
        for name in ['native.json', 'ledger.json', 'draws.json', 'funnel.json']:
            (home/name).write_text(str(job['seed']))
    tables, metadata = e._collect(tmp_path, (c, {}, {}, 0, {}), False)
    assert len(dict(tables)['replicas.csv']) == metadata['replica_rows'] == 252
    assert metadata['runs'] == 21 and metadata['independent_seeds'] == 3
    assert metadata['long_campaign_run'] and not metadata['economic_pilot_run']
    assert metadata['static_1bps_invariant']
    assert metadata['static_1bps_invariance_evidence'] == (
        'retained_pilot_three_kappa_plus_single_zero_reference_per_long_seed')
    assert metadata['uncertainty'] == 'paired_seed_level_N3_SD_ddof1_MCSE_not_economic_closure'
    # Within-seed mismatch must still fail.
    def broken(args):
        out = result(args)
        if args[5] == jobs()[1]:
            out[4]['domains']['market'] = 'wrong'
        return out
    monkeypatch.setattr(e, '_job', broken)
    with pytest.raises(ValueError, match='Shared exogenous'):
        e._collect(tmp_path, (c, {}, {}, 0, {}), False)


def test_actual_old_nine_cell_short_smoke_remains_compatible(tmp_path):
    c = design() | dict(scope='technical_smoke', blocks=2, start_block=1, workers=1, seeds=[1109])
    out = tmp_path/'short-only'
    result = e.run(c, out)
    assert result['runs'] == 9 and not result['long_campaign_run']
    assert result['static_1bps_invariant'] and result['accounting_verified']
    assert e.verify(out, c) == result
