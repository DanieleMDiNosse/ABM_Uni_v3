"""A07 keeps controls fixed and treats JIT as an explicit paired environment."""
import importlib
import importlib.util
import json
import random
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


def api():
    assert importlib.util.find_spec('scripts.analysis.jit_counterfactuals') is not None
    return importlib.import_module('scripts.analysis.jit_counterfactuals')


def design():
    return dict(schema_version=1, scope='technical_smoke', model='Model1', noise_share=.5,
                policies=['toxicity', 'matched_toxicity', 'static_100bps'],
                environments=['off', 'on'], seeds=[1009], blocks=4, start_block=1, workers=1,
                baseline='abm_results/scenarios/jedc_revision_A05_benchmarks/long_13000_3000_parallel8_v1')


def test_a07_builder_retains_all_nonintervention_parameters():
    j = api()
    c = design()
    j.validate_design(c)
    frozen = {'Model1': dict(selected_static='static_100bps', matched_fees={'toxicity': .0005572202735677404})}
    jobs = j.plan(c)
    assert len(jobs) == 6
    base = dict(sentinel='unchanged', liquidity_perc_jit=.9, jit_flash_loan_fee=.0001)
    for policy in c['policies']:
        pair = [j.parameters(c, base, frozen, next(x for x in jobs if x['policy'] == policy and x['jit'] == env))
                for env in ['off', 'on']]
        changed = {key for key in pair[0] if pair[0][key] != pair[1][key]}
        assert changed == {'p_jit', 'N_jit'}
        assert (pair[0]['p_jit'], pair[0]['N_jit']) == (0., 0)
        assert (pair[1]['p_jit'], pair[1]['N_jit']) == (1., 3)
        assert pair[1]['sentinel'] == 'unchanged' and pair[1]['passive_lp_share'] == .5
        assert pair[1]['smart_trades_per_second'] == pair[1]['noise_trades_per_second'] == .16
        assert 'total_jit_trades_executed' in pair[1]['record_keys']
        if policy == 'matched_toxicity':
            assert pair[1]['f0'] == pair[1]['f_min'] == pair[1]['f_max'] == frozen['Model1']['matched_fees']['toxicity']


@pytest.mark.parametrize('key,value', [
    ('model', 'Model0'), ('noise_share', True), ('noise_share', .25), ('schema_version', True),
    ('blocks', True), ('blocks', 201), ('start_block', -1), ('workers', True),
    ('seeds', [True]), ('seeds', [710]), ('seeds', [910]), ('seeds', [1009, 1009]),
    ('environments', ['on']), ('policies', ['toxicity']), ('scope', 'long'),
])
def test_a07_design_rejects_unapproved_or_ambiguous_inputs(key, value):
    c = design()
    c[key] = value
    with pytest.raises(ValueError):
        api().validate_design(c)


def test_long_gate_is_not_opened_by_technical_config():
    c = design() | dict(scope='long_13000_3000_v1', blocks=13000, start_block=3000, seeds=[1010, 1011, 1012])
    with pytest.raises(ValueError, match='authoriz'):
        api().validate_design(c)


def pilot_design():
    return design() | dict(scope='pilot_200_40_v1', blocks=200, start_block=40, workers=2)


def test_authorized_pilot_exact_matrix_horizon_and_label():
    j = api()
    c = pilot_design()
    assert j.validate_design(c) == j.ROOT/j.BASELINE
    jobs = j.plan(c)
    assert len(jobs) == 6 and {x['seed'] for x in jobs} == {1009}
    frozen, base, _, _ = j.historical_inputs(j.ROOT/j.BASELINE)
    for job in jobs:
        params = j.parameters(c, base, frozen, job)
        assert params['T'] == 200 and params['skip_step'] == 40
        assert params['cex_heston_substeps'] == 128 and params['rng_protocol'] == 'indexed_v1'
    assert j._scope_metadata(c) == dict(scope='A07_bounded_pilot_not_long_economic_evidence',
                                      economic_pilot_run=True, long_campaign_run=False)
    assert j._scope_metadata(design()) == dict(scope='A07_technical_smoke_not_economic_evidence',
                                              economic_pilot_run=False, long_campaign_run=False)


@pytest.mark.parametrize('key,value', [
    ('blocks', True), ('blocks', 199), ('blocks', 201), ('start_block', 39),
    ('start_block', True), ('workers', 1), ('workers', True), ('workers', 8),
    ('seeds', [1010]), ('seeds', [1009, 1010]), ('model', 'Model0'), ('noise_share', .25),
])
def test_pilot_authorization_does_not_expand_design(key, value):
    c = pilot_design() | {key: value}
    with pytest.raises(ValueError):
        api().validate_design(c)


def test_scopes_cannot_relabel_other_horizons():
    j = api()
    with pytest.raises(ValueError):
        j.validate_design(design() | dict(scope='pilot_200_40_v1'))
    with pytest.raises(ValueError, match='authoriz'):
        j.validate_design(pilot_design() | dict(scope='long_13000_3000_v1'))


def long_design() -> dict:
    return design() | dict(scope='long_13000_3000_v1', blocks=13000, start_block=3000,
                           seeds=[1010, 1011, 1012], workers=2)


def test_authorized_long_exact_eighteen_cell_matrix_and_metadata():
    j = api()
    c = long_design()
    assert j.validate_design(c) == j.ROOT/j.BASELINE
    jobs = j.plan(c)
    assert len(jobs) == len({(x['policy'], x['jit'], x['seed']) for x in jobs}) == 18
    assert {x['seed'] for x in jobs} == {1010, 1011, 1012}
    assert j._scope_metadata(c) == dict(scope='A07_long_evaluation_not_reviewed_economic_closure',
                                      economic_pilot_run=False, long_campaign_run=True)
    frozen, base, _, _ = j.historical_inputs(j.ROOT/j.BASELINE)
    for policy in c['policies']:
        for seed in c['seeds']:
            pair = [j.parameters(c, base, frozen, next(x for x in jobs
                    if x['policy'] == policy and x['seed'] == seed and x['jit'] == env))
                    for env in ['off', 'on']]
            assert {k for k in pair[0] if pair[0][k] != pair[1][k]} == {'p_jit', 'N_jit'}
            assert pair[0]['T'] == 13000 and pair[0]['skip_step'] == 3000
            assert pair[1]['N_jit'] == 3 and pair[1]['p_jit'] == 1.
            assert pair[0]['cex_heston_substeps'] == 128 and pair[0]['rng_protocol'] == 'indexed_v1'


@pytest.mark.parametrize('key,value', [
    ('blocks', 13001), ('blocks', True), ('blocks', 200), ('start_block', 2999),
    ('start_block', True), ('workers', 1), ('workers', True), ('workers', 8),
    ('seeds', [1009, 1011, 1012]), ('seeds', [1010]), ('seeds', [1010, 1010, 1012]),
    ('seeds', [1010., 1011, 1012]), ('seeds', [1012, 1011, 1010]),
    ('model', 'Model0'), ('noise_share', .25), ('scope', 'long'),
])
def test_long_authorization_remains_an_exact_frozen_design(key, value):
    with pytest.raises(ValueError):
        api().validate_design(long_design() | {key: value})


def test_historical_controls_bridge_is_explicit_and_readonly():
    j = api()
    origin = j.ROOT/design()['baseline']
    before = j.sha(origin/'manifest.json')
    frozen, base, seed_count, evidence = j.historical_inputs(origin)
    assert frozen['Model1']['matched_fees']['toxicity'] == .0005572202735677404
    assert frozen['Model1']['selected_static'] == 'static_100bps'
    assert base['p_jit'] == base['N_jit'] == 0 and seed_count > 0
    assert evidence['historical_producer_equals_current'] is False
    assert evidence['no_refit'] is True
    a06base = j.A06+'/baseline/'
    assert len([name for name in evidence['artifact_hashes'] if name.startswith(a06base)]) == 22
    assert j.A06+'/verification.json' in evidence['artifact_hashes']
    assert j.sha(origin/'manifest.json') == before


def test_historical_bridge_rejects_rehashed_unknown_archive(tmp_path):
    j = api()
    (tmp_path/'manifest.json').write_text('{}')
    with pytest.raises(ValueError, match='historical|identity|pin'):
        j.historical_inputs(tmp_path)


@pytest.mark.parametrize('workers', [1, 2])
def test_real_six_cell_compute_verify_and_readonly_resume(tmp_path, workers):
    j = api()
    c = design() | dict(workers=workers)
    out = tmp_path/'technical'
    result = j.run(c, out)
    assert result['runs'] == 6 and result['scope'] == 'A07_technical_smoke_not_economic_evidence'
    assert result['cross_environment_exogenous_coupling'] is True
    assert 'jit' in result['cell_identity_axes']
    markers = list(out.glob('runs/Model1/*/*/seed1009/complete.json'))
    assert len(markers) == 6
    before = {str(f.relative_to(out)): (j.sha(f), f.stat().st_mtime_ns)
              for f in out.rglob('*') if f.is_file()}
    assert j.verify(out, c) == result
    assert j.run(c, out, resume=True) == result
    after = {str(f.relative_to(out)): (j.sha(f), f.stat().st_mtime_ns)
             for f in out.rglob('*') if f.is_file()}
    assert before == after
    assert (out/'erosion_replicas.csv').is_file()
    changed = deepcopy(c) | dict(seed=999)
    with pytest.raises(ValueError):
        j.run(changed, out, resume=True)


@pytest.mark.parametrize('env', ['off', 'on'])
def test_passive_observer_and_indexed_audit_do_not_change_jit_native_ledger_or_rng(tmp_path, env):
    from scripts.analysis import demand_mix as d
    from scripts.analysis.benchmark_fees import load_simulation_parameters, simulate

    j = api()
    _, base = load_simulation_parameters(Path('configs/scenarios/jedc_jit_atomic_smoke_v1.yml'), simulate)
    params = base | dict(T=6, record_keys=None, light_mode=False, p_jit=float(env == 'on'),
                         N_jit=3 if env == 'on' else 0, seed=10)
    np.random.seed(38)
    random.seed(38)
    plain = simulate(**(params | dict(results_root=str(tmp_path/'plain'))))
    py_state, np_state = random.getstate(), np.random.get_state()
    np.random.seed(38)
    random.seed(38)
    observed, draws, funnel = d.observe(params | dict(results_root=str(tmp_path/'observed')))
    assert random.getstate() == py_state
    now = np.random.get_state()
    assert now[0] == np_state[0] and now[2:] == np_state[2:]
    np.testing.assert_array_equal(now[1], np_state[1])
    for key in j.NATIVE:
        np.testing.assert_equal(plain[key], observed[key])
    ledger = json.loads(Path(observed['accounting']['path']).read_text())
    assert ledger == json.loads(Path(plain['accounting']['path']).read_text())
    from core.accounting import verify_accounting as legacy_audit
    from core.accounting_indexed import verify_accounting as indexed_audit

    assert legacy_audit(ledger) == indexed_audit(ledger)
    d.check_funnel(funnel, draws, observed, params)
    if env == 'on':
        assert observed['total_jit_trades_executed'] > 0
        np.testing.assert_equal(plain['jiter_wallet_series'], observed['jiter_wallet_series'])
        np.testing.assert_equal(plain['jiter_wealth_series'], observed['jiter_wealth_series'])
        np.testing.assert_equal(plain['jiter_position_value_series'], [0.]*params['T'])
        assert {r['fees0'] > 0 for r in ledger['transfers'] if r['cohort'] == 'jit'} == {False, True}
        assert any(r['fees1'] > 0 for r in ledger['transfers'] if r['cohort'] == 'jit')


def test_scientific_failure_cannot_publish_cell_completion(tmp_path, monkeypatch):
    j = api()
    c = design()
    out = tmp_path/'failed'
    def reject(*args, **kwargs):
        raise ValueError('injected scientific audit failure')
    monkeypatch.setattr(j, '_validate_raw', reject)
    with pytest.raises(ValueError, match='injected scientific'):
        j.run(c, out)
    assert not list(out.glob('runs/**/complete.json'))
    assert not (out/'verification.json').exists()


def test_rehashed_cell_swap_is_not_valid_evidence(tmp_path):
    j = api()
    c = design()
    out = tmp_path/'corrupt'
    j.run(c, out)
    marker = next(out.glob('runs/Model1/on/*/seed1009/complete.json'))
    config = marker.parent/'effective_config.json'
    params = json.loads(config.read_text())
    params['p_jit'] = 0.
    params['N_jit'] = 0
    config.write_text(json.dumps(params))
    done = json.loads(marker.read_text())
    done['hashes']['effective_config.json'] = j.sha(config)
    marker.write_text(json.dumps(done))
    with pytest.raises(ValueError, match='configuration'):
        j.verify(out)


def test_bridge_checks_nonfee_baseline_dependencies_in_the_retained_copy(tmp_path):
    j = api()
    evidence = j.historical_inputs(j.ROOT/j.BASELINE)[3]
    for rel in evidence['artifact_hashes']:
        target = tmp_path/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(j.ROOT/rel, target)
    source = tmp_path/j.A06/'baseline/source_snapshot/core/agents.py'
    assert source.exists()
    source.write_text(source.read_text()+'\n# altered historical dependency\n')
    with pytest.raises(ValueError, match='Historical|baseline'):
        j.historical_inputs(tmp_path/j.BASELINE)


def test_source_drift_after_simulation_blocks_publication(tmp_path, monkeypatch):
    j = api()
    original = j.d.observe
    hashes = j._producer_hashes
    drifted = False
    def observe(params):
        nonlocal drifted
        out = original(params)
        drifted = True
        return out
    def current():
        return hashes() | ({'core/jit.py': '0'*64} if drifted else {})
    monkeypatch.setattr(j.d, 'observe', observe)
    monkeypatch.setattr(j, '_producer_hashes', current)
    out = tmp_path/'drift'
    with pytest.raises(ValueError, match='drift'):
        j.run(design(), out)
    assert not list(out.glob('runs/**/complete.json'))
    assert not (out/'verification.json').exists()


@pytest.mark.parametrize('boundary', ['manifest.json', 'complete.json'])
def test_interrupted_initialization_or_marker_write_can_retry_safely(tmp_path, monkeypatch, boundary):
    j = api()
    write = j.b._write
    def fail(path, payload):
        if Path(path).name == boundary:
            raise OSError('injected publication failure')
        return write(path, payload)
    out = tmp_path/'recovery'
    with monkeypatch.context() as m:
        m.setattr(j.b, '_write', fail)
        with pytest.raises(OSError, match='injected publication'):
            j.run(design(), out)
    if boundary == 'manifest.json':
        assert not out.exists()
    assert not list(out.glob('runs/**/complete.json'))
    result = j.run(design(), out, resume=True)
    assert result['runs'] == 6 and j.verify(out) == result


@pytest.mark.parametrize('table_name', ['replicas.csv', 'erosion_summary.csv'])
def test_interrupted_aggregate_csv_publication_reuses_all_six_cells(tmp_path, monkeypatch, table_name):
    j = api()
    writer = j.write_replica_csv
    def interrupted(path, rows):
        if Path(path).name == table_name:
            Path(path).write_text('model,q,policy\n')
            raise OSError('injected aggregate CSV interruption')
        return writer(path, rows)
    out = tmp_path/'csv_recovery'
    with monkeypatch.context() as m:
        m.setattr(j, 'write_replica_csv', interrupted)
        with pytest.raises(OSError, match='aggregate CSV'):
            j.run(design(), out)
    markers = list(out.glob('runs/**/complete.json'))
    assert len(markers) == 6
    assert not (out/'verification.json').exists()
    assert not (out/table_name).exists()
    before = {str(f): (j.sha(f), f.stat().st_mtime_ns) for m in markers for f in m.parent.rglob('*') if f.is_file()}
    def forbidden(params):
        pytest.fail('CSV publication recovery must not resimulate a completed cell')
    with monkeypatch.context() as m:
        m.setattr(j.d, 'observe', forbidden)
        result = j.run(design(), out, resume=True)
        assert j.verify(out) == result
    assert all((j.sha(Path(f)), Path(f).stat().st_mtime_ns) == value for f, value in before.items())


@pytest.mark.parametrize('redirect', ['runs', 'parent', 'cell', 'artifact'])
def test_external_symlinks_are_rejected_before_verification_or_resume_writes(tmp_path, redirect):
    j = api()
    out, outside = tmp_path/'confined', tmp_path/'external'
    j.run(design(), out)
    outside.mkdir()
    target = {'runs': out/'runs', 'parent': out/'runs/Model1/off',
              'cell': out/'runs/Model1/off/toxicity/seed1009',
              'artifact': out/'runs/Model1/off/toxicity/seed1009/ledger.json'}[redirect]
    moved = outside/'retained'
    shutil.move(target, moved)
    target.symlink_to(moved, target_is_directory=moved.is_dir())
    if redirect == 'runs':
        # The original bug also published a missing cell outside the bundle.
        shutil.move(moved/'Model1/off/toxicity/seed1009', outside/'saved_cell')
    before = {str(f): (j.sha(f), f.stat().st_mtime_ns) for f in outside.rglob('*') if f.is_file()}
    with pytest.raises(ValueError, match='outside root'):
        j.verify(out)
    with pytest.raises(ValueError, match='outside root'):
        j.run(design(), out, resume=True)
    after = {str(f): (j.sha(f), f.stat().st_mtime_ns) for f in outside.rglob('*') if f.is_file()}
    assert after == before
