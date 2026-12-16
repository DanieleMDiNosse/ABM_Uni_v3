"""Owned A06b tests: exact authorization, audited smoke, immutable reuse."""
import importlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


def api():
    assert importlib.util.find_spec('scripts.analysis.elastic_demand') is not None, 'A06b driver missing'
    return importlib.import_module('scripts.analysis.elastic_demand')


def design():
    return dict(schema_version=1, scope='technical_smoke', model='Model1', noise_share=.5,
                policies=['toxicity', 'matched_toxicity', 'static_1bps'],
                sensitivities=['zero', 'half_at_10bps', 'tenth_at_10bps'], seeds=[1109],
                blocks=4, start_block=1, workers=1,
                baseline='abm_results/scenarios/jedc_revision_A05_benchmarks/long_13000_3000_parallel8_v1')


def test_exact_nine_jobs_and_parameters():
    e = api()
    c = design()
    frozen, base, _, _ = e.historical_inputs(e.ROOT/e.BASELINE)
    jobs = e.plan(c)
    assert len(jobs) == len({(j['model'], j['policy'], j['sensitivity'], j['seed']) for j in jobs}) == 9
    for job in jobs:
        p = e.parameters(c, base, frozen, job)
        assert p['noise_fee_kappa'] == e.SENSITIVITIES[job['sensitivity']]
        assert p['p_jit'] == p['N_jit'] == 0
        assert p['smart_trades_per_second'] == p['noise_trades_per_second'] == .16
        assert p['passive_lp_share'] == .5 and p['T'] == 4
        assert 'noise_arrival_rate_series' in p['record_keys']
        assert p['cex_heston_substeps'] == base['cex_heston_substeps'] == 128
        if job['policy'] == 'matched_toxicity':
            assert p['f0'] == p['f_min'] == p['f_max'] == .0005572202735677404
        if job['policy'] == 'static_1bps':
            assert p['f0'] == .0001
    assert 'core/noise_demand.py' in e._sources()
    assert 'scripts/analysis/elastic_demand.py' in e._sources()
    bad = jobs[0] | {'extra': 1}
    with pytest.raises(ValueError):
        e.parameters(c, base, frozen, bad)


@pytest.mark.parametrize('key,value', [
    ('schema_version', True), ('scope', 'long_13000_3000_v1'), ('scope', 'pilot_only'),
    ('blocks', True), ('blocks', 9), ('blocks', 200), ('start_block', 0), ('start_block', 2),
    ('workers', True), ('workers', 3), ('model', 'Model0'), ('noise_share', True),
    ('noise_share', .25), ('seeds', [1009]), ('seeds', [1109.]), ('seeds', [1109, 1110]),
    ('policies', ['static_100bps']), ('sensitivities', ['zero']), ('extra', None),
])
def test_reject_unapproved_scope_and_fields(key, value):
    with pytest.raises(ValueError):
        api().validate_design(design() | {key: value})


def test_yaml_is_exact_authorized_pilot():
    e = api()
    c = yaml.safe_load((e.ROOT/'configs/experiments/jedc_A06b_elastic_pilot_v1.yml').read_text())
    assert c == design() | dict(scope='pilot_200_40_v1', blocks=200, start_block=40, workers=2)
    e.validate_design(c)
    for key, value in [('blocks', 199), ('start_block', 1), ('workers', 1), ('seeds', [1110])]:
        with pytest.raises(ValueError):
            e.validate_design(c | {key: value})


def test_preflight_is_read_only_and_fresh(tmp_path):
    e = api()
    out = tmp_path/'never-created'
    result = e.preflight(design(), out)
    assert not out.exists() and list(tmp_path.iterdir()) == []
    assert result['jobs'] == e.plan(design())
    assert result['historical']['parameter_migration'] == {
        'noise_fee_kappa': 0,
        'external_impact_scale': 1,
        'noise_demand_mode': 'fee_only',
    }
    assert result['historical']['fresh_seed'] == 1109
    assert result['historical']['a07_reserved_seeds'] == [1009, 1010, 1011, 1012]


def test_pairing_uses_seed_unit_and_null_singleton_uncertainty():
    e = api()
    rows = [job | dict(estimator='analysis_window', cohort='ordinary',
                      **{m: float(i) for m in e.METRICS}) for i, job in enumerate(e.plan(design()))]
    tables = dict(e.contrast_tables(rows, [1109]))
    for name in ['paired_policy.csv', 'paired_sensitivity.csv', 'summary.csv']:
        assert tables[name]
        for row in tables[name]:
            assert row['n'] == 1 and row['SD'] is None and row['MCSE'] is None
    with pytest.raises(ValueError):
        e.contrast_tables(rows + [rows[0]], [1109])
    with pytest.raises(ValueError):
        e.contrast_tables(rows[:-1], [1109])


@pytest.fixture(scope='module')
def smoke(tmp_path_factory):
    e = api()
    out = tmp_path_factory.mktemp('a06b')/'smoke'
    result = e.run(design(), out)
    return out, result


def snapshot(root):
    return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in root.rglob('*') if p.is_file()}


def test_real_nine_cell_smoke_verification_and_read_only_resume(smoke):
    e = api()
    out, result = smoke
    assert result['runs'] == 9 and result['accounting_verified'] is True
    assert result['static_1bps_invariant'] is True
    assert result['long_campaign_run'] is False
    before = snapshot(out)
    assert e.verify(out, design()) == result
    assert e.run(design(), out, resume=True) == result
    assert snapshot(out) == before
    with pytest.raises(FileExistsError):
        e.run(design(), out)
    for job in e.plan(design()):
        home = e._cell_paths(out, job)
        assert set(json.loads((home/'complete.json').read_text())['hashes']) == set(e.FILES)
        native = json.loads((home/'native.json').read_text())
        assert len(native['noise_arrival_rate_series']) == 4


@pytest.mark.parametrize('artifact', ['effective_config.json', 'native.json', 'ledger.json',
                                     'rng_receipt.json', 'draws.json', 'funnel.json'])
def test_raw_tampering_is_rejected_even_with_rehashed_marker(smoke, tmp_path, artifact):
    e = api()
    source, _ = smoke
    job = next(j for j in e.plan(design()) if j['sensitivity'] == 'half_at_10bps')
    home = e._cell_paths(source, job)
    p = json.loads((home/'effective_config.json').read_text())
    for name in e.FILES:
        (tmp_path/name).write_bytes((home/name).read_bytes())
    value = json.loads((tmp_path/artifact).read_text())
    if artifact == 'effective_config.json':
        value['p_jit'] = 1
    elif artifact == 'native.json':
        value['noise_arrival_rate_series'][0] += .01
    elif artifact == 'ledger.json':
        value['seed'] = 1110
    elif artifact == 'rng_receipt.json':
        value['effective_exogenous_spec']['noise_demand']['kappa'] = 0
    elif artifact == 'draws.json':
        next(x for x in value if x['domain'] == 'noise_arrivals')['mean'] += .01
    else:
        value[0]['noise_arrivals'] += 1
    (tmp_path/artifact).write_text(json.dumps(value))
    with pytest.raises(ValueError):
        e._validate_raw(tmp_path, p, job, e.historical_inputs(e.ROOT/e.BASELINE)[2], 1)


def test_cell_symlink_escape_refused_before_simulation(tmp_path):
    e = api()
    root = tmp_path/'root'
    root.mkdir()
    elsewhere = tmp_path/'elsewhere'
    elsewhere.mkdir()
    (root/'runs').symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ValueError, match='outside'):
        e._cell_paths(root, e.plan(design())[0])
    assert list(elsewhere.iterdir()) == []


def test_spawned_two_worker_cli_preflight_compute_verify_resume(tmp_path):
    e = api()
    c = design() | dict(blocks=2, workers=2)
    config = tmp_path/'config.yml'
    config.write_text(yaml.safe_dump(c))
    out = tmp_path/'cli-output'
    command = [sys.executable, '-E', '-m', 'scripts.analysis.elastic_demand',
               '--config', str(config), '--output', str(out)]

    def invoke(flag=None):
        proc = subprocess.run(command + ([flag] if flag else []), cwd=e.ROOT,
                              capture_output=True, text=True, timeout=90)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return json.loads(proc.stdout)

    assert len(invoke('--validate-only')['jobs']) == 9
    assert not out.exists()
    computed = invoke()
    assert computed['runs'] == 9 and computed['static_1bps_invariant'] is True
    before = snapshot(out)
    assert invoke('--verify') == invoke('--resume') == computed
    assert snapshot(out) == before


def test_partial_publication_resume_reuses_completed_cells(smoke, monkeypatch):
    e = api()
    source, _ = smoke

    # Canonical final paths bind raw artifacts. Use the existing root for an
    # interruption at the table publication boundary, not relocated raw paths.
    cells = {str(p.relative_to(source)): (p.read_bytes(), p.stat().st_mtime_ns)
             for p in (source/'runs').rglob('*') if p.is_file()}
    (source/'verification.json').unlink()
    target = source/'summary.csv'
    original = target.read_bytes()
    target.unlink()
    publish = e.j._publish_table

    def fail(path, rows):
        if Path(path).name == 'summary.csv':
            raise RuntimeError('injected table publication interruption')
        return publish(path, rows)

    with monkeypatch.context() as patcher:
        patcher.setattr(e.j, '_publish_table', fail)
        with pytest.raises(RuntimeError, match='publication interruption'):
            e.run(design(), source, resume=True)
    assert not target.exists() and not (source/'verification.json').exists()
    e.run(design(), source, resume=True)
    assert target.read_bytes() == original
    assert all((source/p).read_bytes() == data and (source/p).stat().st_mtime_ns == mtime
               for p, (data, mtime) in cells.items())


def test_advantage_and_its_change_have_the_prespecified_direction():
    e = api()
    levels = {'toxicity': [10., 9., 5.], 'matched_toxicity': [4., 6., 7.], 'static_1bps': [2., 2., 2.]}
    rows = []
    for job in e.plan(design()):
        value = levels[job['policy']][list(e.SENSITIVITIES).index(job['sensitivity'])]
        rows.append(job | dict(estimator='analysis_window', cohort='ordinary',
                              **{metric: value for metric in e.METRICS}))
    table = dict(e.contrast_tables(rows, [1109]))['paired_advantage.csv']
    picked = {(r['sensitivity'], r['contrast']): r for r in table
              if r['reference_policy'] == 'matched_toxicity' and r['metric'] == 'H_y'}
    assert picked['zero', 'advantage']['mean'] == 6.
    assert picked['half_at_10bps', 'advantage']['mean'] == 3.
    assert picked['half_at_10bps', 'change_in_advantage']['mean'] == -3.
    assert picked['tenth_at_10bps', 'advantage']['mean'] == -2.
    assert picked['tenth_at_10bps', 'change_in_advantage']['mean'] == -8.


def test_incomplete_resume_rejects_partial_symlink_before_external_write(smoke, tmp_path):
    e = api()
    root, _ = smoke
    (root/'verification.json').unlink()
    external = tmp_path/'external-record.json'
    external.write_bytes(b'protected external scientific record')
    before = (external.read_bytes(), external.stat().st_mtime_ns)
    partial = root/'verification.json.partial'
    partial.symlink_to(external)
    with pytest.raises(ValueError, match='outside'):
        e.run(design(), root, resume=True)
    assert (external.read_bytes(), external.stat().st_mtime_ns) == before
    assert not (root/'verification.json').exists()
    partial.unlink()
    e.run(design(), root, resume=True)


def test_final_record_publication_never_overwrites_existing_target(tmp_path):
    e = api()
    path = tmp_path/'record.json'
    e._publish_record(path, {'scope': 'first'})
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    with pytest.raises(FileExistsError):
        e._publish_record(path, {'scope': 'replacement'})
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
