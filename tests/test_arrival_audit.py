"""A03: audit the actual scheduler without changing its RNG or economics."""
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from core.utils import load_simulation_parameters
from scripts.analysis.audit_arrivals import observe_simulation, run_audit, verify_audit
from scripts.run import simulate

ROOT = Path(__file__).resolve().parents[1]


def params(path, **overrides):
    _, p = load_simulation_parameters(ROOT/'configs/scenarios/jedc_revision_A02_rng_pilot.yml', simulate)
    p.update(T=4, block_time=5, cex_sigma_mode='static', cex_heston_substeps=1,
             rng_protocol='legacy', rng_trace=False, light_mode=True, results_root=path,
             p_jit=0., N_LP=4, tau_seconds=1., binom_n=0)
    p.update(overrides)
    return p


@pytest.mark.parametrize('protocol', ['legacy', 'indexed_v1'])
def test_observer_preserves_scientific_outputs_and_rng_states(tmp_path, protocol):
    p = params(tmp_path/'plain', rng_protocol=protocol)
    plain = simulate(**p)
    state_np, state_py = np.random.get_state(), random.getstate()
    observed, draws, blocks = observe_simulation(p | {'results_root': tmp_path/'observed'})
    for key in plain:
        if key != 'rng_protocol':
            np.testing.assert_equal(observed[key], plain[key], err_msg=key)
    np.testing.assert_equal(state_np, np.random.get_state())
    assert state_py == random.getstate()
    assert sys.getprofile() is None
    assert len(blocks) == p['T']
    for role in ['smart', 'noise']:
        assert sum(d['value'] for d in draws if d['domain'] == role+'_arrivals') == sum(
            b[role+'_arrivals'] for b in blocks)
        for b in blocks:
            assert b[role+'_arrivals'] == b[role+'_queued'] + b[role+'_cex_exec'] + b[role+'_prequeue_noop']
            assert b[role+'_queued'] == b[role+'_dex_exec'] + b[role+'_postqueue_noop']


@pytest.mark.parametrize('B', [2, 5, 10])
@pytest.mark.parametrize('units', ['per_second', 'per_block'])
@pytest.mark.parametrize('protocol', ['legacy', 'indexed_v1'])
def test_all_five_rates_follow_actual_scheduler_units(tmp_path, B, units, protocol):
    rates = {'smart_trades': .7, 'noise_trades': .9, 'narrow_mints': .4,
             'passive_mints': .5, 'passive_burns': .3}
    settings = {name+'_per_second': None for name in rates}
    settings.update({name+'_per_block': 99. for name in rates})
    settings.update({name+'_'+units: rate for name, rate in rates.items()})
    _, draws, _ = observe_simulation(params(tmp_path, T=3, block_time=B,
                                            rng_protocol=protocol, **settings))
    for domain, rate in zip(['smart_arrivals', 'noise_arrivals', 'lp_narrow_count',
                             'lp_passive_count', 'lp_burn_count'], rates.values()):
        observed = [d for d in draws if d['domain'] == domain]
        assert observed, domain
        trader = domain.endswith('_arrivals')
        expected = rate if (trader == (units == 'per_second')) else (rate/B if trader else rate*B)
        assert all(d['mean'] == pytest.approx(expected) for d in observed)
        if trader or protocol == 'indexed_v1':
            assert len(observed) == 3*(B if trader else 1)


@pytest.mark.parametrize('protocol', ['legacy', 'indexed_v1'])
def test_explicit_zero_second_rate_overrides_nonzero_block_rate(tmp_path, protocol):
    names = ['smart_trades', 'noise_trades', 'narrow_mints', 'passive_mints', 'passive_burns']
    settings = {n+'_per_second': 0. for n in names} | {n+'_per_block': 90. for n in names}
    _, draws, blocks = observe_simulation(params(tmp_path, rng_protocol=protocol, **settings))
    assert all(d['mean'] == 0. and d['value'] == 0 for d in draws)
    assert len(draws) == (3*4 if protocol == 'indexed_v1' else 0)
    assert all(b['smart_arrivals'] == b['noise_arrivals'] == 0 for b in blocks)


@pytest.mark.parametrize('protocol', ['legacy', 'indexed_v1'])
def test_lp_absent_cohort_is_not_a_realized_poisson_execution(tmp_path, protocol):
    _, draws, blocks = observe_simulation(params(tmp_path, rng_protocol=protocol,
                                                passive_lp_share=1., narrow_mints_per_second=8.))
    narrow = [d for d in draws if d['domain'] == 'lp_narrow_count']
    assert len(narrow) == (4 if protocol == 'indexed_v1' else 0)
    assert all(b['narrow_mint_queued'] == b['narrow_mint_exec'] == 0 for b in blocks)
    if protocol == 'indexed_v1':
        assert sum(d['value'] for d in narrow) > 0
    assert all(b['passive_burn_queued'] <= b['passive_burn_slots'] for b in blocks)


def test_observer_restores_hooks_after_simulator_error(tmp_path):
    original = np.random.poisson
    with pytest.raises(ValueError):
        observe_simulation(params(tmp_path, fee_mode='invalid'))
    assert np.random.poisson is original
    assert sys.getprofile() is None


@pytest.mark.parametrize('stage', ['prequeue', 'postqueue'])
def test_funnel_distinguishes_noops_from_arrivals(tmp_path, stage):
    settings = dict(T=2, smart_trades_per_second=5., noise_trades_per_second=5.,
                    theta_T=0., slippage_tolerance=0., cex_sigma=0.)
    if stage == 'prequeue':
        settings['trader_mean'] = -1000.  # explicit underflow: zero-sized attempts
    _, _, blocks = observe_simulation(params(tmp_path, **settings))
    assert sum(b['smart_arrivals']+b['noise_arrivals'] for b in blocks) > 0
    assert sum(b['smart_'+stage+'_noop']+b['noise_'+stage+'_noop'] for b in blocks) > 0


@pytest.mark.parametrize('protocol', ['legacy', 'indexed_v1'])
def test_passive_burn_count_is_capped_by_position_slots(tmp_path, protocol):
    _, draws, blocks = observe_simulation(params(tmp_path, T=2, rng_protocol=protocol,
                                                passive_lp_share=1., passive_burns_per_second=100.,
                                                passive_mints_per_second=0., narrow_mints_per_second=0.))
    first = next(d for d in draws if d['domain'] == 'lp_burn_count')
    assert first['value'] > blocks[0]['passive_burn_slots'] > 0
    assert blocks[0]['passive_burn_queued'] == blocks[0]['passive_burn_slots']


def test_observed_trader_block_moments_are_poisson_not_bernoulli(tmp_path):
    _, draws, _ = observe_simulation(params(tmp_path, T=500, block_time=2,
                                           smart_trades_per_second=.6, noise_trades_per_second=0.,
                                           narrow_mints_per_second=0., passive_mints_per_second=0.,
                                           passive_burns_per_second=0.))
    counts = [d['value'] for d in draws if d['domain'] == 'smart_arrivals']
    values = np.array(counts).reshape(500, 2).sum(axis=1)
    mean = .6*2
    assert max(values) > 1
    assert abs(np.mean(values)-mean) <= 6*np.sqrt(mean/len(values))
    assert abs(np.var(values, ddof=1)-mean) <= 6*np.sqrt(mean/len(values)+2*mean**2/(len(values)-1))


def design():
    return dict(schema_version=1, source_scenario='configs/scenarios/jedc_revision_A03_arrivals_pilot.yml',
                block_times=[2, 5], horizon_seconds=20, seeds=[10, 11],
                rate_units=['per_second', 'per_block'], protocols=['legacy', 'indexed_v1'])


def test_real_bundle_readback_and_tampering(tmp_path):
    output = tmp_path/'bundle'
    result = run_audit(design(), output)
    assert result['runs_verified'] == 16
    assert verify_audit(output, expected_design=design()) == result
    assert (output/'summary.csv').is_file()
    assert (output/'draws.jsonl').is_file()
    with pytest.raises(FileExistsError):
        run_audit(design(), output)
    with pytest.raises(ValueError, match='design'):
        verify_audit(output, expected_design=design() | {'seeds': [12]})
    with (output/'draws.jsonl').open('a') as h:
        h.write(json.dumps({'forged': True})+'\n')
    with pytest.raises(ValueError, match='hash'):
        verify_audit(output)


@pytest.mark.parametrize('changes', [{'block_times': [True]}, {'horizon_seconds': 21},
                                     {'seeds': [1, 1]}, {'rate_units': ['unknown']}])
def test_invalid_design_rejected_before_output(tmp_path, changes):
    output = tmp_path/'absent'
    with pytest.raises(ValueError):
        run_audit(design() | changes, output)
    assert not output.exists()


@pytest.fixture(scope='module')
def reference_bundle(tmp_path_factory):
    output = tmp_path_factory.mktemp('a03')/'bundle'
    run_audit(design(), output)
    return output


@pytest.mark.parametrize('corruption', ['summary', 'seed', 'draw_block', 'unknown_domain'])
def test_rehashed_semantic_corruption_is_rejected(tmp_path, reference_bundle, corruption):
    output = tmp_path/'bundle'
    shutil.copytree(reference_bundle, output)
    manifest = json.loads((output/'manifest.json').read_text())
    if corruption == 'summary':
        target = output/'summary.csv'
        raw = target.read_text().splitlines()
        fields = raw[1].split(',')
        fields[raw[0].split(',').index('smart_arrivals')] = '999999'
        raw[1] = ','.join(fields)
        target.write_text('\n'.join(raw)+'\n')
    elif corruption == 'seed':
        target = output/manifest['runs'][0]['effective_config']
        import yaml
        c = yaml.safe_load(target.read_text())
        c['seed'] += 1
        target.write_text(yaml.safe_dump(c))
    else:
        target = output/'draws.jsonl'
        rows = [json.loads(line) for line in target.read_text().splitlines()]
        if corruption == 'draw_block':
            rows[0]['block'] = 999
        else:
            rows.append(rows[0] | {'domain': 'unknown'})
        target.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    manifest['artifact_hashes'][str(target.relative_to(output))] = hashlib.sha256(target.read_bytes()).hexdigest()
    (output/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        verify_audit(output, expected_design=design())


@pytest.mark.parametrize('cohort', ['active_burn', 'recenter'])
def test_rehashed_nonpoisson_lp_execution_cannot_exceed_queue(tmp_path, reference_bundle, cohort):
    """Hash-consistent blocks and summary must still obey the execution bound."""
    import csv
    import io

    output = tmp_path/'bundle'
    shutil.copytree(reference_bundle, output)
    manifest = json.loads((output/'manifest.json').read_text())
    blocks_path = output/'blocks.jsonl'
    blocks = [json.loads(line) for line in blocks_path.read_text().splitlines()]
    row = blocks[0]
    assert row[cohort+'_queued'] == 0
    row[cohort+'_exec'] = 1000
    blocks_path.write_text(''.join(json.dumps(b)+'\n' for b in blocks))
    summary_path = output/'summary.csv'
    with summary_path.open(newline='') as h:
        reader = csv.DictReader(h)
        fields = reader.fieldnames
        summary = list(reader)
    assert fields is not None
    summary[0][cohort+'_exec'] = str(sum(b[cohort+'_exec'] for b in blocks if b['run'] == row['run']))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summary)
    summary_path.write_text(stream.getvalue())
    for path in [blocks_path, summary_path]:
        manifest['artifact_hashes'][str(path.relative_to(output))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='LP execution exceeds queued intents'):
        verify_audit(output, expected_design=design())


def test_active_tp_sl_burns_are_observed_separately_from_passive_targets(tmp_path):
    _, _, blocks = observe_simulation(params(
        tmp_path, T=6, N_LP=1, passive_lp_share=0., theta_TP=0., theta_SL=0.,
        smart_trades_per_second=0., noise_trades_per_second=0.,
        narrow_mints_per_second=5., passive_mints_per_second=0., passive_burns_per_second=0.))
    assert sum(b['active_burn_exec'] for b in blocks) > 0
    assert all(0 <= b['active_burn_exec'] <= b['active_burn_queued'] for b in blocks)
    assert all(b['passive_burn_exec'] == b['passive_burn_queued'] == 0 for b in blocks)
