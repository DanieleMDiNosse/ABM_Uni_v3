"""A06a composition changes potential intensities, never policy fit or total flow."""
import importlib
import importlib.util
import json
from typing import Any

import numpy as np
import pytest

from scripts.analysis import benchmark_fees as b


def test_a06_runner_exists():
    assert importlib.util.find_spec('scripts.analysis.demand_mix') is not None


@pytest.fixture
def d():
    return importlib.import_module('scripts.analysis.demand_mix')


def design(a06_baseline):
    return dict(schema_version=1, scope='pilot_only', baseline=str(a06_baseline.relative_to(b.ROOT)),
                models=['Model1', 'Model0'], noise_shares=[.25, .5, .75], total_rate=.32,
                policies='three_dynamic_selected_and_baseline_matched', seeds=[810, 811, 812],
                blocks=4, start_block=1, workers=2)


def test_rate_transform_and_complete126_matrix(d, a06_baseline):
    for q, smart, noise in [(.25, .24, .08), (.5, .16, .16), (.75, .08, .24)]:
        values = d.mix_rates(q, .32)
        assert values['smart_trades_per_second'] == smart
        assert values['noise_trades_per_second'] == noise
        assert sum(values.values()) == .32
    frozen = json.loads((a06_baseline/'benchmarks_frozen.json').read_text())
    jobs = d.plan(design(a06_baseline), frozen)
    assert len(jobs) == 126
    assert len({(j['model'], j['q'], j['policy'], j['seed']) for j in jobs}) == 126
    assert all(len(d.policies(frozen, model)) == 7 for model in ['Model1', 'Model0'])


@pytest.mark.parametrize('q', [True, 0., 1., -.1, float('nan'), float('inf')])
def test_unapproved_share_domain_rejected(d, q):
    with pytest.raises(ValueError):
        d.mix_rates(q, .32)


def test_frozen_reference_not_refitted_and_fresh_seeds_required(d, a06_baseline):
    c = design(a06_baseline)
    frozen, base, _ = d.baseline_inputs(a06_baseline)
    policies = d.policies(frozen, 'Model1')
    assert policies['static_100bps']['f0'] == .01
    assert policies['matched_toxicity']['f0'] == frozen['Model1']['matched_fees']['toxicity']
    params = [d.parameters(c, base, job, policies[job['policy']])
              for job in d.plan(c, frozen) if job['model'] == 'Model1' and job['policy'] == 'toxicity']
    for p in params:
        assert p['N_LP'] == base['N_LP'] and p['trader_mean'] == base['trader_mean']
        assert p['cex_heston_substeps'] == 128 and p['N_jit'] == 0
        assert p['smart_trades_per_second']+p['noise_trades_per_second'] == .32
    c['seeds'] = [710]
    with pytest.raises(ValueError, match='seed'):
        d.validate_design(c)


def test_baseline_loader_rejects_current_scientific_source_drift(d, a06_baseline):
    """New test data must not weaken the production source-identity guard."""
    source = b.ROOT/'core/jit.py'
    original = source.read_bytes()
    manifest_hash = b._hash(a06_baseline/'manifest.json')
    frozen_source_hash = b._hash(a06_baseline/'source_snapshot/core/jit.py')
    d.baseline_inputs(a06_baseline)
    try:
        source.write_bytes(original+b'\n# test-only source drift\n')
        with pytest.raises(ValueError, match='A05 scientific source changed'):
            d.baseline_inputs(a06_baseline)
        assert b._hash(a06_baseline/'manifest.json') == manifest_hash
        assert b._hash(a06_baseline/'source_snapshot/core/jit.py') == frozen_source_hash
    finally:
        source.write_bytes(original)
    d.baseline_inputs(a06_baseline)


def test_real_observer_preserves_native_and_ledger_with_funnel(d, tmp_path, a06_baseline):
    c = design(a06_baseline)
    frozen, base, _ = d.baseline_inputs(a06_baseline)
    job = dict(model='Model1', q=.25, policy='toxicity', seed=810)
    params = d.parameters(c, base, job, d.policies(frozen, 'Model1')['toxicity'])
    plain = b.simulate(**(params | dict(results_root=str(tmp_path/'plain'))))
    observed, draws, funnel = d.observe(params | dict(results_root=str(tmp_path/'observed')))
    for key in d.NATIVE:
        np.testing.assert_equal(observed[key], plain[key])
    assert json.loads(open(plain['accounting']['path']).read()) == json.loads(
        open(observed['accounting']['path']).read())
    d.check_funnel(funnel, draws, observed, params)
    assert len(funnel) == c['blocks']
    for row in funnel:
        for role in ['smart', 'noise']:
            assert 0 <= row[role+'_slippage_reject'] <= row[role+'_postqueue_noop']


def test_summary_and_pairing_do_not_pool_mix_or_turn_null_into_zero(d):
    rows: list[dict[str, Any]] = [dict(model='Model1', q=q, policy=p, seed=seed, cohort='ordinary',
                 estimator='analysis_window',
                 H_y=h, smart_dex_share=share)
            for q in [.25, .5, .75] for seed, gain in [(810, 1.), (811, 3.)]
            for p, h, share in [('toxicity', gain, .3), ('static_100bps', 0., .01),
                                ('matched_toxicity', 0., .1)]]
    contrast = d.policy_pairs(rows, ['toxicity'], metrics=['H_y','smart_dex_share'])
    values = [r for r in contrast if r['metric']=='H_y']
    assert len(values)==6 and all(r['n']==2 and r['mean_difference']==2. for r in values)
    assert all(r['SD_difference']==pytest.approx(2**.5) for r in values)
    rows[0]['smart_dex_share'] = None
    out = d.policy_pairs(rows, ['toxicity'], metrics=['smart_dex_share'])
    assert any(r['mean_difference'] is None for r in out)


def test_real_pool_resume_readonly_verify_and_semantic_tamper(d, tmp_path, a06_baseline):
    c = design(a06_baseline) | dict(models=['Model1'], seeds=[810], blocks=3, start_block=1, noise_shares=[.25,.5])
    out = tmp_path/'pilot'
    result = d.run(c, out)
    assert result['runs']==14 and result['workers']==2
    telemetry = tmp_path/'pilot_telemetry'
    timings = list(telemetry.glob('*.json'))
    assert len(timings) == 14
    assert all(set(json.loads(f.read_text())['phases']) == {
        'observe_publish_copy_seconds', 'raw_integrity_load_seconds', 'accounting_verify_seconds',
        'native_receipt_funnel_seconds', 'window_taker_aggregation_seconds'} for f in timings)
    timing_hashes = {f:b._hash(f) for f in timings}
    before={f:b._hash(f) for f in out.rglob('*') if f.is_file()}
    assert d.verify(out)==result
    assert d.run(c,out,resume=True)==result
    assert all(b._hash(f)==v for f,v in before.items())
    assert all(b._hash(f)==v for f,v in timing_hashes.items())
    marker=next(out.glob('runs/*/*/*/seed*/complete.json'))
    done=json.loads(marker.read_text())
    cfg=marker.parent/'attempt/effective_config.json'
    values=json.loads(cfg.read_text())
    values['noise_trades_per_second']=.31
    cfg.write_text(json.dumps(values))
    done['hashes']['attempt/effective_config.json']=b._hash(cfg)
    marker.write_text(json.dumps(done))
    with pytest.raises(ValueError,match='configuration'):
        d.verify(out)


def test_mix_contrasts_are_within_seed_changes_not_extra_replicas(d):
    rows = [dict(model='Model1', q=q, policy='toxicity', seed=seed, cohort='ordinary',
                 estimator='analysis_window', H_y=value)
            for seed, first, last in [(810, 1., 2.), (811, 4., 7.)]
            for q, value in [(.25, first), (.5, 0.), (.75, last)]]
    result = d.mix_pairs(rows, metrics=['H_y'])
    extreme = next(x for x in result if x['first_q']==.25 and x['second_q']==.75)
    assert extreme['n']==2 and extreme['mean_difference']==2.
    assert extreme['SD_difference']==pytest.approx(2**.5)
    with pytest.raises(ValueError):
        d.mix_pairs(rows[:-1], metrics=['H_y'])


def test_funnel_hooks_restore_after_error(d, tmp_path, a06_baseline):
    import sys
    _, base, _ = d.baseline_inputs(a06_baseline)
    c = design(a06_baseline)
    params = d.parameters(c, base, dict(model='Model1', q=.5, policy='toxicity', seed=810),
                          dict(fee_mode='invalid')) | dict(results_root=str(tmp_path))
    original = sys.setprofile
    with pytest.raises(ValueError):
        d.observe(params)
    assert sys.getprofile() is None and sys.setprofile is original


@pytest.mark.parametrize('stage', ['prequeue', 'postqueue'])
def test_nonzero_funnel_branches_preserve_outputs_and_identify_slippage(d, tmp_path, stage, a06_baseline):
    """Stress fixture only: do not treat its intensities as an approved mix cell."""
    _, base, _ = d.baseline_inputs(a06_baseline)
    params = d.parameters(design(a06_baseline) | dict(blocks=2, start_block=0), base,
        dict(model='Model1', q=.5, policy='static_1bps', seed=814), dict(fee_mode='static', f0=.0001))
    params.update(smart_trades_per_second=5., noise_trades_per_second=5., slippage_tolerance=0.,
                  theta_T=0., cex_sigma_mode='static', cex_sigma=0., N_LP=4, binom_n=0, tau_seconds=1.)
    if stage == 'prequeue':
        params['trader_mean'] = -1000.  # deliberate underflow creates zero-sized potential orders
    plain = b.simulate(**(params | dict(results_root=str(tmp_path/'plain'))))
    native, draws, funnel = d.observe(params | dict(results_root=str(tmp_path/'observed')))
    for key in d.NATIVE:
        np.testing.assert_equal(native[key], plain[key])
    assert json.loads(open(plain['accounting']['path']).read()) == json.loads(
        open(native['accounting']['path']).read())
    d.check_funnel(funnel, draws, native, params)
    for role in ['smart', 'noise']:
        counts = {key: sum(row[role+'_'+key] for row in funnel)
                  for key in ['arrivals', 'prequeue_noop', 'postqueue_noop', 'slippage_reject']}
        assert counts['arrivals'] > 0
        assert counts[stage+'_noop'] > 0
        if stage == 'prequeue':
            assert counts['prequeue_noop'] == counts['arrivals']
            assert counts['slippage_reject'] == 0  # no-op is not synonymous with slippage
        else:
            assert counts['slippage_reject'] == counts['postqueue_noop'] > 0
    corrupt = [dict(row) for row in funnel]
    corrupt[0]['smart_slippage_reject'] = corrupt[0]['smart_postqueue_noop']+1
    with pytest.raises(ValueError, match='Funnel conservation'):
        d.check_funnel(corrupt, draws, native, params)
