"""A04 opt-in accounting evidence, with no economic decision or RNG changes."""
import json
import random
from pathlib import Path

import numpy as np
import pytest

from core.accounting import summarize_window, verify_accounting
from core.utils import load_simulation_parameters
from scripts.run import simulate

ROOT = Path(__file__).resolve().parents[1]


def params(path, **overrides):
    _, p = load_simulation_parameters(ROOT/'configs/scenarios/jedc_revision_A04_accounting_pilot.yml', simulate)
    p.update(T=8, cex_heston_substeps=4, results_root=path, rng_trace=False,
             rng_protocol='legacy', light_mode=False, accounting_trace=False)
    p.update(overrides)
    return p


def read_ledger(out):
    meta = out['accounting']
    path = Path(meta['path'])
    assert path.is_file()
    return json.loads(path.read_text())


@pytest.mark.parametrize('mode', ['full', 'light', 'selective'])
@pytest.mark.parametrize('protocol', ['legacy', 'indexed_v1'])
def test_opt_in_preserves_outputs_rng_and_survives_every_return_branch(tmp_path, mode, protocol):
    options = dict(rng_protocol=protocol, light_mode=mode == 'light')
    if mode == 'selective':
        options['record_keys'] = ['CEX_price']
    plain = simulate(**params(tmp_path/'plain', **options))
    np_state, py_state = np.random.get_state(), random.getstate()
    observed = simulate(**params(tmp_path/'observed', accounting_trace=True, **options))
    for key in plain:
        if key != 'rng_protocol':
            np.testing.assert_equal(observed[key], plain[key], err_msg=key)
    np.testing.assert_equal(np_state, np.random.get_state())
    assert py_state == random.getstate()
    data = read_ledger(observed)
    result = verify_accounting(data)
    assert result['blocks'] == 8
    assert {r['cohort'] for r in data['snapshots']} == {'active', 'passive', 'seed', 'jit'}
    assert sum(p['fees0'] for p in data['paid']) > 0
    assert sum(p['fees1'] for p in data['paid']) > 0
    assert sum(p['gross_input_value_y'] for p in data['paid']) > 0


def test_window_endpoints_mtm_vs_flows_costs_and_capital(tmp_path):
    data = read_ledger(simulate(**params(tmp_path, accounting_trace=True)))
    rows = summarize_window(data, 2, 8)
    assert len(rows) == 6  # four disjoint cohorts plus ordinary/all aggregates
    atomic = {r['cohort']: r for r in rows if r['cohort'] in ['active', 'passive', 'seed', 'jit']}
    assert atomic['seed']['capital_initial_y'] > 0
    assert atomic['jit']['capital_initial_y'] == 0
    assert atomic['jit']['hedged_return_on_initial_capital'] is None
    assert atomic['jit']['flash_cost_y'] > 0
    for row in rows:
        assert row['start_block'] == 2 and row['end_block_exclusive'] == 8
        assert row['H_y'] == pytest.approx(row['unhedged_y']-row['benchmark_pnl_y'], abs=1e-7)
        expected = row['fee_mtm_change_y']-row['lvr_mtm_residual_y']-row['flash_cost_y']
        assert row['H_y'] == pytest.approx(expected, abs=1e-7)
        assert row['H_y'] == pytest.approx(row['fee_flow_y']-row['lvr_flow_residual_y']-row['flash_cost_y'], abs=1e-7)
    assert any(abs(r['fee_mtm_change_y']-r['fee_flow_y']) > 1e-10 for r in rows)
    ordinary = next(r for r in rows if r['cohort'] == 'ordinary')
    assert ordinary['H_y'] == pytest.approx(atomic['active']['H_y']+atomic['passive']['H_y'])
    with pytest.raises(ValueError):
        summarize_window(data, 8, 8)


@pytest.mark.parametrize('field', ['fees0', 'fees1', 'fee_flow_y'])
def test_tampered_transfer_rejected_in_original_units(tmp_path, field):
    data = read_ledger(simulate(**params(tmp_path, T=3, accounting_trace=True)))
    data['transfers'][0][field] += 1.
    with pytest.raises(ValueError):
        verify_accounting(data)


def test_accounting_validated_before_output_creation(tmp_path):
    output = tmp_path/'absent'
    with pytest.raises(ValueError, match='accounting_trace'):
        simulate(**params(output, accounting_trace=1))
    assert not output.exists()


@pytest.mark.parametrize('field', ['gross_input0', 'gross_input1', 'gross_input_value_y', 'pool_swaps'])
def test_gross_volume_aggregates_require_independent_event_reconciliation(tmp_path, field):
    data = read_ledger(simulate(**params(tmp_path, T=3, accounting_trace=True)))
    data['paid'][0][field] += 1
    with pytest.raises(ValueError):
        verify_accounting(data)


def test_zero_fee_run_and_repeated_publication_are_explicit(tmp_path):
    p = params(tmp_path, T=3, accounting_trace=True, f0=0., f_min=0., p_jit=0., fee_mode='static')
    a, b = simulate(**p), simulate(**p)
    assert a['accounting']['path'] != b['accounting']['path']
    data = read_ledger(a)
    assert all(row['fees0'] == row['fees1'] == 0 for row in data['paid'])
    assert verify_accounting(data)['blocks'] == 3


def test_worker_requires_durable_destination_and_copies_accounting(tmp_path):
    from scripts.analysis.common import iter_multi_seed

    p = params(tmp_path/'unused', T=3, accounting_trace=True)
    with pytest.raises(ValueError, match='artifact_dir'):
        list(iter_multi_seed(p, 1, tmp_root=tmp_path/'absent'))
    assert not (tmp_path/'absent').exists()
    outputs = list(iter_multi_seed(p, 1, keys=['accounting'], tmp_root=tmp_path/'scratch',
                                  artifact_dir=tmp_path/'artifacts', max_workers=1))
    assert not (tmp_path/'scratch').exists()
    assert verify_accounting(read_ledger(outputs[0]))['blocks'] == 3


def test_accounting_paper_runner_keeps_ledger_beyond_outer_context(tmp_path, monkeypatch):
    import sys

    import yaml

    from scripts.analysis import run_paper_figures

    config = tmp_path/'scenario.yml'
    p = params(tmp_path/'unused', T=2, rng_protocol='legacy', accounting_trace=True)
    config.write_text(yaml.safe_dump({'fee_mode': 'static', 'simulate': {
        k: str(v) if isinstance(v, Path) else v for k, v in p.items()}}))
    monkeypatch.setattr(sys, 'argv', ['run_paper_figures', '--config', str(config), '--runs', '1',
                                     '--models', 'Model0', '--fee-modes', 'static', '--max-workers', '1',
                                     '--skip', '0', '--skip-microstructure', '--skip-blocksize',
                                     '--output-dir', str(tmp_path/'figures'), '--image-dir', str(tmp_path/'images'),
                                     '--table-dir', str(tmp_path/'tables')])
    monkeypatch.setattr(run_paper_figures, 'save_figure', lambda *a, **k: None)
    for name in ['volatility_binned_analysis_from_artifacts', 'pnl_summary_table',
                 'dex_share_barplot', 'fee_value_barplot', 'mean_fee_barplot']:
        monkeypatch.setattr(run_paper_figures, name, lambda *a, **k: None)
    run_paper_figures.main()
    files = list((tmp_path/'figures').rglob('accounting.json'))
    assert len(files) == 1
    assert verify_accounting(json.loads(files[0].read_text()))['blocks'] == 2


@pytest.mark.parametrize('drift', [-.001, .001])
def test_zero_fee_arbitrage_marks_exposure_before_cex_impact(tmp_path, drift):
    import sys

    observations = []
    directions = []

    def profile(frame, event, _arg):
        if event == 'return' and frame.f_code.co_name == 'swap_exact_to_target':
            loc = frame.f_locals
            if loc.get('total_in', 0.) > 0:
                outer = frame.f_back
                while outer is not None and outer.f_code.co_name != 'simulate':
                    outer = outer.f_back
                assert outer is not None
                observations.append(set(outer.f_locals['_pending_rebalance_ids']))
                directions.append(loc['direction'])

    try:
        sys.setprofile(profile)
        simulate(**params(tmp_path, T=4, accounting_trace=False, fee_mode='static', f0=0., f_min=0.,
                          cex_sigma_mode='static', cex_mu=drift, cex_sigma=0.,
                          smart_trades_per_second=0., noise_trades_per_second=0.,
                          narrow_mints_per_second=0., passive_mints_per_second=0.,
                          passive_burns_per_second=0., p_jit=0.))
    finally:
        sys.setprofile(None)
    assert observations, 'fixture must execute a real arbitrage'
    assert all(observations), 'zero-fee arb must mark touched LPs before the immediate CEX impact'
    assert set(directions) == ({'up'} if drift > 0 else {'down'})


def test_liquidity_coverage_financing_and_activity_witnesses(tmp_path):
    data = read_ledger(simulate(**params(tmp_path, accounting_trace=True)))
    assert data['segments']
    assert all(s['bucket_L'] == pytest.approx(s['active_L']) for s in data['segments'])
    assert data['financing'] and sum(e['cost_y'] for e in data['financing']) > 0
    assert all(e['cost_y'] == pytest.approx(e['principal_value_y']*e['rate']) for e in data['financing'])
    assert any(e['kind'] == 'mint' and e['cohort'] == 'jit' for e in data['activity'])
    rows = summarize_window(data, 2, 8)
    assert all('mint_count' in row and 'burn_count' in row for row in rows)
    data['segments'][0]['bucket_L'] *= 2
    with pytest.raises(ValueError):
        verify_accounting(data)


def test_paper_worker_exports_window_rows_before_cleanup(tmp_path):
    from scripts.analysis.common import iter_multi_seed

    out, = iter_multi_seed(params(tmp_path/'unused', T=4, accounting_trace=True), 1,
                           mode='paper', skip=2, max_workers=1, tmp_root=tmp_path/'scratch',
                           artifact_dir=tmp_path/'artifacts')
    assert out['accounting_rows']
    assert {r['estimator'] for r in out['accounting_rows']} == {'lifetime_final', 'analysis_window'}
    assert all(r['start_block'] == 2 for r in out['accounting_rows'] if r['estimator'] == 'analysis_window')
    assert Path(out['accounting']['summary_path']).is_file()


def test_bounded_driver_persists_replica_tables_and_verifies_semantics(tmp_path):
    from scripts.analysis.audit_accounting import run_audit, verify_audit

    c = dict(schema_version=1, source_scenario='configs/scenarios/jedc_revision_A04_accounting_pilot.yml',
             seeds=[10], policies=['static'], protocols=['legacy', 'indexed_v1'], blocks=4, start_block=1)
    output = tmp_path/'bundle'
    result = run_audit(c, output)
    assert result['runs_verified'] == 2
    assert result['replica_rows_verified'] == 24
    assert verify_audit(output, expected_design=c) == result
    with pytest.raises(FileExistsError):
        run_audit(c, output)
    assert (output/'pnl_sd.csv').is_file()
    assert (output/'taker_summary.csv').is_file()
    with (output/'replicas.csv').open('a') as h:
        h.write('forged\n')
    with pytest.raises(ValueError):
        verify_audit(output, expected_design=c)


@pytest.mark.parametrize('corruption', ['segment_fee', 'segment_token', 'negative_agents'])
def test_ledger_witness_domain_and_segment_totals_are_verified(tmp_path, corruption):
    data = read_ledger(simulate(**params(tmp_path, T=3, accounting_trace=True)))
    if corruption == 'segment_fee':
        data['segments'][0]['fee'] += 1.
    elif corruption == 'segment_token':
        data['segments'][0]['token'] = 'unknown'
    else:
        data['snapshots'][0]['agents'] = -1
    with pytest.raises(ValueError):
        verify_accounting(data)


@pytest.mark.filterwarnings("ignore:.*scripts.run.*found in sys.modules:RuntimeWarning")
def test_native_cli_records_ledger_source_hash_and_table(tmp_path, monkeypatch):
    import runpy
    import sys

    import yaml

    from core import utils

    config = tmp_path/'scenario.yml'
    p = params(tmp_path/'unused', T=2, accounting_trace=True)
    config.write_text(yaml.safe_dump({'fee_mode': 'static', 'simulate': {
        k: str(v) if isinstance(v, Path) else v for k, v in p.items()}}))
    monkeypatch.setattr(utils, 'scenario_output_root', lambda *a, **k: tmp_path/'results')
    monkeypatch.setattr(sys, 'argv', ['scripts.run', '--config', str(config)])
    runpy.run_module('scripts.run', run_name='__main__')
    latest = json.loads((tmp_path/'results/latest_run.json').read_text())
    meta = json.loads((Path(latest['run_root'])/'metadata.json').read_text())
    assert 'core/accounting.py' in meta['reference_process']['source_sha256']
    assert Path(meta['accounting']['path']).is_file()
    assert Path(meta['accounting']['summary_path']).is_file()
