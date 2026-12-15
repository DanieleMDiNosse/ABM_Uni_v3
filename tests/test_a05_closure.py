"""Certified post-processing must not rerun simulations or weaken window semantics."""
import importlib
import importlib.util
import json
from copy import deepcopy
from typing import Any

import pytest

from core.accounting import summarize_window
from scripts.analysis import benchmark_fees as b
from scripts.analysis import parallel_fee_benchmarks as p


def test_module_has_certified_window_consumer():
    assert importlib.util.find_spec('scripts.analysis.close_fee_benchmarks') is not None


@pytest.fixture
def c():
    return importlib.import_module('scripts.analysis.close_fee_benchmarks')


@pytest.fixture(scope='module')
def completed(tmp_path_factory):
    root = tmp_path_factory.mktemp('a05-close')
    design = dict(schema_version=1, source_scenario='configs/scenarios/jedc_revision_A05_benchmark_pilot.yml',
                  models=['Model1'], dynamic_policies=['toxicity'], static_bps=[1],
                  calibration_seeds=[10], evaluation_seeds=[20, 21], blocks=6, start_block=2,
                  selection='mean_ordinary_H_y', information_scope='separate_onchain_and_oracle', scope='pilot')
    bundle = root/'bundle'
    p.run_parallel(design, bundle, workers=1)
    artifacts = ['manifest.json', 'parallel_execution.json', 'verification.json', 'parallel_verification.json',
                 'benchmarks_frozen.json', 'evaluation_plan.json', 'replicas.csv', 'summary.csv', 'paired.csv']
    proof = root/'readback.json'
    proof.write_text(json.dumps(dict(artifact_hashes={k: b._hash(bundle/k) for k in artifacts},
        completion_marker_hashes={str(f.relative_to(bundle)): b._hash(f)
                                  for f in bundle.glob('runs/*/*/*/seed*/complete.json')})))
    marker = next(bundle.glob('runs/evaluation/*/*/seed*/complete.json'))
    home = marker.parent/json.loads(marker.read_text())['attempt']
    return bundle, proof, json.loads((home/'ledger.json').read_text()), json.loads((home/'native.json').read_text())


def test_four_bands_cover_postburnin_without_reset(c):
    assert c.bands(3000, 13000) == [(3000, 5500), (5500, 8000), (8000, 10500), (10500, 13000)]
    with pytest.raises(ValueError):
        c.bands(0, 7)


def test_certified_endpoint_rows_match_original_accounting_api(completed, c):
    _, _, ledger, native = completed
    intervals = c.bands(2, 6)+[(2, 6)]
    result = c.window_rows(ledger, native, intervals, 'Model1', 'toxicity', ledger['seed'])
    for start, end in intervals:
        target = {r['cohort']: r for r in summarize_window(ledger, start, end)}
        rows = [r for r in result if r['start_block'] == start and r['end_block_exclusive'] == end]
        assert len(rows) == 6
        for row in rows:
            for metric in ['H_y', 'fee_flow_y', 'lvr_flow_residual_y', 'mint_count', 'burn_count']:
                assert row[metric] == pytest.approx(target[row['cohort']][metric], rel=1e-12, abs=1e-10)
            dex = sum(native['smart_router_dex_exec_count'][start:end])
            cex = sum(native['smart_router_cex_exec_count'][start:end])
            assert row['smart_dex_share'] == (dex/(dex+cex) if dex+cex else None)
            assert row['H_per_second'] == row['H_y']/((end-start)*ledger['block_time'])


def test_empty_router_share_is_null_not_zero(completed, c):
    _, _, ledger, native = completed
    native = deepcopy(native)
    for key in ['smart_router_dex_exec_count', 'smart_router_cex_exec_count']:
        native[key] = [0]*6
    rows = c.window_rows(ledger, native, [(2, 6)], 'Model1', 'toxicity', ledger['seed'])
    assert all(r['smart_dex_share'] is None for r in rows)


def test_temporal_difference_pairs_seeds_and_propagates_undefined(c):
    rows: list[dict[str, Any]] = [dict(model='Model1', policy='toxicity', cohort='ordinary', seed=seed,
                 window=f'band_{start}_{start+1}', kind='band', start_block=start,
                 end_block_exclusive=start+1, H_per_second=value)
            for seed, a, z in [(1, 1., 2.), (2, 4., 7.)]
            for start, value in [(0, a), (1, z)]]
    out = c.temporal_contrasts(rows, [1, 2], metrics=['H_per_second'])
    assert len(out) == 1 and out[0]['n'] == 2
    assert out[0]['mean_difference'] == 2.
    assert out[0]['SD_difference'] == pytest.approx(2**.5)
    rows[-1]['H_per_second'] = None
    assert c.temporal_contrasts(rows, [1, 2], metrics=['H_per_second'])[0]['mean_difference'] is None
    with pytest.raises(ValueError):
        c.temporal_contrasts(rows[:-1], [1, 2], metrics=['H_per_second'])


def test_mean_frontier_is_bivariate_and_does_not_rank_by_pnl_alone(c):
    rows = [dict(model='Model1', policy=p, H_mean=h, share_mean=s)
            for p, h, s in [('high_fee', 100., .01), ('adaptive', 20., .3), ('dominated', 10., .2)]]
    out = {r['policy']: r for r in c.frontier(rows)}
    assert out['high_fee']['mean_nondominated'] and out['adaptive']['mean_nondominated']
    assert not out['dominated']['mean_nondominated']
    assert out['dominated']['dominated_by'] == 'adaptive'
    assert c.frontier([dict(model='Model1', policy='unknown', H_mean=1., share_mean=None)])[0][
        'mean_nondominated'] is None


def test_joint_plot_has_share_sd_on_x_and_pnl_sd_on_y(c):
    rows = [dict(model='Model1', policy='toxicity', H_mean=3., H_SD=2., share_mean=.3, share_SD=.02, n=3)]
    fig = c.joint_figure(rows, 'Model1')
    trace = fig.data[0]
    assert list(trace.x) == [30.] and list(trace.error_x.array) == [2.]
    assert list(trace.error_y.array) == [2.]
    assert fig.layout.meta['ranking'] == 'no_scalar_economic_winner'


def test_static_joint_points_are_identifiable_without_hover(c):
    fig = c.joint_figure([dict(model='Model1', policy='static_1bps', H_mean=3., H_SD=2.,
                              share_mean=.3, share_SD=.02, n=3)], 'Model1')
    assert 'text' in fig.data[0].mode
    assert list(fig.data[0].text) == ['1bps']
    assert 'Hedged PnL' in fig.layout.yaxis.title.text


def test_temporal_policy_colors_are_identical_across_cohorts(c):
    summary = [dict(model='Model1', policy=policy, cohort=cohort, kind='band', metric='H_per_second',
                    start_block=0, end_block_exclusive=1, mean=1., SD=.1, n=3)
               for policy in ['static_1bps', 'toxicity']
               for cohort in ['ordinary', 'active', 'passive', 'seed', 'all_lp']]
    fig = c.temporal_figure(summary, 'Model1')
    for policy in ['static_1bps', 'toxicity']:
        colors = {trace.line.color for trace in fig.data if trace.name == policy}
        assert len(colors) == 1 and None not in colors


def test_joint_zoom_changes_viewport_not_population(c):
    rows = [dict(model='Model1', policy=p, H_mean=value, H_SD=2., share_mean=share, share_SD=.01, n=3)
            for p, value, share in [('static_100bps', 100., .01), ('toxicity', 20., .3),
                                    ('matched_toxicity', 15., .15)]]
    full = c.joint_figure(rows, 'Model1')
    zoom = c.joint_figure(rows, 'Model1', zoom=True)
    assert len(full.data) == len(zoom.data) == 3
    assert zoom.layout.yaxis.range[1] < 100.
    assert zoom.layout.meta['viewport'] == 'controllers_and_mean_matched_SD_envelope'


def test_real_publish_is_readonly_and_never_calls_full_accounting(completed, tmp_path, monkeypatch, c):
    bundle, proof, _, _ = completed
    before = {f: b._hash(f) for f in bundle.rglob('*') if f.is_file()}
    def forbidden(*args, **kwargs):
        pytest.fail('No simulation or full accounting replay in certified post-processing')
    monkeypatch.setattr(b, 'simulate', forbidden)
    monkeypatch.setattr(b, 'verify_benchmark', forbidden)
    out = tmp_path/'report'
    result = c.publish(bundle, proof, out, render=False)
    assert result['evaluation_runs'] == 6
    assert result['window_rows'] == 6*5*6
    assert result['simulations_run'] == 0
    for rel, expected in result['source_hashes'].items():
        assert b._hash(out/'source_snapshot'/rel) == expected
    assert all(b._hash(f) == sha for f, sha in before.items())
    assert (out/'joint_frontier.csv').is_file() and (out/'temporal_paired.csv').is_file()
    with pytest.raises(FileExistsError):
        c.publish(bundle, proof, out, render=False)
    metadata = json.loads(proof.read_text())
    metadata['artifact_hashes'].pop('summary.csv')
    corrupt = tmp_path/'incomplete.json'
    corrupt.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        c.publish(bundle, corrupt, tmp_path/'reject', render=False)
