"""Diagnostic plots consume native screening summaries, never cumulative levels."""
import csv
import hashlib
import json
from copy import deepcopy

import pytest

from scripts.analysis import plot_horizon_screening as p
from scripts.analysis import screen_horizons as h

POLICIES = ('static_1bps', 'static_30bps', 'static_100bps',
            'volatility_dex', 'volatility_cex', 'toxicity')


@pytest.fixture
def rows():
    design = dict(horizons=[40, 200, 600], burnin_fractions=[0, .2, .5], band_blocks=200)
    # Native summary_rows generates the exact schema, including n/available/status/ddof.
    replicas = [dict(model='Model1', policy=policy, cohort='all_lp', seed=seed,
                     window=w['window'], kind=w['kind'], start_block=w['start'],
                     end_block_exclusive=w['end'],
                     **{metric: float(seed - 410) for metric in h.METRICS})
                for policy in POLICIES for seed in [410, 411, 412] for w in h.windows(design)]
    return h.summary_rows(replicas)


def test_curves_use_rates_physical_horizons_and_unmodified_sd(rows):
    fig = p.curve_figure(rows, 'Model1')
    assert len(fig.data) == 18
    for trace in fig.data:
        assert list(trace.x) == [200, 1000, 3000]
        assert list(trace.y) == [1, 1, 1]
        assert list(trace.error_y.array) == [1, 1, 1]  # not SD/sqrt(3)
        assert trace.error_y.symmetric
    assert {trace.name for trace in fig.data} == {'burn-in 0%', 'burn-in 20%', 'burn-in 50%'}
    assert 'token1/s' in fig.layout.yaxis.title.text
    assert 'seconds' in fig.layout.xaxis.title.text
    text = fig.to_json()
    assert 'screening_not_stationarity' in text
    assert 'oracle' in text and 'DEX' in text and 'N=3' in text
    assert fig.layout.yaxis.range is None
    custom = p.curve_figure(rows, 'Model1', block_time=2)
    assert list(custom.data[0].x) == [80, 400, 1200]
    assert list(custom.data[0].y) == [1, 1, 1]


def test_bands_keep_temporal_groups_and_units(rows):
    fig = p.band_figure(rows, 'Model1')
    assert len(fig.data) == 42  # seven metrics, six policies (mint and burn separate)
    for trace in fig.data:
        assert list(trace.x) == [500, 1500, 2500]
        assert len(trace.y) == 3
        assert all(point[0] == 3 for point in trace.customdata)
    fees = [t for t in fig.data if t.meta['metric'] == 'mean_fee']
    assert list(fees[0].y) == [10000, 10000, 10000]
    assert list(fees[0].error_y.array) == [10000, 10000, 10000]
    assert len({t.line.color for t in fig.data[:6]}) == 6
    assert 'not independent' in fig.to_json()
    assert 'bps' in fig.layout.yaxis6.title.text
    assert 'events/s' in fig.layout.yaxis3.title.text


def test_undefined_stays_gap_and_negative_sd_extent_is_not_clamped(rows):
    row = next(r for r in rows if r['metric'] == 'H_per_second'
               and r['policy'] == POLICIES[0] and r['window'] == 'prefix_200_burn_0')
    row.update(mean=None, SD=None, available=2, status='undefined_pair_no_complete_case_selection')
    first = p.curve_figure(rows, 'Model1').data[0]
    assert list(first.y) == [1, None, 1]
    assert first.connectgaps is False
    row.update(mean=-2., SD=5., available=3, status='complete')
    first = p.curve_figure(rows, 'Model1').data[0]
    assert first.y[1] == -2 and first.error_y.array[1] == 5


@pytest.mark.parametrize('change', ['missing', 'duplicate', 'n', 'SD', 'window', 'undefined', 'model'])
def test_incomplete_or_inconsistent_input_rejected(rows, change):
    values = deepcopy(rows)
    if change == 'missing':
        values.pop(0)
    elif change == 'duplicate':
        values.append(values[0])
    elif change == 'model':
        values = []
    else:
        row = values[0]
        row.update({'n': {'n': 9}, 'SD': {'SD': -1},
                    'window': {'start_block': 1},
                    'undefined': {'mean': None}}[change])
    with pytest.raises(ValueError):
        p.curve_figure(values, 'Model1')


def test_real_png_html_manifest_and_readonly_inputs(tmp_path, rows, monkeypatch):
    bundle = tmp_path/'bundle'
    bundle.mkdir()
    design = dict(models=['Model1'], seeds=[410, 411, 412], static_bps=[1, 30, 100],
                  dynamic_policies=list(POLICIES[3:]), horizons=[40, 200, 600],
                  burnin_fractions=[0, .2, .5], band_blocks=200, source_scenario='scenario.yml')
    (bundle/'manifest.json').write_text(json.dumps({'design': design, 'plan': ['frozen parameters']}))
    with (bundle/'summary.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    before = {f.name: f.read_bytes() for f in bundle.iterdir()}
    calls = []
    # This is a renderer IO test, not a claim that synthetic data are verified simulations.
    monkeypatch.setattr(h, 'verify_screen', lambda path: calls.append(path) or {'test_fixture': True})
    monkeypatch.setattr(p.b, '_frozen_base', lambda *args: ({'block_time': 5}, 1))
    output = tmp_path/'plots'
    manifest = p.render_bundle(bundle, output)
    assert calls == [bundle.resolve()]
    assert before == {f.name: f.read_bytes() for f in bundle.iterdir()}
    assert len(manifest['artifact_hashes']) == 5  # four rendered files plus own source
    for name, sha in manifest['artifact_hashes'].items():
        content = (output/name).read_bytes()
        assert hashlib.sha256(content).hexdigest() == sha
        if name.endswith('.png'):
            assert content.startswith(b'\x89PNG\r\n\x1a\n') and len(content) > 10000
        if name.endswith('.html'):
            assert b'Plotly.newPlot' in content
    assert manifest['input_hashes']['summary.csv'] == hashlib.sha256(before['summary.csv']).hexdigest()
    assert json.loads((output/'manifest.json').read_text()) == manifest
    with pytest.raises(FileExistsError):
        p.render_bundle(bundle, output)
    with pytest.raises(ValueError):
        p.render_bundle(bundle, bundle/'forbidden')


def test_failed_verification_does_not_create_output(tmp_path, monkeypatch):
    bundle = tmp_path/'bundle'
    bundle.mkdir()
    def fail(path):
        raise ValueError('Incomplete screen')
    monkeypatch.setattr(h, 'verify_screen', fail)
    with pytest.raises(ValueError, match='Incomplete screen'):
        p.render_bundle(bundle, tmp_path/'plots')
    assert not (tmp_path/'plots').exists()
