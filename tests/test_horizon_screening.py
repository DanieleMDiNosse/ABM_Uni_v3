"""Horizon comparisons must preserve windows, physical time, and seed identity."""
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from core.accounting import summarize_window
from scripts.analysis import benchmark_fees as b
from scripts.analysis import screen_horizons as h


def design() -> dict[str, Any]:
    return dict(schema_version=1, scope='horizon_screening_not_final',
                source_scenario='configs/scenarios/jedc_revision_A05_benchmark_pilot.yml',
                prior_design='configs/experiments/jedc_A05_benchmark_pilot.yml',
                models=['Model1', 'Model0'], seeds=[510, 511], static_bps=[1],
                dynamic_policies=['volatility_dex'], horizons=[2, 4, 6], burnin_fractions=[0., .5],
                band_blocks=2, max_workers=1)


def test_windows_include_prefix_burnins_and_equal_nonoverlapping_bands():
    windows = h.windows(design())
    assert {(r['start'], r['end']) for r in windows if r['kind'] == 'band'} == {(0, 2), (2, 4), (4, 6)}
    assert len({r['window'] for r in windows}) == len(windows)
    assert any(r['start'] == 3 and r['end'] == 6 and r['kind'] == 'prefix' for r in windows)


@pytest.mark.parametrize('field,value', [('seeds', [110]), ('horizons', [4, 2]),
                                       ('band_blocks', 4), ('max_workers', True),
                                       ('burnin_fractions', [0., 1.]), ('scope', 'final')])
def test_invalid_or_reused_seed_design_rejected(field, value):
    c = design()
    c[field] = value
    with pytest.raises(ValueError):
        h.validate_design(c)


@pytest.mark.parametrize('model', ['Model1', 'Model0'])
@pytest.mark.parametrize('policy', ['static', 'volatility_dex', 'volatility_cex', 'toxicity'])
def test_actual_native_prefixes_do_not_depend_on_terminal_horizon(tmp_path, model, policy):
    _, base = b.load_simulation_parameters(b.ROOT/design()['source_scenario'], b.simulate)
    records = []
    for end in [3, 6]:
        c = design() | dict(blocks=end, start_block=0)
        params: dict[str, Any] = b._run_params(base, c, model, 510, dict(fee_mode=policy))
        params['results_root'] = str(tmp_path/str(end))
        native = b.simulate(**params)
        records.append((native, json.loads(Path(native['accounting']['path']).read_text())))
    for key in b.NATIVE_KEYS:
        np.testing.assert_array_equal(records[0][0][key], np.asarray(records[1][0][key])[:3])
    short = records[0][1]
    long = records[1][1]
    assert short['snapshots'] == [r for r in long['snapshots'] if r['block'] < 3]
    for field in ['paid', 'transfers', 'swaps', 'segments', 'activity', 'financing']:
        assert short[field] == [r for r in long[field] if r['block'] < 3]


@pytest.fixture(scope='module')
def sample_run(tmp_path_factory):
    _, base = b.load_simulation_parameters(b.ROOT/design()['source_scenario'], b.simulate)
    p = tmp_path_factory.mktemp('horizon_native')
    native = b.simulate(**(b._run_params(base, dict(blocks=6, start_block=0), 'Model1', 510,
                                      dict(fee_mode='volatility_dex')) | dict(results_root=str(p))))
    return native, json.loads(Path(native['accounting']['path']).read_text())


def test_rates_are_endpoint_changes_divided_by_window_seconds(sample_run):
    native, data = sample_run
    rows = h.window_rows(design(), 'Model1', 'volatility_dex', 510, data, native)
    for row in rows:
        a, z = row['start_block'], row['end_block_exclusive']
        target = next(x for x in summarize_window(data, a, z) if x['cohort'] == row['cohort'])
        assert row['H_y'] == target['H_y']
        assert row['duration_seconds'] == (z-a)*data['block_time']
        assert row['H_per_second'] == target['H_y']/row['duration_seconds']
        assert row['mint_per_second'] == target['mint_count']/row['duration_seconds']
        dex = sum(native['smart_router_dex_exec_count'][a:z])
        cex = sum(native['smart_router_cex_exec_count'][a:z])
        assert row['smart_dex_share'] == (dex/(dex+cex) if dex+cex else None)
        assert row['mean_fee'] == pytest.approx(np.mean(native['fee_series'][a:z]))


def test_band_contrasts_pair_seeds_and_do_not_count_bands_as_replicas():
    rows = [dict(model='Model1', policy='static_1bps', cohort='ordinary', seed=seed,
                 window=f'band_{start}_{start+2}', kind='band', start_block=start,
                 end_block_exclusive=start+2, H_per_second=value)
            for seed, a, z in [(510, 1., 2.), (511, 4., 7.)]
            for start, value in [(0, a), (2, z)]]
    c = design() | dict(models=['Model1'], dynamic_policies=[], horizons=[2, 4])
    values = h.band_contrasts(list(reversed(rows)), c, metrics=['H_per_second'])
    assert len(values) == 1
    assert values[0]['n'] == 2
    assert values[0]['mean_difference'] == 2.
    assert values[0]['SD_difference'] == pytest.approx(np.sqrt(2))
    with pytest.raises(ValueError):
        h.band_contrasts(rows[:-1], c, metrics=['H_per_second'])


def test_real_parallel_screen_retains_artifacts_and_readonly_verify(tmp_path):
    c = design() | dict(models=['Model1'], seeds=[510], max_workers=2)
    out = tmp_path/'screen'
    result = h.run_screen(c, out)
    assert result['trajectories_verified'] == 2
    assert result['simulation_max_blocks'] == 6
    assert (out/'window_replicas.csv').is_file()
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob('*') if p.is_file()}
    assert h.verify_screen(out, c) == result
    assert before == {p.relative_to(out): p.read_bytes() for p in out.rglob('*') if p.is_file()}
    assert h.run_screen(c, out, resume=True) == result
    with pytest.raises(FileExistsError):
        h.run_screen(c, out)
    changed = deepcopy(c)
    changed['seeds'] = [511]
    with pytest.raises(ValueError):
        h.verify_screen(out, changed)
