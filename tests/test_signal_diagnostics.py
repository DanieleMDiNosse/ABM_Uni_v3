"""Unit tests for A12 opening price-gap signal vs block flow LVR diagnostics."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml

from scripts.analysis import signal_diagnostics as s

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/experiments/jedc_A12_signal_diagnostics_v1.yml'


def test_opening_gap_and_block_flow_lvr_conservation():
    """Opening gap at block t uses close[t-1]; block flow LVR sums to window residual."""
    native = {
        'DEX_price': [2000.0, 2020.0, 2010.0, 2050.0],
        'CEX_price': [2000.0, 2000.0, 2010.0, 2000.0],
        'fee_series': [0.0005, 0.0010, 0.0020, 0.0015],
    }
    # Snapshots for blocks -1, 0, 1, 2, 3 across active and passive
    snapshots = []
    cum_H = [0.0, -1.0, -3.5, -2.5, -6.0]
    cum_F = [0.0, 0.5, 2.0, 2.5, 5.0]
    for idx, block in enumerate([-1, 0, 1, 2, 3]):
        snapshots.append({
            'block': block,
            'cohort': 'active',
            'H_y': 0.6 * cum_H[idx],
            'fee_flow_y': 0.6 * cum_F[idx],
            'flash_cost_y': 0.0,
            'fee_mtm_y': 999.0 * idx,  # MTM revaluation must never enter flow LVR
        })
        snapshots.append({
            'block': block,
            'cohort': 'passive',
            'H_y': 0.4 * cum_H[idx],
            'fee_flow_y': 0.4 * cum_F[idx],
            'flash_cost_y': 0.0,
            'fee_mtm_y': -500.0 * idx,
        })
        snapshots.append({
            'block': block,
            'cohort': 'seed',
            'H_y': -100.0 * idx,
            'fee_flow_y': 50.0 * idx,
            'flash_cost_y': 0.0,
            'fee_mtm_y': 0.0,
        })
    ledger = {'completed_blocks': 4, 'block_time': 5, 'seed': 1701, 'snapshots': snapshots}
    rows = s.extract_block_signal_and_lvr(native, ledger, start_block=1, end_block=4)
    assert [r['block'] for r in rows] == [1, 2, 3]

    # Block 1 uses close[0]: DEX=2000, CEX=2000, fee=0.0005 -> g=0, B=0
    assert rows[0]['raw_gap_log'] == 0.0
    assert rows[0]['excess_gap_log'] == 0.0
    # Block 1 flow: dF = 2.0 - 0.5 = 1.5, dH = -3.5 - (-1.0) = -2.5 -> LVR = 4.0
    assert math.isclose(rows[0]['lvr_flow_residual_y'], 4.0, abs_tol=1e-12)

    # Block 2 uses close[1]: DEX=2020, CEX=2000, fee=0.0010
    expected_g2 = abs(math.log(2020.0) - math.log(2000.0))
    expected_b2 = -math.log1p(-0.0010)
    assert math.isclose(rows[1]['raw_gap_log'], expected_g2, abs_tol=1e-12)
    assert math.isclose(rows[1]['excess_gap_log'], max(0.0, expected_g2 - expected_b2), abs_tol=1e-12)
    # Block 2 flow: dF = 2.5 - 2.0 = 0.5, dH = -2.5 - (-3.5) = +1.0 -> LVR = -0.5 (negative LVR retained!)
    assert math.isclose(rows[1]['lvr_flow_residual_y'], -0.5, abs_tol=1e-12)

    # Window conservation: sum of block flow LVR over [1, 4) equals window ordinary LVR residual
    window_dF = cum_F[4] - cum_F[1]
    window_dH = cum_H[4] - cum_H[1]
    assert math.isclose(sum(r['lvr_flow_residual_y'] for r in rows), window_dF - window_dH, abs_tol=1e-12)


def test_correlation_handles_constant_series_and_retains_zeros_and_negatives():
    """Constant series yield undefined (None), never zero or epsilon."""
    const_res = s.compute_correlation_pair([0.0, 0.0, 0.0, 0.0], [1.0, -0.5, 2.0, 0.0])
    assert const_res['status'] == 'constant_series_undefined'
    assert const_res['pearson_r'] is None
    assert const_res['spearman_rho'] is None

    valid = s.compute_correlation_pair([0.0, 1.0, 2.0, 3.0], [-0.5, 0.2, 1.1, 2.5])
    assert valid['status'] == 'ok'
    assert valid['n'] == 4
    assert valid['pearson_r'] > 0.95
    assert valid['spearman_rho'] == 1.0


def test_canonical_a12_design_and_seed_freshness(tmp_path):
    """Verify A12 config schema, T>=1500 requirement, and disjoint seeds."""
    c = yaml.safe_load(CONFIG.read_text())
    jobs = s.plan(c)
    assert len(jobs) == 12
    assert {j['policy'] for j in jobs} == set(s.POLICIES)
    assert {j['seed'] for j in jobs} == {1701, 1702, 1703}
    assert (c['blocks'], c['start_block']) == (1500, 300)

    prior = tmp_path / 'configs/foreign.yml'
    prior.parent.mkdir(parents=True)
    prior.write_text(yaml.safe_dump({'seeds': [1701]}))
    with pytest.raises(ValueError, match='seed'):
        s.check_fresh_seeds([1701, 1702, 1703], tmp_path)
