"""Tests for P4 scientific synthesis & audit over verified Feller v2_32w reports."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_ROOT = ROOT / 'abm_results/scenarios/jedc_revision_feller_v2_32w_20261124'


def test_stats_and_pareto_frontier_math():
    from scripts.analysis import analyze_feller_p4 as p4

    s = p4.sample_stats([1.0, 2.0, 3.0, 4.0])
    assert s['n'] == 4
    assert s['mean'] == pytest.approx(2.5)
    assert s['sd'] == pytest.approx(math.sqrt(5.0 / 3.0))
    assert s['mcse'] == pytest.approx(math.sqrt(5.0 / 3.0) / 2.0)
    assert s['n_pos'] == 4 and s['n_neg'] == 0

    empty = p4.sample_stats([None, None])
    assert empty['n'] == 0 and empty['mean'] is None and empty['sd'] is None and empty['mcse'] is None

    # Pareto frontier: (100, 0.01) non-dominated, (20, 0.30) non-dominated, (15, 0.20) dominated by (20, 0.30)
    pts = [
        dict(model='Model1', policy='high_fee', H_mean=100.0, share_mean=0.01),
        dict(model='Model1', policy='dynamic', H_mean=20.0, share_mean=0.30),
        dict(model='Model1', policy='dominated', H_mean=15.0, share_mean=0.20),
    ]
    out = {r['policy']: r for r in p4.pareto_frontier(pts)}
    assert out['high_fee']['nondominated'] is True
    assert out['dynamic']['nondominated'] is True
    assert out['dominated']['nondominated'] is False
    assert out['dominated']['dominated_by'] == 'dynamic'


def test_erosion_ratio_undefined_when_baseline_nonpositive():
    from scripts.analysis import analyze_feller_p4 as p4

    assert p4.descriptive_erosion_pct(24.0, 12.0) == pytest.approx(50.0)
    assert p4.descriptive_erosion_pct(0.0, 5.0) is None
    assert p4.descriptive_erosion_pct(-100.0, -50.0) is None


def test_real_p4_audit_and_export_on_verified_v2_32w_bundle(tmp_path):
    if not (SCENARIO_ROOT / 'reports' / 'A05-E' / 'complete.json').is_file():
        pytest.skip('Downloaded v2_32w reports not present in this checkout')

    from scripts.analysis import analyze_feller_p4 as p4

    out_dir = tmp_path / 'p4_out'
    summary = p4.run_p4_analysis(SCENARIO_ROOT, out_dir)

    # Audit assertions
    assert summary['audit']['stages_verified'] == 8
    assert summary['audit']['csv_files_verified'] == 88
    assert summary['audit']['total_memberships'] == 1006
    assert summary['audit']['unique_canonical_runs'] == 726
    assert summary['audit']['max_accounting_conservation_err'] < 1e-7

    # Key structural assertions on outputs
    assert (out_dir / 'p4_summary.json').is_file()
    for name in ('a05e_frontier.csv', 'a05e_temporal_bands.csv', 'a07_jit_erosion.csv', 'historical_comparison.csv'):
        path = out_dir / name
        assert path.is_file()
        with path.open() as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) > 0

    # Non-overwrite guard
    with pytest.raises(FileExistsError):
        p4.run_p4_analysis(SCENARIO_ROOT, out_dir)

    # Verify JSON is strict finite JSON
    json.loads((out_dir / 'p4_summary.json').read_text())

    # Verify A07 static_100bps has null erosion ratio (negative baseline Goff)
    a07_rows = {r['reference']: r for r in summary['a07']['contrasts']}
    assert a07_rows['static_100bps']['erosion_pct'] is None
    assert a07_rows['matched_toxicity']['erosion_pct'] is not None


def test_audit_rejects_corrupted_csv_hash(tmp_path):
    if not (SCENARIO_ROOT / 'reports' / 'A12' / 'complete.json').is_file():
        pytest.skip('Downloaded v2_32w reports not present in this checkout')
    import shutil

    from scripts.analysis import analyze_feller_p4 as p4

    copy_root = tmp_path / 'bundle'
    shutil.copytree(SCENARIO_ROOT / 'reports' / 'A12', copy_root / 'reports' / 'A12')
    target = copy_root / 'reports' / 'A12' / 'summary.csv'
    target.write_text(target.read_text() + '\n')
    with pytest.raises(ValueError, match='hash|mismatch'):
        p4.verify_report_hashes(copy_root / 'reports', stages=('A12',))
