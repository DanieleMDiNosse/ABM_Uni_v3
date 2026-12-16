"""Tests for scripts.analysis.betancourt_campaign (config, math invariants, end-to-end smoke, tamper detection)."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest
import yaml

from scripts.analysis import betancourt_campaign as bc
from scripts.analysis import signal_diagnostics as sd

ROOT = bc.ROOT


def _smoke_cfg(*, eval_seeds=None, workers: int = 2, noise_demand_mode: str = "all_in_cex") -> dict:
    return {
        "schema_version": 1,
        "contract": bc.CONTRACT,
        "scope": "technical_smoke",
        "source_scenario": "configs/scenarios/jedc_revision_feller_v1.yml",
        "noise_demand_mode": noise_demand_mode,
        "sensitivities": ["moderate", "strong"],
        "static_bps": [5, 10, 15, 30],
        "calibration_seeds": [49101],
        "evaluation_seeds": [49201, 49202] if eval_seeds is None else list(eval_seeds),
        "blocks": 8,
        "start_block": 4,
        "workers": workers,
    }


def test_real_pilot_and_production_yaml_configs_validate_and_count() -> None:
    pilot_cfg = yaml.safe_load((ROOT / "configs/experiments/betancourt_campaign_pilot_v1.yml").read_text())
    long_cfg = yaml.safe_load((ROOT / "configs/experiments/betancourt_campaign_long_v1.yml").read_text())
    long_10w_cfg = yaml.safe_load((ROOT / "configs/experiments/betancourt_campaign_long_10w_v1.yml").read_text())
    diag_cfg = yaml.safe_load((ROOT / "configs/experiments/betancourt_fee_only_diagnostic_v1.yml").read_text())

    bc.validate_config(pilot_cfg)
    bc.validate_config(long_cfg)
    bc.validate_config(long_10w_cfg)
    bc.validate_config(diag_cfg)

    pilot_cal = bc.enumerate_calibration_jobs(pilot_cfg)
    pilot_eval = bc.enumerate_evaluation_jobs(pilot_cfg)
    pilot_blocks = bc.enumerate_evaluation_blocks(pilot_cfg)
    assert len(pilot_cal) == 6
    assert len(pilot_eval) == 26
    # Block B must be a pure subset of Block A (0 extra runs).
    block_a_ids = {j["job_id"] for j in pilot_blocks["BlockA_Model1_Elastic"]}
    block_b_ids = {j["job_id"] for j in pilot_blocks["BlockB_A12_Directional"]}
    assert block_b_ids.issubset(block_a_ids)
    assert len(block_b_ids) == 4

    long_cal = bc.enumerate_calibration_jobs(long_cfg)
    long_eval = bc.enumerate_evaluation_jobs(long_cfg)
    assert len(long_cal) == 12
    assert len(long_eval) == 260
    assert len(long_cal) + len(long_eval) == 272
    assert bc.enumerate_calibration_jobs(long_10w_cfg) == long_cal
    assert bc.enumerate_evaluation_jobs(long_10w_cfg) == long_eval

    assert bc.enumerate_calibration_jobs(diag_cfg) == []
    assert len(bc.enumerate_evaluation_jobs(diag_cfg)) == 40


def test_validate_config_rejects_seed_overlaps_and_invalid_windows() -> None:
    # Calibration/evaluation overlap
    bad = _smoke_cfg()
    bad["evaluation_seeds"] = [49101, 49202]
    with pytest.raises(ValueError, match="disjoint"):
        bc.validate_config(bad)

    # Overlap with historical Feller campaign seeds (21001..22010)
    bad = _smoke_cfg()
    bad["calibration_seeds"] = [21001]
    with pytest.raises(ValueError, match="historical"):
        bc.validate_config(bad)

    bad = _smoke_cfg()
    bad["evaluation_seeds"] = [22001]
    with pytest.raises(ValueError, match="historical"):
        bc.validate_config(bad)

    # Smoke overlapping production seeds
    bad = _smoke_cfg()
    bad["evaluation_seeds"] = [42001]
    with pytest.raises(ValueError, match="non-production"):
        bc.validate_config(bad)

    # Window not divisible by 4
    bad = _smoke_cfg()
    bad["blocks"] = 7
    bad["start_block"] = 2
    with pytest.raises(ValueError, match="divisible by 4"):
        bc.validate_config(bad)

    # Invalid scope
    bad = _smoke_cfg()
    bad["scope"] = "unapproved_scope"
    with pytest.raises(ValueError, match="Unsupported scope"):
        bc.validate_config(bad)

    # Invalid noise_demand_mode
    bad = _smoke_cfg(noise_demand_mode="bogus_mode")
    with pytest.raises(ValueError, match="noise_demand_mode"):
        bc.validate_config(bad)


def test_compute_swap_window_metrics_exact_volume_weighted_fee() -> None:
    ledger = {
        "swaps": [
            # Before start_block (ignored)
            {"block": 1, "taker": "noise", "token": "x", "gross_input": 10.0, "m": 2000.0, "fee_rate": 0.01},
            # In window [2, 5):
            # X->Y noise swap: value = 1.0 * 2000 = 2000, fee = 2000 * 0.002 = 4.0
            {"block": 2, "taker": "noise", "token": "x", "gross_input": 1.0, "m": 2000.0, "fee_rate": 0.002},
            # Y->X arb swap: value = 6000, fee = 6000 * 0.004 = 24.0
            {"block": 3, "taker": "arb", "token": "y", "gross_input": 6000.0, "m": 2010.0, "fee_rate": 0.004},
            # At end_block (ignored)
            {"block": 5, "taker": "smart", "token": "y", "gross_input": 1000.0, "m": 2000.0, "fee_rate": 0.05},
        ]
    }
    res = bc.compute_swap_window_metrics(ledger, 2, 5)
    assert math.isclose(res["gross_volume_y_total"], 8000.0, rel_tol=1e-12)
    assert math.isclose(res["swap_fee_flow_y_total"], 28.0, rel_tol=1e-12)
    assert math.isclose(res["effective_fee_vw"], 28.0 / 8000.0, rel_tol=1e-12)
    assert math.isclose(res["effective_fee_noise_vw"], 0.002, rel_tol=1e-12)
    assert math.isclose(res["effective_fee_arb_vw"], 0.004, rel_tol=1e-12)
    assert res["effective_fee_smart_vw"] is None
    assert res["noise_dex_swaps_x_to_y"] == 1
    assert res["arb_dex_swaps_y_to_x"] == 1


def test_directional_a12_selects_adverse_selection_side_and_matches_symmetric_limit() -> None:
    # Build minimal synthetic 3-block native + ledger trajectory.
    # Block 1 opens with P_open=2020 > m_open=2000 (overpriced -> X_to_Y toxic).
    # Block 2 opens with P_open=1980 < m_open=2000 (underpriced -> Y_to_X toxic).
    native_asym = {
        "DEX_price": [2020.0, 1980.0, 2000.0],
        "CEX_price": [2000.0, 2000.0, 2000.0],
        "fee_x_to_y_series": [0.0030, 0.0005, 0.0010],
        "fee_y_to_x_series": [0.0005, 0.0040, 0.0010],
        "fee_series": [0.00175, 0.00225, 0.0010],
    }
    snapshots = []
    for blk in range(-1, 3):
        for coh in ("active", "passive", "seed", "jit"):
            snapshots.append(
                {
                    "block": blk,
                    "cohort": coh,
                    "H_y": -1.0 * (blk + 1) if coh == "active" else 0.0,
                    "fee_flow_y": 2.0 * (blk + 1) if coh == "active" else 0.0,
                    "flash_cost_y": 0.0,
                }
            )
    ledger = {"completed_blocks": 3, "snapshots": snapshots}

    rows = bc.extract_directional_a12_blocks(native_asym, ledger, 1, 3)
    assert len(rows) == 2
    # Block 1: P_open > m_open -> toxic side is X_to_Y (f_prev=0.0030, f_curr=0.0005, disc=0.0040)
    assert math.isclose(rows[0]["f_toxic_prev"], 0.0030, rel_tol=1e-12)
    assert math.isclose(rows[0]["f_toxic_applied"], 0.0005, rel_tol=1e-12)
    assert math.isclose(rows[0]["f_discount_applied"], 0.0040, rel_tol=1e-12)
    expected_b1 = max(0.0, abs(math.log(2020.0 / 2000.0)) + math.log1p(-0.0030))
    assert math.isclose(rows[0]["excess_gap_dir_log"], expected_b1, rel_tol=1e-12)

    # Block 2: P_open < m_open -> toxic side is Y_to_X (f_prev=0.0040, f_curr=0.0010, disc=0.0010)
    assert math.isclose(rows[1]["f_toxic_prev"], 0.0040, rel_tol=1e-12)
    expected_b2 = max(0.0, abs(math.log(1980.0 / 2000.0)) + math.log1p(-0.0040))
    assert math.isclose(rows[1]["excess_gap_dir_log"], expected_b2, rel_tol=1e-12)

    # Symmetric reduction check against signal_diagnostics.extract_block_signal_and_lvr
    native_sym = {
        "DEX_price": [2020.0, 1980.0, 2000.0],
        "CEX_price": [2000.0, 2000.0, 2000.0],
        "fee_x_to_y_series": [0.0020, 0.0025, 0.0015],
        "fee_y_to_x_series": [0.0020, 0.0025, 0.0015],
        "fee_series": [0.0020, 0.0025, 0.0015],
    }
    dir_rows = bc.extract_directional_a12_blocks(native_sym, ledger, 1, 3)
    sym_rows = sd.extract_block_signal_and_lvr(native_sym, ledger, 1, 3)
    for dr, sr in zip(dir_rows, sym_rows):
        assert math.isclose(dr["raw_gap_log"], sr["raw_gap_log"], rel_tol=1e-12)
        assert math.isclose(dr["excess_gap_dir_log"], sr["excess_gap_log"], rel_tol=1e-12)
        assert math.isclose(dr["lvr_flow_residual_y"], sr["lvr_flow_residual_y"], rel_tol=1e-12)


def test_end_to_end_smoke_validate_compute_verify_resume_and_tamper(tmp_path: Path) -> None:
    cfg = _smoke_cfg(eval_seeds=[49201, 49202], workers=2)
    out_dir = tmp_path / "smoke_campaign"

    # 1. --validate-only touches zero files.
    val = bc.run_campaign(cfg, out_dir, validate_only=True)
    assert val["validated"] is True
    assert val["calibration_jobs"] == 6
    assert val["evaluation_jobs"] == 52
    assert val["total_unique_jobs"] == 58
    assert not out_dir.exists()

    # 2. Full compute run.
    res = bc.run_campaign(cfg, out_dir)
    assert res["completed"] is True
    assert res["calibration_computed"] == 6
    assert res["evaluation_computed"] == 52
    assert res["verification"]["verified"] is True

    # Non-overwrite guard: refusing to overwrite without --resume.
    with pytest.raises(FileExistsError):
        bc.run_campaign(cfg, out_dir)

    # Check reports exist, are non-empty, and conservation holds tightly.
    rep_dir = out_dir / "reports"
    for fname in bc.REPORT_FILES:
        assert (rep_dir / fname).is_file()
    camp_sum = json.loads((rep_dir / "campaign_summary.json").read_text())
    assert camp_sum["max_conservation_err_y"] < 1e-8
    assert camp_sum["total_unique_runs"] == 58

    # Check frozen benchmarks match exact calibration formula.
    frozen = json.loads((out_dir / "benchmarks_frozen.json").read_text())
    for ckey in ("Model1__moderate", "Model1__strong", "Model0__moderate"):
        cell = frozen["cells"][ckey]
        la_run = cell["calibration_runs"]["linear_asymmetric"][0]
        tx_run = cell["calibration_runs"]["toxicity"][0]
        assert math.isclose(cell["matched_betancourt"], la_run["effective_fee_vw"], rel_tol=1e-12)
        assert math.isclose(cell["matched_toxicity"], tx_run["midpoint_time_mean"], rel_tol=1e-12)

    # Check summary.csv and paired_contrasts.csv contain finite SD/MCSE with N=2 eval seeds.
    with (rep_dir / "summary.csv").open() as fh:
        sum_rows = list(csv.DictReader(fh))
    la_mod = next(
        r
        for r in sum_rows
        if r["model"] == "Model1"
        and r["sensitivity"] == "moderate"
        and r["jit"] == "off"
        and r["policy"] == "linear_asymmetric"
        and r["cohort"] == "ordinary"
    )
    assert int(la_mod["n_seeds"]) == 2
    assert math.isfinite(float(la_mod["H_y_mean"]))
    assert math.isfinite(float(la_mod["H_y_SD"]))
    assert math.isfinite(float(la_mod["H_y_MCSE"]))
    assert math.isfinite(float(la_mod["mean_abs_gap_bps_mean"]))
    assert math.isfinite(float(la_mod["max_abs_gap_bps_mean"]))
    assert math.isfinite(float(la_mod["end_abs_gap_bps_mean"]))

    with (rep_dir / "jit_erosion.csv").open() as fh:
        jit_rows = list(csv.DictReader(fh))
    assert any(
        r["contrast_kind"] == "erosion_off_minus_on"
        and r["policy_or_pair"] == "linear_asymmetric_minus_matched_betancourt"
        and r["metric"] == "H_y"
        for r in jit_rows
    )

    # 3. --verify is strictly read-only.
    before_mtimes = {str(p.relative_to(out_dir)): p.stat().st_mtime_ns for p in sorted(out_dir.rglob("*"))}
    ver = bc.run_campaign(cfg, out_dir, verify_only=True)
    assert ver["verified"] is True
    after_mtimes = {str(p.relative_to(out_dir)): p.stat().st_mtime_ns for p in sorted(out_dir.rglob("*"))}
    assert before_mtimes == after_mtimes

    # 4. --resume computes zero cells and preserves all run-cell hashes/mtimes & report hashes.
    before_report_hashes = json.loads((rep_dir / "complete.json").read_text())["report_hashes"]
    run_files_before = {
        str(p.relative_to(out_dir)): p.stat().st_mtime_ns for p in sorted((out_dir / "runs").rglob("*"))
    }
    res_resume = bc.run_campaign(cfg, out_dir, resume=True)
    assert res_resume["calibration_computed"] == 0
    assert res_resume["calibration_cached"] == 6
    assert res_resume["evaluation_computed"] == 0
    assert res_resume["evaluation_cached"] == 52
    run_files_after = {
        str(p.relative_to(out_dir)): p.stat().st_mtime_ns for p in sorted((out_dir / "runs").rglob("*"))
    }
    assert run_files_before == run_files_after
    after_report_hashes = json.loads((rep_dir / "complete.json").read_text())["report_hashes"]
    assert before_report_hashes == after_report_hashes

    # 5. Tamper detection: modifying benchmarks_frozen.json fails --verify.
    bf_path = out_dir / "benchmarks_frozen.json"
    bf_backup = bf_path.read_text()
    tampered = json.loads(bf_backup)
    tampered["cells"]["Model1__moderate"]["matched_betancourt"] += 1e-4
    bf_path.write_text(json.dumps(tampered, indent=2))
    with pytest.raises(ValueError, match="mismatch"):
        bc.run_campaign(cfg, out_dir, verify_only=True)
    bf_path.write_text(bf_backup)

    # Tamper detection: modifying a cell native.json fails --verify.
    any_native = next((out_dir / "runs").glob("*/attempt-*/native.json"))
    native_backup = any_native.read_text()
    any_native.write_text(native_backup + " ")
    with pytest.raises(ValueError, match="hash mismatch"):
        bc.run_campaign(cfg, out_dir, verify_only=True)
    any_native.write_text(native_backup)

    # Restoring makes --verify pass cleanly again.
    assert bc.run_campaign(cfg, out_dir, verify_only=True)["verified"] is True
