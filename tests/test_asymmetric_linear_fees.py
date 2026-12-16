"""Tests for Baggiani-Herdegen-Sánchez-Betancourt directional dynamic fees."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict

import pytest

from core.betancourt_fees import expected_trade_notional_y
from core.noise_demand import directional_noise_arrival_rates
from core.utils import load_simulation_parameters
from scripts.run import _linear_asymmetric_fee_targets, simulate

_KAPPA_HALF = math.log(2.0) / 9.0


def _base_simulate_kwargs(tmp_path, **overrides: Any) -> Dict[str, Any]:
    params: Dict[str, Any] = dict(
        config_name="asym_fee_test",
        block_time=2,
        T=1,
        seed=1,
        liquidity_for_gif=False,
        light_mode=False,
        cex_mu=0.0,
        cex_sigma=0.0,
        smart_trades_per_block=0.0,
        noise_trades_per_block=0.0,
        N_LP=2,
        passive_lp_share=1.0,
        tau=5,
        narrow_mints_per_block=0.0,
        passive_mints_per_block=0.0,
        passive_burns_per_block=0.0,
        w_min_ticks=10,
        w_max_ticks=100,
        basis_half_life=1,
        slope_s=1.0,
        binom_n=0,
        binom_p=0.5,
        trader_mean=2.5,
        trader_sigma=1.5,
        theta_T=1.0,
        slippage_tolerance=0.01,
        passive_width_pct=10.0,
        passive_width_ticks=None,
        mint_mu=2.5,
        mint_sigma=1.0,
        theta_TP=1.0,
        theta_SL=1.0,
        k_out_min=1,
        k_out_max=1,
        initial_binom_N=50,
        initial_total_L=50_000.0,
        fee_mode="linear_asymmetric",
        f0=0.0013,
        f_min=0.00001,
        f_max=0.05,
        fee_half_life=2,
        k_sigma=1.0,
        k_basis=0.0,
        fee_step_bps_min=0.0,
        fee_step_bps_max=500.0,
        noise_fee_kappa=_KAPPA_HALF,
        visualize=False,
        skip_step=0,
        results_root=tmp_path,
        verbose=False,
    )
    params.update(overrides)
    return params


def test_linear_asymmetric_fee_targets_raise_x_to_y_fee_when_dex_price_is_high():
    V_bar = expected_trade_notional_y(2.5, 1.5)
    sell_x_fee, sell_y_fee, signal = _linear_asymmetric_fee_targets(
        dex_price=2002.0,
        oracle_price=2000.0,
        L_active=50_000.0,
        expected_trade_notional_y=V_bar,
        noise_fee_kappa=_KAPPA_HALF,
        f_min=0.00001,
        f_max=0.05,
    )

    assert signal == pytest.approx(math.log(2002.0) - math.log(2000.0), rel=1e-15)
    assert sell_x_fee > sell_y_fee
    # Baseline markup 1/alpha ~ 12.98 bps; +10 bps mispricing => ~22.8 vs ~2.8 bps.
    assert 0.0020 < sell_x_fee < 0.0025
    assert 0.0001 < sell_y_fee < 0.0005


def test_linear_asymmetric_fee_targets_raise_y_to_x_fee_when_dex_price_is_low():
    V_bar = expected_trade_notional_y(2.5, 1.5)
    sell_x_fee, sell_y_fee, signal = _linear_asymmetric_fee_targets(
        dex_price=1998.0,
        oracle_price=2000.0,
        L_active=50_000.0,
        expected_trade_notional_y=V_bar,
        noise_fee_kappa=_KAPPA_HALF,
        f_min=0.00001,
        f_max=0.05,
    )

    assert signal == pytest.approx(math.log(1998.0) - math.log(2000.0), rel=1e-15)
    assert sell_y_fee > sell_x_fee
    assert 0.0020 < sell_y_fee < 0.0025
    assert 0.0001 < sell_x_fee < 0.0005


def test_linear_asymmetric_fee_targets_equal_markup_at_zero_mispricing():
    V_bar = expected_trade_notional_y(2.5, 1.5)
    sell_x_fee, sell_y_fee, signal = _linear_asymmetric_fee_targets(
        dex_price=2000.0,
        oracle_price=2000.0,
        L_active=50_000.0,
        expected_trade_notional_y=V_bar,
        noise_fee_kappa=_KAPPA_HALF,
        f_min=0.00001,
        f_max=0.05,
    )

    assert signal == 0.0
    # At P = m, both fees sit at ~ 1/alpha - eps (~12.82 bps), with slight input-fee
    # curvature difference m*/(1+m*) vs p*.
    assert sell_x_fee == pytest.approx(1.0 / (10000.0 * _KAPPA_HALF), abs=5e-5)
    assert sell_y_fee == pytest.approx(1.0 / (10000.0 * _KAPPA_HALF), abs=5e-5)


def test_simulate_rejects_zero_noise_fee_kappa_before_creating_outputs(tmp_path):
    target_dir = tmp_path / "should_not_exist"
    with pytest.raises(ValueError, match="noise_fee_kappa > 0"):
        simulate(**_base_simulate_kwargs(target_dir, noise_fee_kappa=0.0))
    assert not target_dir.exists()


def test_simulate_records_directional_fees_bands_and_noise_rates(tmp_path):
    out = simulate(**_base_simulate_kwargs(
        tmp_path,
        T=3,
        cex_mu=0.0008,  # CEX drifts above DEX => DEX cheap => Y_to_X fee rises
        noise_trades_per_block=None,
        noise_trades_per_second=0.4,
        smart_trades_per_block=None,
        smart_trades_per_second=0.0,
        flash_loan_fee=0.0001,
        rng_protocol="indexed_v1",
        accounting_trace=True,
    ))

    assert out["fee_mode"] == "linear_asymmetric"
    assert out["fee_use_ewma"] is False
    assert len(out["fee_x_to_y_series"]) == 3
    assert len(out["fee_y_to_x_series"]) == 3
    assert len(out["noise_arrival_rate_series"]) == 3
    assert len(out["noise_x_to_y_arrival_rate_series"]) == 3
    assert len(out["noise_y_to_x_arrival_rate_series"]) == 3

    # Block 1 has CEX > DEX (positive drift), so Y_to_X is adverse direction.
    assert out["fee_y_to_x_series"][1] > out["fee_x_to_y_series"][1]

    # Exact directional noise arrival intensities match directional_noise_arrival_rates.
    for t in range(3):
        r_xy, r_yx, total, _ = directional_noise_arrival_rates(
            0.4,
            out["fee_x_to_y_series"][t],
            out["fee_y_to_x_series"][t],
            _KAPPA_HALF,
        )
        assert out["noise_x_to_y_arrival_rate_series"][t] == pytest.approx(r_xy, rel=1e-14)
        assert out["noise_y_to_x_arrival_rate_series"][t] == pytest.approx(r_yx, rel=1e-14)
        assert out["noise_arrival_rate_series"][t] == pytest.approx(total, rel=1e-14)

    # Diagnostic no-arb band uses directional fees (not midpoint pool.f).
    flash_mult = 1.0001
    # Block 0 validated snapshot is m0=2000.0; block t validated snapshot is CEX_price[t-1].
    m_refs = [2000.0, float(out["CEX_price"][0]), float(out["CEX_price"][1])]
    for t in range(3):
        expected_lo = m_refs[t] * (1.0 - out["fee_y_to_x_series"][t]) / flash_mult
        expected_hi = m_refs[t] * flash_mult / (1.0 - out["fee_x_to_y_series"][t])
        assert float(out["band_lo"][t]) == pytest.approx(expected_lo, rel=1e-12)
        assert float(out["band_hi"][t]) == pytest.approx(expected_hi, rel=1e-12)

    # Verify RNG receipt explicitly tags directional noise demand model.
    receipt = json.loads(Path(out["rng_protocol"]["receipt_path"]).read_text(encoding="utf-8"))
    assert receipt["effective_exogenous_spec"]["noise_demand"]["model"] == (
        "exponential_committed_directional_fee_1bps_v1"
    )


def test_linear_asymmetric_can_ewma_smooth_signed_gap(tmp_path):
    raw = simulate(**_base_simulate_kwargs(
        tmp_path / "raw",
        T=2,
        cex_mu=0.0008,
        fee_use_ewma=False,
    ))
    smoothed = simulate(**_base_simulate_kwargs(
        tmp_path / "smoothed",
        T=2,
        cex_mu=0.0008,
        fee_half_life=2,
        fee_use_ewma=True,
    ))

    assert raw["fee_use_ewma"] is False
    assert smoothed["fee_use_ewma"] is True
    assert abs(smoothed["fee_signal_series"][1]) < abs(raw["fee_signal_series"][1])
    assert smoothed["fee_y_to_x_series"][1] < raw["fee_y_to_x_series"][1]


def test_linear_asymmetric_visualize_plots_both_directional_fee_traces(tmp_path):
    out = simulate(**_base_simulate_kwargs(
        tmp_path,
        T=5,
        cex_mu=0.0005,
        visualize=True,
        skip_step=0,
    ))
    html_files = list(tmp_path.rglob("*7_fee_steps*.html"))
    assert len(html_files) == 1
    html_text = html_files[0].read_text(encoding="utf-8")
    assert "X→Y fee" in html_text
    assert "Y→X fee" in html_text
    assert len(out["fee_x_to_y_series"]) == 5


def test_directional_noise_demand_favors_discounted_side_statistically(tmp_path):
    """Distribution sanity check: large negative gap makes X_to_Y cheaper, shifting noise volume."""
    out = simulate(**_base_simulate_kwargs(
        tmp_path,
        T=40,
        block_time=5,
        seed=7,
        cex_mu=0.0004,  # CEX trends above DEX -> Y_to_X expensive, X_to_Y discounted
        noise_trades_per_block=None,
        noise_trades_per_second=3.0,
        smart_trades_per_block=None,
        smart_trades_per_second=0.0,
        noise_fee_kappa=math.log(10.0) / 9.0,
        rng_protocol="indexed_v1",
        accounting_trace=True,
    ))
    mean_r_xy = sum(out["noise_x_to_y_arrival_rate_series"][1:]) / 39.0
    mean_r_yx = sum(out["noise_y_to_x_arrival_rate_series"][1:]) / 39.0
    assert mean_r_xy > mean_r_yx

    ledger = json.loads(Path(out["accounting"]["path"]).read_text(encoding="utf-8"))
    noise_x_swaps = sum(1 for s in ledger["swaps"] if s["taker"] == "noise" and s["token"] == "x")
    noise_y_swaps = sum(1 for s in ledger["swaps"] if s["taker"] == "noise" and s["token"] == "y")
    assert noise_x_swaps > noise_y_swaps


def test_linear_asymmetric_holds_fees_in_liquidity_desert(tmp_path):
    """When pool.L_active == 0 (desert), Betancourt controller holds fees without error."""
    out = simulate(**_base_simulate_kwargs(
        tmp_path,
        T=3,
        initial_total_L=0.0,
        f0=0.0013,
    ))
    assert out["fee_x_to_y_series"] == [0.0013, 0.0013, 0.0013]
    assert out["fee_y_to_x_series"] == [0.0013, 0.0013, 0.0013]


def test_betancourt_scenario_yamls_validate_in_cli_and_webapp():
    from abm_webapp.config import validate_scenario

    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "configs/scenarios/betancourt_asymmetric_model1.yml",
        "configs/scenarios/betancourt_asymmetric_smoke.yml",
    ):
        path = repo_root / rel
        assert path.is_file(), f"Missing scenario YAML: {rel}"
        fee_mode, params = load_simulation_parameters(path, simulate_func=simulate)
        assert fee_mode == "linear_asymmetric"
        assert params["fee_mode"] == "linear_asymmetric"
        assert params["noise_fee_kappa"] > 0.0

        validated, err = validate_scenario(path.read_text(encoding="utf-8"))
        assert err == "", f"Webapp validation failed for {rel}: {err}"
        assert validated is not None
        assert validated["simulate"]["fee_mode"] == "linear_asymmetric"
        assert validated["simulate"]["noise_fee_kappa"] > 0.0
