"""Focused contract tests for the pure, one-second noise-demand kernel."""

import math
import sys

import pytest


def rate(reference_rate, fee, kappa):
    from core.noise_demand import noise_arrival_rate

    return noise_arrival_rate(reference_rate, fee, kappa)


@pytest.mark.parametrize("reference", [0.0, 0.1, 7, sys.float_info.max])
@pytest.mark.parametrize("kappa", [0.0, 0.5, sys.float_info.max])
def test_one_bps_anchor_preserves_reference_exactly(reference, kappa):
    assert rate(reference, 0.0001, kappa) == reference


@pytest.mark.parametrize("fee", [0.0, 0.0001, 0.001, 0.999])
def test_zero_kappa_preserves_reference_exactly(fee):
    reference = sys.float_info.max
    assert rate(reference, fee, 0.0) == reference


@pytest.mark.parametrize("fee", [0.0, 0.00005, 0.0002, 0.001])
def test_fractional_fee_units_follow_analytic_exponential(fee):
    expected = 3.0 * math.exp(-0.2 * (10000.0 * fee - 1.0))
    assert rate(3.0, fee, 0.2) == pytest.approx(expected)


def test_fee_response_decreases_across_anchor():
    assert rate(5.0, 0.0, 0.2) > 5.0 > rate(5.0, 0.001, 0.2)


def test_kappa_decreases_demand_above_anchor():
    assert rate(5.0, 0.001, 0.1) > rate(5.0, 0.001, 0.2)


def test_kappa_increases_demand_below_anchor():
    assert rate(5.0, 0.0, 0.1) < rate(5.0, 0.0, 0.2)


@pytest.mark.parametrize("factor", [2.0, 10.0])
def test_calibrated_kappa_at_ten_bps(factor):
    assert rate(7.0, 0.001, math.log(factor) / 9.0) == pytest.approx(7.0 / factor)


@pytest.mark.parametrize("fee,kappa", [(0.0, 1000.0), (0.999, sys.float_info.max)])
def test_zero_reference_is_exact_zero_without_exponential_overflow(fee, kappa):
    assert rate(0.0, fee, kappa) == 0.0


def test_underflow_is_allowed_without_a_positive_floor():
    assert rate(1.0, 0.001, 1000.0) == 0.0


@pytest.mark.parametrize("name,index", [("reference_rate", 0), ("fee", 1), ("kappa", 2)])
@pytest.mark.parametrize("invalid", [True, False, math.nan, math.inf, -math.inf, "1", None, 1 + 0j])
def test_invalid_numeric_inputs_raise_named_value_error(name, index, invalid):
    args = [1.0, 0.0001, 0.1]
    args[index] = invalid
    with pytest.raises(ValueError, match=name):
        rate(*args)


@pytest.mark.parametrize("args,name", [
    ((-1.0, 0.0001, 0.1), "reference_rate"),
    ((1.0, -0.0001, 0.1), "fee"),
    ((1.0, 1.0, 0.1), "fee"),
    ((1.0, 2.0, 0.1), "fee"),
    ((1.0, 0.0001, -0.1), "kappa"),
    ((0.0, -0.0001, 0.0), "fee"),
    ((0.0, 0.0001, math.inf), "kappa"),
])
def test_domains_are_validated_before_exact_return_paths(args, name):
    with pytest.raises(ValueError, match=name):
        rate(*args)


@pytest.mark.parametrize("args", [
    (1.0, 0.0, 1000.0),
    (sys.float_info.max, 0.0, 1.0),
    (1.0, 0.999, sys.float_info.max),
])
def test_finite_inputs_with_overflow_raise_informative_value_error(args):
    with pytest.raises(ValueError, match="(?i)overflow"):
        rate(*args)


def test_directional_rates_match_symmetric_kernel_exactly_when_fees_equal():
    from core.noise_demand import directional_noise_arrival_rates

    kappa = math.log(2.0) / 9.0
    for fee in (0.0, 0.0001, 0.001, 0.01):
        r_xy, r_yx, total, p_xy = directional_noise_arrival_rates(0.8, fee, fee, kappa)
        expected = rate(0.8, fee, kappa)
        assert total == expected
        assert r_xy == pytest.approx(0.5 * expected, rel=1e-15)
        assert r_yx == pytest.approx(0.5 * expected, rel=1e-15)
        assert p_xy == 0.5


def test_directional_rates_shift_arrival_probability_toward_cheaper_side():
    from core.noise_demand import directional_noise_arrival_rates

    kappa = math.log(2.0) / 9.0
    r_xy, r_yx, total, p_xy = directional_noise_arrival_rates(1.0, 0.003, 0.0001, kappa)
    assert r_yx > r_xy
    assert total == pytest.approx(r_xy + r_yx, rel=1e-15)
    assert p_xy == pytest.approx(r_xy / total, rel=1e-15)
    assert 0.0 < p_xy < 0.5
    assert r_yx == pytest.approx(0.5, rel=1e-15)


def test_directional_rates_zero_reference_and_validation():
    from core.noise_demand import directional_noise_arrival_rates

    r_xy, r_yx, total, p_xy = directional_noise_arrival_rates(0.0, 0.002, 0.0001, 0.5)
    assert (r_xy, r_yx, total, p_xy) == (0.0, 0.0, 0.0, 0.5)

    with pytest.raises(ValueError, match="fee_x_to_y"):
        directional_noise_arrival_rates(1.0, -0.001, 0.0001, 0.1)
    with pytest.raises(ValueError, match="fee_y_to_x"):
        directional_noise_arrival_rates(1.0, 0.0001, 1.0, 0.1)


def test_all_in_cex_rates_self_stabilize_betancourt_when_floor_binds():
    from core.betancourt_fees import betancourt_stationary_optimal_fees
    from core.noise_demand import all_in_cex_noise_arrival_rates, directional_noise_arrival_rates

    kappa = math.log(2.0) / 9.0
    # Pool overpriced by +25 bps (> 1/alpha ~ 12.98 bps), so Y->X hits f_min=0.1 bps.
    P, m = 2005.0, 2000.0
    quote = betancourt_stationary_optimal_fees(
        dex_price=P,
        oracle_price=m,
        L_active=500_000.0,
        expected_trade_notional_y=37.5,
        noise_fee_kappa=kappa,
        f_min=1e-5,
        f_max=0.05,
    )
    assert quote.fee_y_to_x == pytest.approx(1e-5)
    # Under fee_only, destabilizing Y->X buys overwhelm stabilizing X->Y sells.
    fo_xy, fo_yx, _, fo_p = directional_noise_arrival_rates(1.0, quote.fee_x_to_y, quote.fee_y_to_x, kappa)
    assert fo_yx > fo_xy and fo_p < 0.5
    # Under all_in_cex, stabilizing X->Y sells exceed overpriced Y->X buys (mean reversion).
    ai_xy, ai_yx, ai_tot, ai_p = all_in_cex_noise_arrival_rates(
        1.0, quote.fee_x_to_y, quote.fee_y_to_x, kappa, dex_price=P, oracle_price=m
    )
    assert ai_xy > ai_yx
    assert ai_tot == pytest.approx(ai_xy + ai_yx, rel=1e-15)
    assert 0.5 < ai_p < 1.0

    # Symmetric reversal when pool is underpriced by -25 bps: stabilizing Y->X buys dominate.
    P_lo = 1995.0
    q_lo = betancourt_stationary_optimal_fees(
        dex_price=P_lo,
        oracle_price=m,
        L_active=500_000.0,
        expected_trade_notional_y=37.5,
        noise_fee_kappa=kappa,
        f_min=1e-5,
        f_max=0.05,
    )
    lo_xy, lo_yx, _, lo_p = all_in_cex_noise_arrival_rates(
        1.0, q_lo.fee_x_to_y, q_lo.fee_y_to_x, kappa, dex_price=P_lo, oracle_price=m
    )
    assert lo_yx > lo_xy and 0.0 < lo_p < 0.5


def test_all_in_cex_rates_clamp_negative_cost_and_validate_inputs():
    from core.noise_demand import all_in_cex_noise_arrival_rates

    kappa = math.log(10.0) / 9.0
    # Zero kappa / zero reference rate preserve exact baseline.
    assert all_in_cex_noise_arrival_rates(0.8, 0.002, 0.0001, 0.0, dex_price=2050.0, oracle_price=2000.0) == (
        0.4, 0.4, 0.8, 0.5
    )
    assert all_in_cex_noise_arrival_rates(0.0, 0.002, 0.0001, kappa, dex_price=2050.0, oracle_price=2000.0) == (
        0.0, 0.0, 0.0, 0.5
    )
    # Huge profitable gap on 1 bps static fee clamps negative cost at 0 instead of exploding.
    r_xy, r_yx, tot, p_xy = all_in_cex_noise_arrival_rates(
        1.0, 0.0001, 0.0001, kappa, dex_price=2100.0, oracle_price=2000.0
    )
    assert r_xy == pytest.approx(0.5 * math.exp(kappa), rel=1e-12)
    assert r_yx < r_xy
    assert math.isfinite(tot) and 0.5 < p_xy <= 1.0

    # At P == m, c_{X->Y} = fee_x_to_y and c_{Y->X} = fee_y_to_x / (1 - fee_y_to_x).
    eq_xy, eq_yx, _, _ = all_in_cex_noise_arrival_rates(
        1.0, 0.0001, 0.001, kappa, dex_price=2000.0, oracle_price=2000.0
    )
    assert eq_xy == pytest.approx(0.5, rel=1e-15)
    expected_yx = 0.5 * math.exp(-kappa * (10000.0 * (0.001 / 0.999) - 1.0))
    assert eq_yx == pytest.approx(expected_yx, rel=1e-12)

    with pytest.raises(ValueError, match="dex_price"):
        all_in_cex_noise_arrival_rates(1.0, 0.0001, 0.0001, kappa, dex_price=0.0, oracle_price=2000.0)
    with pytest.raises(ValueError, match="oracle_price"):
        all_in_cex_noise_arrival_rates(1.0, 0.0001, 0.0001, kappa, dex_price=2000.0, oracle_price=-1.0)
