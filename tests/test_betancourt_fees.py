"""Unit and property tests for Baggiani-Herdegen-Sánchez-Betancourt dynamic fees."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import expm

from core.betancourt_fees import (
    betancourt_stationary_optimal_fees,
    betancourt_th41_tridiagonal_fees,
    expected_trade_notional_y,
)


def test_expected_trade_notional_y_exact_lognormal_mean() -> None:
    assert expected_trade_notional_y(2.5, 1.5) == pytest.approx(math.exp(2.5 + 0.5 * 1.5**2), rel=1e-15)
    assert expected_trade_notional_y(0.0, 0.0) == 1.0


@pytest.mark.parametrize("mu,sigma", [
    (True, 1.0),
    (1.0, False),
    (math.nan, 1.0),
    (1.0, math.inf),
    (1.0, -0.1),
    (1000.0, 0.0),
])
def test_expected_trade_notional_y_rejects_invalid_inputs(mu, sigma) -> None:
    with pytest.raises(ValueError):
        expected_trade_notional_y(mu, sigma)


def test_tridiagonal_solver_matches_direct_expm_on_paper_section_4_1_parameters() -> None:
    """Verify exact diagonal symmetrization matches direct dense expm to machine precision."""
    # Paper Section 4.1 calibration: p^2=1e8 (L=1e4), y0=1000, m=100, lam=50, k=2, delta=0.5, tau=0.5
    L = 1e4
    p2 = L * L
    m = 100.0
    lam = 50.0
    k = 2.0
    dy = 0.5
    tau = 0.5
    N = 20

    y_grid = 1000.0 + np.arange(-N, N + 1, dtype=float) * dy
    dim = len(y_grid)
    phi_y = p2 / y_grid
    A = np.zeros((dim, dim), dtype=float)
    for i in range(dim):
        if i < dim - 1:
            A[i, i + 1] = lam * math.exp(k * (phi_y[i] - phi_y[i + 1] - m * dy) - 1.0)
        if i > 0:
            A[i, i - 1] = lam * math.exp(k * (m * dy - (phi_y[i - 1] - phi_y[i])) - 1.0)
    w_ref = expm(A * tau) @ np.ones(dim)

    for idx in (10, 15, 20, 25, 30):
        y_val = y_grid[idx]
        P_val = p2 / (y_val * y_val)
        p_ref = (1.0 + math.log(w_ref[idx] / w_ref[idx + 1])) / (k * (phi_y[idx] - phi_y[idx + 1]))
        m_ref = (1.0 + math.log(w_ref[idx] / w_ref[idx - 1])) / (k * (phi_y[idx - 1] - phi_y[idx]))
        p_sym, m_sym = betancourt_th41_tridiagonal_fees(
            dex_price=P_val,
            oracle_price=m,
            L_active=L,
            lam_sell=lam,
            lam_buy=lam,
            k_notional_inv=k,
            delta_y=dy,
            tau=tau,
            grid_half_width=N,
            phi=0.0,
        )
        assert p_sym == pytest.approx(p_ref, abs=1e-13)
        assert m_sym == pytest.approx(m_ref, abs=1e-13)


@pytest.mark.parametrize("gap_bps", [-30.0, -10.0, -5.0, 0.0, 5.0, 10.0, 30.0])
def test_stationary_closed_form_matches_large_tau_large_grid_thm41_limit(gap_bps: float) -> None:
    """Closed-form stationary unbounded fees match Theorem 4.1/6.1 as tau->inf, N->inf, phi=0."""
    m = 2000.0
    P = m * math.exp(gap_bps * 1e-4)
    L = 50_000.0
    V_bar = expected_trade_notional_y(2.5, 1.5)
    kappa = math.log(2.0) / 9.0

    quote = betancourt_stationary_optimal_fees(
        dex_price=P,
        oracle_price=m,
        L_active=L,
        expected_trade_notional_y=V_bar,
        noise_fee_kappa=kappa,
        f_min=0.0,
        f_max=0.5,
    )
    p_num, m_num = betancourt_th41_tridiagonal_fees(
        dex_price=P,
        oracle_price=m,
        L_active=L,
        lam_sell=0.08,
        lam_buy=0.08,
        k_notional_inv=quote.k_notional_inv,
        delta_y=quote.delta_y,
        tau=1e9,
        grid_half_width=300,
        phi=0.0,
    )
    # Finite-N boundary residual is O(1/N^2) < 0.05 bps at N=300.
    assert abs(quote.p_star_raw - p_num) * 1e4 < 0.05
    assert abs(quote.m_star_raw - m_num) * 1e4 < 0.05


@pytest.mark.parametrize("gap_bps", [-8.0, -3.0, 0.0, 3.0, 8.0])
def test_unclamped_effective_quotes_center_symmetrically_on_oracle_price(gap_bps: float) -> None:
    """Exact algebraic identity: (1 - f_xy)*Z_+ = m*(1 - 1/alpha) and Z_-/(1 - f_yx) = m*(1 + 1/alpha)."""
    m = 2000.0
    P = m * math.exp(gap_bps * 1e-4)
    L = 50_000.0
    V_bar = expected_trade_notional_y(2.5, 1.5)
    kappa = math.log(2.0) / 9.0  # 1/alpha ~ 12.98 bps > |gap_bps| so both sides unclamped

    q = betancourt_stationary_optimal_fees(
        dex_price=P,
        oracle_price=m,
        L_active=L,
        expected_trade_notional_y=V_bar,
        noise_fee_kappa=kappa,
        f_min=0.0,
        f_max=0.5,
    )
    assert 0.0 < q.fee_x_to_y < 0.5
    assert 0.0 < q.fee_y_to_x < 0.5

    Z_plus = P / (1.0 + q.epsilon_impact)
    Z_minus = P / (1.0 - q.epsilon_impact)
    effective_sell = (1.0 - q.fee_x_to_y) * Z_plus
    effective_buy = Z_minus / (1.0 - q.fee_y_to_x)

    assert effective_sell == pytest.approx(m * (1.0 - 1.0 / q.alpha), rel=1e-12)
    assert effective_buy == pytest.approx(m * (1.0 + 1.0 / q.alpha), rel=1e-12)
    assert 0.5 * (effective_sell + effective_buy) == pytest.approx(m, rel=1e-12)


def test_directional_monotonicity_in_mispricing_and_elasticity() -> None:
    m = 2000.0
    L = 50_000.0
    V_bar = 40.0
    kappa_lo = math.log(2.0) / 9.0
    kappa_hi = math.log(10.0) / 9.0

    q_high = betancourt_stationary_optimal_fees(
        dex_price=2002.0, oracle_price=m, L_active=L,
        expected_trade_notional_y=V_bar, noise_fee_kappa=kappa_lo,
        f_min=1e-5, f_max=0.05,
    )
    q_low = betancourt_stationary_optimal_fees(
        dex_price=1998.0, oracle_price=m, L_active=L,
        expected_trade_notional_y=V_bar, noise_fee_kappa=kappa_lo,
        f_min=1e-5, f_max=0.05,
    )
    q_zero_lo = betancourt_stationary_optimal_fees(
        dex_price=m, oracle_price=m, L_active=L,
        expected_trade_notional_y=V_bar, noise_fee_kappa=kappa_lo,
        f_min=1e-5, f_max=0.05,
    )
    q_zero_hi = betancourt_stationary_optimal_fees(
        dex_price=m, oracle_price=m, L_active=L,
        expected_trade_notional_y=V_bar, noise_fee_kappa=kappa_hi,
        f_min=1e-5, f_max=0.05,
    )

    assert q_high.fee_x_to_y > q_zero_lo.fee_x_to_y > q_high.fee_y_to_x
    assert q_low.fee_y_to_x > q_zero_lo.fee_y_to_x > q_low.fee_x_to_y
    # Higher demand elasticity => lower equilibrium markup (~ 1/alpha).
    assert q_zero_hi.fee_x_to_y < q_zero_lo.fee_x_to_y
    assert q_zero_hi.fee_y_to_x < q_zero_lo.fee_y_to_x


def test_negative_rebates_are_clamped_to_f_min_and_large_impact_is_continuous() -> None:
    # Large positive mispricing (+100 bps) makes raw m* negative -> clamped to f_min.
    q_big_gap = betancourt_stationary_optimal_fees(
        dex_price=2020.0, oracle_price=2000.0, L_active=50_000.0,
        expected_trade_notional_y=40.0, noise_fee_kappa=math.log(2.0) / 9.0,
        f_min=1e-4, f_max=0.05,
    )
    assert q_big_gap.m_star_raw < 0.0
    assert q_big_gap.fee_y_to_x == 1e-4
    assert q_big_gap.fee_x_to_y > 0.01

    # Shallow pool where single expected trade exceeds virtual reserve (eps >= 1):
    # continuous limit m* = -1 => fee_y_to_x = f_min, fee_x_to_y remains finite.
    q_shallow = betancourt_stationary_optimal_fees(
        dex_price=2000.0, oracle_price=2000.0, L_active=0.5,
        expected_trade_notional_y=100.0, noise_fee_kappa=math.log(2.0) / 9.0,
        f_min=1e-4, f_max=0.05,
    )
    assert q_shallow.epsilon_impact >= 1.0
    assert q_shallow.m_star_raw == -1.0
    assert q_shallow.fee_y_to_x == 1e-4
    assert 1e-4 <= q_shallow.fee_x_to_y <= 0.05


@pytest.mark.parametrize("bad_kwargs", [
    dict(noise_fee_kappa=0.0),
    dict(noise_fee_kappa=-0.1),
    dict(noise_fee_kappa=True),
    dict(dex_price=0.0),
    dict(oracle_price=-1.0),
    dict(L_active=0.0),
    dict(expected_trade_notional_y=0.0),
    dict(f_min=-0.001),
    dict(f_min=0.02, f_max=0.01),
    dict(f_max=1.0),
])
def test_validation_rejects_invalid_domain_inputs(bad_kwargs) -> None:
    base = dict(
        dex_price=2000.0,
        oracle_price=2000.0,
        L_active=50_000.0,
        expected_trade_notional_y=40.0,
        noise_fee_kappa=0.1,
        f_min=1e-4,
        f_max=0.05,
    )
    base.update(bad_kwargs)
    with pytest.raises(ValueError):
        betancourt_stationary_optimal_fees(**base)
