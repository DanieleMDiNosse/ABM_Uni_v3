"""Optimal dynamic asymmetric fees from Baggiani, Herdegen, and Sánchez-Betancourt.

Implements the stationary unbounded limit (horizon tau -> inf, inventory grid
half-width N -> inf, running penalty phi = 0, symmetric baseline arrivals
lambda+ = lambda-) of Theorems 4.1 and 6.1 from:

    Leonardo Baggiani, Martin Herdegen, and Leandro Sánchez-Betancourt,
    "Optimal Dynamic Fees in Automated Market Makers", arXiv:2506.02869v3 (2026).

Mapping to ABM_Uni_v3 conventions
---------------------------------
In the paper, X is the riskless numéraire and Y is the risky asset.
In ABM_Uni_v3, token0 (`X`) is the risky asset (e.g. ETH), token1 (`Y`) is the
riskless numéraire (e.g. USDC), and prices are quoted in `token1 per token0`:

- Pool marginal price: ``P_t = pool.price = S_pool ** 2`` (corresponds to ``Z(y)``)
- External CEX/oracle midprice: ``m_t = ref.m`` (corresponds to ``S_t``)
- Local Uniswap v3 virtual CPMM depth: ``p_t = L_t = pool.L_active`` so that
  ``x_virt * y_virt = L_t ** 2`` (corresponds to paper depth ``p ** 2``) and
  level function ``phi(y) = L_t ** 2 / y``
- Local virtual risky reserve: ``y_t = L_t / sqrt(P_t)`` (units: token0)
- Expected trade notional: ``V_bar = exp(trader_mean + 0.5 * trader_sigma ** 2)``
  (units: token1), giving expected risky trade size ``delta_y = V_bar / m_t``
  (units: token0)
- Exponential noise-demand sensitivity: ``core.noise_demand`` uses
  ``lambda_noise(f) = lambda_ref * exp(-kappa_bps * (10000 * f - 1))``, which
  matches the paper's ``c^n * exp(-alpha * fee)`` with ``alpha = 10000 * kappa_bps``
  (dimensionless). From Section 2 (eq. for aggregate ``k`` with ``c^a = 0``),
  ``k = alpha / V_bar`` (units: ``token1 ** -1``).

Exact stationary unbounded formulas (Theorems 4.1 & 6.1)
--------------------------------------------------------
Let ``eps = delta_y / y_t = V_bar * sqrt(P_t) / (m_t * L_t)`` denote the
dimensionless finite-trade local CPMM impact. The discrete-trade exchange rates
for selling (``X_to_Y``) and buying (``Y_to_X``) ``delta_y`` units of token0 are:

    Z_+(y_t) = (phi(y_t) - phi(y_t + delta_y)) / delta_y = P_t / (1 + eps),
    Z_-(y_t) = (phi(y_t - delta_y) - phi(y_t)) / delta_y = P_t / (1 - eps)  (eps < 1).

By exact diagonal symmetrization ``A = D S D^{-1}`` of the tridiagonal HJB
generator in Theorems 4.1 and 6.1, taking ``tau -> inf`` and ``N -> inf`` with
``phi = 0`` and ``lambda+ = lambda-`` yields:

    p* = 1 / (k * Z_+(y_t) * delta_y) + (1 - m_t / Z_+(y_t))
       = 1 + (m_t / P_t) * (1 + eps) * (1 / alpha - 1),

    m* = 1 / (k * Z_-(y_t) * delta_y) + (m_t / Z_-(y_t) - 1)
       = (m_t / P_t) * (1 - eps) * (1 + 1 / alpha) - 1    (eps < 1; limit -1 as eps -> 1^-).

Algebraic conversion to Uniswap v3 input-deducted fees (non-negative)
---------------------------------------------------------------------
- ``X_to_Y`` (trader sells token0 into pool): effective price is
  ``(1 - f_{X->Y}) * Z_+ = (1 - p*) * Z_+``, so ``f_{X->Y} = p*``.
- ``Y_to_X`` (trader buys token0 from pool using token1): effective price is
  ``Z_- / (1 - f_{Y->X}) = (1 + m*) * Z_-``, so ``f_{Y->X} = m* / (1 + m*)``.

Because negative fees (rebates) are disabled in the current ABM, ``m* <= 0`` is
floored at ``0`` before conversion and both input fees are clamped to
``[f_min, f_max]``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np
from scipy.linalg import eigh_tridiagonal


def _validate_finite_real(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number, not a boolean")
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite representable real number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def expected_trade_notional_y(trader_mean: float, trader_sigma: float) -> float:
    """Return exact lognormal mean trade notional E[V_Y] in token1 units.

    Traders draw ``log(V_Y) ~ Normal(trader_mean, trader_sigma**2)``, so
    ``E[V_Y] = exp(trader_mean + 0.5 * trader_sigma**2)``.
    """
    mu = _validate_finite_real(trader_mean, name="trader_mean")
    sigma = _validate_finite_real(trader_sigma, name="trader_sigma")
    if sigma < 0.0:
        raise ValueError("trader_sigma must be >= 0")
    exponent = mu + 0.5 * sigma * sigma
    if not math.isfinite(exponent):
        raise ValueError("expected_trade_notional_y exponent overflow")
    try:
        notional = math.exp(exponent)
    except OverflowError as exc:
        raise ValueError("expected_trade_notional_y overflow") from exc
    if not math.isfinite(notional) or notional <= 0.0:
        raise ValueError("expected_trade_notional_y must be finite and strictly positive")
    return notional


@dataclass(frozen=True)
class BetancourtFeeQuote:
    """Block-open optimal directional fee target and exact model diagnostics."""

    fee_x_to_y: float
    fee_y_to_x: float
    p_star_raw: float
    m_star_raw: float
    log_gap: float
    alpha: float
    k_notional_inv: float
    delta_y: float
    y_virtual: float
    epsilon_impact: float


def betancourt_stationary_optimal_fees(
    *,
    dex_price: float,
    oracle_price: float,
    L_active: float,
    expected_trade_notional_y: float,
    noise_fee_kappa: float,
    f_min: float,
    f_max: float,
) -> BetancourtFeeQuote:
    """Compute exact stationary unbounded Thm 4.1 / 6.1 directional Uniswap v3 fees.

    Parameters
    ----------
    dex_price : float
        Pool marginal price P_t (token1 per token0), strictly positive.
    oracle_price : float
        External reference/CEX price m_t (token1 per token0), strictly positive.
    L_active : float
        Current active Uniswap v3 liquidity L_t (local virtual CPMM depth p_t),
        strictly positive.
    expected_trade_notional_y : float
        Expected trade size V_bar in token1 (numéraire), strictly positive.
    noise_fee_kappa : float
        Noise-demand semi-elasticity kappa in bps^-1 (from ``core.noise_demand``),
        strictly positive so ``alpha = 10000 * kappa > 0`` and optimal fees are finite.
    f_min, f_max : float
        Non-negative Uniswap v3 input-fee bounds satisfying ``0 <= f_min <= f_max < 1``.

    Returns
    -------
    BetancourtFeeQuote
        Clamped Uniswap v3 input fees ``(fee_x_to_y, fee_y_to_x)`` and raw paper
        quantities ``(p_star_raw, m_star_raw, ...)``.
    """
    P = _validate_finite_real(dex_price, name="dex_price")
    m = _validate_finite_real(oracle_price, name="oracle_price")
    L = _validate_finite_real(L_active, name="L_active")
    V_bar = _validate_finite_real(expected_trade_notional_y, name="expected_trade_notional_y")
    kappa = _validate_finite_real(noise_fee_kappa, name="noise_fee_kappa")
    f_lo = _validate_finite_real(f_min, name="f_min")
    f_hi = _validate_finite_real(f_max, name="f_max")

    if P <= 0.0:
        raise ValueError("dex_price must be > 0")
    if m <= 0.0:
        raise ValueError("oracle_price must be > 0")
    if L <= 0.0:
        raise ValueError("L_active must be > 0")
    if V_bar <= 0.0:
        raise ValueError("expected_trade_notional_y must be > 0")
    if kappa <= 0.0:
        raise ValueError(
            "noise_fee_kappa must be > 0 for Betancourt optimal dynamic fees "
            "(Corollary 4.2: optimal fees diverge as 1/k when demand is inelastic)"
        )
    if not (0.0 <= f_lo <= f_hi < 1.0):
        raise ValueError("fee bounds must satisfy 0 <= f_min <= f_max < 1")

    alpha = 10000.0 * kappa
    k_inv_y = alpha / V_bar
    y_virtual = L / math.sqrt(P)
    delta_y = V_bar / m
    eps = delta_y / y_virtual
    ratio = m / P
    inv_alpha = 1.0 / alpha
    log_gap = math.log(P) - math.log(m)

    # Exact stationary unbounded limit of Theorems 4.1 & 6.1 (phi = 0, lam+ = lam-):
    #   p* = 1 / (k * Z_+(y) * delta_y) + (1 - m / Z_+(y))
    #   m* = 1 / (k * Z_-(y) * delta_y) + (m / Z_-(y) - 1)
    p_star_raw = 1.0 + ratio * (1.0 + eps) * (inv_alpha - 1.0)
    if eps < 1.0:
        m_star_raw = ratio * (1.0 - eps) * (1.0 + inv_alpha) - 1.0
    else:
        # Exact continuous limit as y_virtual -> delta_y^+ (Z_- -> +inf).
        m_star_raw = -1.0

    # Exact algebraic mapping from paper fees (p*, m*) to non-negative Uni v3 input fees:
    #   X_to_Y: (1 - f_xy) Z_+ = (1 - p*) Z_+   => f_xy = p*
    #   Y_to_X: Z_- / (1 - f_yx) = (1 + m*) Z_- => f_yx = m* / (1 + m*)
    fee_x_to_y = min(max(p_star_raw, f_lo), f_hi)
    m_nonneg = max(0.0, m_star_raw)
    fee_y_to_x_input = m_nonneg / (1.0 + m_nonneg)
    fee_y_to_x = min(max(fee_y_to_x_input, f_lo), f_hi)

    return BetancourtFeeQuote(
        fee_x_to_y=fee_x_to_y,
        fee_y_to_x=fee_y_to_x,
        p_star_raw=p_star_raw,
        m_star_raw=m_star_raw,
        log_gap=log_gap,
        alpha=alpha,
        k_notional_inv=k_inv_y,
        delta_y=delta_y,
        y_virtual=y_virtual,
        epsilon_impact=eps,
    )


def betancourt_th41_tridiagonal_fees(
    *,
    dex_price: float,
    oracle_price: float,
    L_active: float,
    lam_sell: float,
    lam_buy: float,
    k_notional_inv: float,
    delta_y: float,
    tau: float,
    grid_half_width: int = 40,
    phi: float = 0.0,
) -> tuple[float, float]:
    """Exact finite-horizon Theorem 4.1 / 6.1 solver via diagonal symmetrization.

    Solves ``w(tau) = exp(A * tau) @ 1`` for the tridiagonal HJB generator ``A``
    using the exact similarity transform ``A = D S D^{-1}`` with real symmetric
    tridiagonal ``S`` (preventing overflow/underflow for arbitrarily large ``tau``).

    Returns raw paper fees ``(p_star, m_star)`` interpolated at ``y_now = L / sqrt(P)``.
    Primarily serves as a falsifiable verification oracle for the closed-form
    stationary unbounded limit ``betancourt_stationary_optimal_fees``.
    """
    P = _validate_finite_real(dex_price, name="dex_price")
    m = _validate_finite_real(oracle_price, name="oracle_price")
    L = _validate_finite_real(L_active, name="L_active")
    lp = _validate_finite_real(lam_sell, name="lam_sell")
    lm = _validate_finite_real(lam_buy, name="lam_buy")
    k = _validate_finite_real(k_notional_inv, name="k_notional_inv")
    dy = _validate_finite_real(delta_y, name="delta_y")
    horizon = _validate_finite_real(tau, name="tau")
    penalty = _validate_finite_real(phi, name="phi")

    if P <= 0.0 or m <= 0.0 or L <= 0.0:
        raise ValueError("dex_price, oracle_price, and L_active must be > 0")
    if lp <= 0.0 or lm <= 0.0 or k <= 0.0 or dy <= 0.0 or horizon <= 0.0:
        raise ValueError("lam_sell, lam_buy, k_notional_inv, delta_y, and tau must be > 0")
    if penalty < 0.0:
        raise ValueError("phi must be >= 0")
    if isinstance(grid_half_width, bool) or not isinstance(grid_half_width, int) or grid_half_width < 2:
        raise ValueError("grid_half_width must be an integer >= 2")

    p2 = L * L
    y0 = L / math.sqrt(m)
    y_now = L / math.sqrt(P)
    n_needed = int(math.ceil(abs(y_now - y0) / dy)) + 2
    N = max(grid_half_width, n_needed)
    if y0 - N * dy <= 0.0:
        raise ValueError("inventory grid extends to non-positive y; reduce grid_half_width or delta_y")

    y_grid = y0 + np.arange(-N, N + 1, dtype=float) * dy
    dim = len(y_grid)
    phi_y = p2 / y_grid
    Z_y = p2 / (y_grid * y_grid)

    # Similarity diagonal D = diag(exp(log_d)) satisfying S = D^{-1} A D symmetric:
    #   d_{i+1} / d_i = sqrt(A_{i+1, i} / A_{i, i+1})
    log_d = (
        0.5 * np.arange(dim, dtype=float) * math.log(lm / lp)
        + k * (m * (y_grid - y0) + (phi_y - p2 / y0))
    )
    log_d_shift = log_d - float(np.min(log_d))

    diag = -k * penalty * (Z_y - m) ** 2
    off = np.full(dim - 1, math.exp(-1.0) * math.sqrt(lp * lm), dtype=float)
    evals, evecs = eigh_tridiagonal(diag, off)

    rhs = np.exp(-log_d_shift)
    mu_max = float(evals[-1])
    w_tilde = evecs @ (np.exp((evals - mu_max) * horizon) * (evecs.T @ rhs))
    log_w = log_d_shift + np.log(np.maximum(w_tilde, 1e-300))

    dx_steps = phi_y[:-1] - phi_y[1:]
    p_grid = (1.0 + log_w[:-1] - log_w[1:]) / (k * dx_steps)
    m_grid = (1.0 + log_w[1:] - log_w[:-1]) / (k * dx_steps)

    p_star = float(np.interp(y_now, y_grid[:-1], p_grid))
    m_star = float(np.interp(y_now, y_grid[1:], m_grid))
    return p_star, m_star
