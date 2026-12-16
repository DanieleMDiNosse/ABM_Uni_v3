---
title: Asymmetric Dynamic Fees Paper Summary
nav_order: 7
---

# Asymmetric Dynamic Fees Paper Summary

Source: Baggiani, Herdegen, and Sánchez-Betancourt, “Optimal Dynamic Fees in Automated Market Makers,” arXiv:2506.02869v3 (2026; supersedes v1 reading note).

This note summarizes the paper’s model, its dynamic-liquidity extension (v3 Section 6), and the exact stationary unbounded limit of Theorems 4.1 and 6.1 implemented in `core/betancourt_fees.py` (wired into `fee_mode: linear_asymmetric` in `scripts/run.py`).

## Scientific claim

An AMM that can set direction-specific dynamic fees should charge different fees for buys and sells. The optimal policy has two regimes:

1. raise the fee on the trade direction that is attractive to arbitrageurs, thereby reducing adverse-selection flow; and
2. lower, possibly subsidize, the opposite direction to attract noise traders and increase useful trading volume.

The paper’s simulations find that these asymmetric dynamic fees collect more fee revenue than constant fees, and that simple linear approximations are close to the computed optimal policies for the reported parameter sets.

## Model object

The venue is a constant-product AMM with two assets:

- `X`: riskless asset / numéraire;
- `Y`: risky asset;
- `S_t`: external CEX/oracle midprice of `Y` in units of `X`;
- `Z(y)`: AMM instantaneous exchange rate when the pool holds quantity `y` of risky asset `Y`.

Trades move the risky-asset inventory on a discrete grid:

- a sell into the AMM increases AMM inventory from `y` to `y + Δ⁺(y)`;
- a buy from the AMM decreases AMM inventory from `y` to `y - Δ⁻(y)`.

The paper uses two direction-specific proportional fee functions:

- `p(t, y)`: fee for selling `Y` into the AMM;
- `m(t, y)`: fee for buying `Y` from the AMM.

The fee-adjusted exchange rates faced by liquidity takers are:

```text
sell Y into AMM:  Z_p⁺(y) = (1 - p(y)) Z⁺(y)
buy Y from AMM:  Z_m⁻(y) = (1 + m(y)) Z⁻(y)
```

Fees are collected in units of `X` outside the pool. In the paper’s mathematical problem, `p` and `m` are not constrained to `[0, 1]`; negative fees are allowed and mean the venue pays liquidity takers to trade in that direction. For this repository, any implementation should explicitly decide whether negative fees are allowed or whether the schedule is clipped to existing `f_min`/`f_max` bounds.

## Liquidity-taker arrival model

Buy and sell arrivals are controlled point processes. Their intensities depend exponentially on the profitability of trading against the AMM relative to the external price. In simplified form:

```text
λ_buy  increases when buying Y from the AMM is cheap relative to S_t
λ_sell increases when selling Y to the AMM is expensive relative to S_t
```

The paper uses an Avellaneda-Stoikov-style sensitivity parameter `k > 0`. Larger `k` means liquidity-taker arrivals are more sensitive to price differences; smaller `k` means the AMM needs stronger fee incentives to shape flow.

The venue maximizes expected cumulative fee revenue, optionally minus a penalty for AMM/oracle price misalignment:

```text
E[ cumulative fees - ∫ P(Y_t, S_t) dt ]
```

A common penalty studied in the paper is:

```text
P(Y_t, S_t) = φ ( Z(Y_t) - S_t )²
```

where `φ ≥ 0` controls how much the venue values keeping the AMM quote aligned with the external price.

## Fee schedule 1: exact HJB optimizer

The general dynamic-programming solution gives optimal direction-specific fees in terms of the reduced value function `g(t, y, s)`:

```text
p*(t, y) = [g(t, y, s) - g(t, y + Δ⁺(y), s)] / [Z⁺(y) Δ⁺(y)]
           + 1 / [k Z⁺(y) Δ⁺(y)]

m*(t, y) = [g(t, y, s) - g(t, y - Δ⁻(y), s)] / [Z⁻(y) Δ⁻(y)]
           + 1 / [k Z⁻(y) Δ⁻(y)]
```

Interpretation:

- the first term is a marginal continuation-value term: how much future venue value changes if inventory moves one grid step;
- the second term is a positive markup term controlled by demand sensitivity `k` and trade size/notional.

This is the economically clean object, but it requires solving the HJB/value-function problem and is not the simplest implementation target for an ABM experiment.

## Fee schedule 2: constant-oracle approximation

Section 4 assumes a constant external price `S_t = S_0` (`σ = 0`). With the transform `exp(k g(t, y)) = w(t, y)`, the nonlinear HJB becomes a linear ODE system. The resulting optimal fees are:

```text
p*(t, y_i) = [1 + log( w(t, y_i) / w(t, y_{i+1}) )] / [k Z⁺(y_i) Δ⁺(y_i)]

m*(t, y_i) = [1 + log( w(t, y_i) / w(t, y_{i-1}) )] / [k Z⁻(y_i) Δ⁻(y_i)]
```

where `w(t, y_i)` is obtained from a matrix exponential over the inventory grid.

Main qualitative pattern when `φ = 0`:

- if the AMM price is high relative to the external price (`Z(y) > S_t`), selling `Y` into the AMM is attractive to arbitrageurs; the AMM raises the sell fee `p` and lowers the buy fee `m`;
- if the AMM price is low relative to the external price (`Z(y) < S_t`), buying `Y` from the AMM is attractive to arbitrageurs; the AMM raises the buy fee `m` and lowers the sell fee `p`.

Around the reference inventory `y_0`, the paper shows that a linear approximation to `p*` and `m*` closely matches the optimal curves for its baseline parameters.

Effect of `k`:

- smaller `k` means order flow is less sensitive to mispricing;
- optimal fees increase roughly like `1/k` in the reported limiting analysis.

Effect of `φ`:

- for `φ = 0`, the policy mainly separates arbitrage-penalizing and noise-attracting regimes;
- for larger `φ`, the policy increasingly tries to keep the AMM quote aligned with the external price, changing both the slope and level of the asymmetric fees.

## Fee schedule 3: second-order stochastic-oracle approximation

Section 5 allows a stochastic external price:

```text
S_t = S_0 + σ W_t
```

The paper uses a second-order approximation with constant trade sizes `δ⁺` and `δ⁻`. The reduced value function is approximated by a quadratic form:

```text
g(t, y, s) = y² A(t) + y B(t, s) + C(t, s)
B(t, s) = s b₁(t) + b₀(t)
```

The resulting fees are linear in inventory `y` and external price `s`:

```text
p*(t, y) = -[(2y + δ⁺) A(t) + B(t, s)] / Z⁺(y)
           + 1 / [k Z⁺(y) δ⁺]

m*(t, y) = -[(-2y + δ⁻) A(t) - B(t, s)] / Z⁻(y)
           + 1 / [k Z⁻(y) δ⁻]
```

The paper emphasizes that these fees:

- are direction-specific (`p*` for sells, `m*` for buys);
- depend linearly on inventory and external price under the approximation;
- do not depend directly on `σ` in the final fee formula, although `σ` enters the value-function approximation problem;
- preserve the same two-regime economic intuition: penalize the arbitrage direction and subsidize or cheapen the opposite direction.

## Implementation in ABM_Uni_v3 (`core/betancourt_fees.py`, `fee_mode: linear_asymmetric`)

`arXiv:2506.02869v3` extends Theorem 4.1 to stochastic/dynamic pool depth $p_t^2$ (Section 6, Theorem 6.1), showing that under locally non-reactive depth updates the tridiagonal HJB generator $\mathbf{A}(p_t, s_t)$ retains the exact same matrix-exponential structure evaluated at current pool depth $p_t$.

In `ABM_Uni_v3`, a Uniswap v3 pool is locally a constant-product curve with virtual depth $p_t = L_t$ (`pool.L_active`), virtual risky reserve $y_t = L_t / \sqrt{P_t}$ (`token0`), and expected risky trade size $\bar{\delta}_t = \bar{V}_Y / m_t$ where $\bar{V}_Y = \exp(\mu_T + \tfrac{1}{2}\sigma_T^2)$.

By exact diagonal symmetrization $\mathbf{A} = D S D^{-1}$ of the Theorem 4.1 / 6.1 tridiagonal generator, taking the stationary unbounded limit ($\tau \to \infty$, $N \to \infty$, $\phi = 0$, $\lambda^+ = \lambda^-$ — eliminating artificial reserve walls and finite shutdown horizons that do not exist in Uniswap v3) gives the closed-form solution with zero arbitrary controller gains:

$$
\mathfrak{p}^*_t = \frac{1}{k\,Z_+(y_t)\,\bar{\delta}_t} + \left(1 - \frac{m_t}{Z_+(y_t)}\right)
= 1 + \frac{m_t}{P_t}(1 + \epsilon_t)\left(\frac{1}{\alpha} - 1\right),
$$

$$
\mathfrak{m}^*_t = \frac{1}{k\,Z_-(y_t)\,\bar{\delta}_t} + \left(\frac{m_t}{Z_-(y_t)} - 1\right)
= \frac{m_t}{P_t}(1 - \epsilon_t)\left(1 + \frac{1}{\alpha}\right) - 1,
$$

where $\epsilon_t = \bar{\delta}_t / y_t = \bar{V}_Y \sqrt{P_t} / (m_t L_t)$ and $\alpha = 10000\,\kappa_{\text{bps}}$ (`k = alpha / V_bar`) comes directly from the exponential noise-demand sensitivity `noise_fee_kappa > 0` in `core/noise_demand.py` (Section 2 of v3, with unmodeled Poisson $c^a = 0$).

Exact algebraic conversion to non-negative Uniswap v3 input-deducted fees (no rebates):

- `X_to_Y` (sell risky `token0`): $f_{X\to Y}^{\text{raw}} = \mathrm{clip}(\mathfrak{p}^*_t, f_{\min}, f_{\max})$
- `Y_to_X` (buy risky `token0`): $f_{Y\to X}^{\text{raw}} = \mathrm{clip}(\max(0, \mathfrak{m}^*_t) / (1 + \max(0, \mathfrak{m}^*_t)), f_{\min}, f_{\max})$

The simulator applies the shared bounded step rule (`fee_step_bps_min`/`fee_step_bps_max`) at block open, drives directional noise arrivals via `core.noise_demand.directional_noise_arrival_rates`, and provides runnable scenarios in `configs/scenarios/betancourt_asymmetric_model1.yml` and `configs/scenarios/betancourt_asymmetric_smoke.yml`. See `docs/fee_schedules.md#6-linear_asymmetric` for full operational details and diagnostics.

## Known limitations of this implementation

- **Negative fees (rebates) disabled:** the paper’s unconstrained HJB allows $\mathfrak{p}^*, \mathfrak{m}^* < 0$; this implementation floors rebates at $f_{\min} \ge 0$ to remain compatible with non-negative Uniswap v3 input fees.
- **Arbitrage intensity $c^a$ omitted from $k$:** `ABM_Uni_v3` models deterministic per-block arbitrage rather than Poisson arbitrage with linear intensity $c^a(Z-S)^+\Delta$, so $k = 10000\,\kappa_{\text{bps}}/\bar{V}_Y$ uses only the observable noise-demand elasticity.
- **Stationary zero-penalty baseline ($\tau \to \infty, \phi = 0$):** the finite-horizon / $\phi > 0$ tridiagonal eigensolver is provided in `core.betancourt_fees.betancourt_th41_tridiagonal_fees` for mathematical verification, while the simulator executes the exact stationary unbounded limit so `simulate(...)` keeps its JEDC-compatible signature with zero free hyperparameters.
- **Endogenous concentrated liquidity:** unlike the paper's exogenous single-curve CPMM, Uniswap v3 has multiple tick bands and endogenous LP mint/burn/rebalance behavior; the controller uses the local active virtual depth $L_t$ at block open and holds fees unchanged during a liquidity desert (`L_active <= EPS_LIQ`).
