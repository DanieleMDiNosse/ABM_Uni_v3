---
title: Fee Schedules
nav_order: 6
---

# Fee Schedules

This page documents the fee controllers implemented in `scripts/run.py`. It describes the controller signals, the supported fee modes, the optional EWMA smoothing switch, and the shared commit/reveal update logic.

## Shared EWMA State

Several controllers can smooth a noisy per-step observation series $x_t$ with an exponentially weighted moving average:

$$ v_t = \lambda v_{t-1} + (1-\lambda)x_t $$

The implementation parameterizes the decay by `fee_half_life`:

$$ \lambda = \exp\left(-\frac{\ln 2}{\tau_{\text{hl}}}\right) \quad\Rightarrow\quad \alpha = 1-\lambda $$
where $\tau_{\text{hl}}$ is the half-life in simulation steps.

The YAML/simulation parameter `fee_use_ewma` controls whether the controller observation is smoothed before it is mapped to a fee target:

- `fee_use_ewma: true` uses the EWMA state $v_t$.
- `fee_use_ewma: false` uses the raw observation $x_t$ directly.
- If omitted or set to `null`, legacy per-mode defaults are preserved: `volatility_cex`, `volatility_dex`, `toxicity`, and `lvr_fee_ewma` use EWMA smoothing; `linear_asymmetric` uses the raw block-open signed gap.

The bounded fee-step rule below is still applied after the target is computed, so disabling EWMA removes signal smoothing but not the per-block step-size cap.

The controller uses three observation families:

- **Volatility observation**
  - CEX: $r_t^{\text{cex}} = \log m_t - \log m_{t-1}$
  - DEX: $r_t^{\text{dex}} = \log P_t^{\text{dex}} - \log P_{t-1}^{\text{dex}}$
  - EWMA input: $(r_t)^2$
- **Fee-adjusted basis observation**
  - fee band in log space: $\ell_f = -\log(1-f_t)$
  - raw gap: $\gamma_t = |\log P_t^{\text{dex}} - \log m_t|$
  - excess basis: $B_t = \max(0, \gamma_t - \ell_f)$
- **LVR gap observation**
  - $\Delta \mathrm{gap}_t = (\Delta \mathrm{LVR}_t - \Delta \mathrm{Fees}_t) / \mathrm{DEXNotional}_t$
  - this update is skipped when `dex_notional_y_this <= 0`

## Fee Modes

### 1. `static`

Static mode keeps the pool fee fixed at its initial value `f0`:

$$ f_t = f_0 $$

No controller signal is used and no updates are staged.

### 2. `volatility_cex`

This mode uses the CEX return series:

$$
\sigma^{2,\text{ewma}}_t = \mathrm{EWMA}\!\left(\left(\log m_t - \log m_{t-1}\right)^2\right)
$$

and maps either the EWMA-smoothed signal or the raw squared return, depending on `fee_use_ewma`, to a raw fee target via:

$$
f^{\text{raw}}_t = k_\sigma \sqrt{\sigma^{2,\text{ewma}}_t}
$$

Notes:

- `fee_sigma_series` stores the controller signal actually used: the EWMA state $\sigma^{2,\text{ewma}}_t$ when smoothing is enabled, otherwise the raw squared return observation.
- `fee_signal_series` stores the same controller signal for this mode.
- Because the controller is pure-signal rather than baseline-plus-spread, low volatility regimes usually drive the staged target toward `f_min`.

### 3. `volatility_dex`

Same controller as above, but the observation is computed from the DEX price series:

$$
\sigma^{2,\text{ewma}}_t = \mathrm{EWMA}\!\left(\left(\log P_t^{\text{dex}} - \log P_{t-1}^{\text{dex}}\right)^2\right)
$$

and the raw target is still:

$$
f^{\text{raw}}_t = k_\sigma \sqrt{\sigma^{2,\text{ewma}}_t}
$$

### 4. `toxicity`

This mode reacts to the fee-adjusted cross-venue log gap. First compute:

$$
B_t = \max(0, |\log P_t^{\text{dex}} - \log m_t| - \ell_f), \qquad \ell_f = -\log(1-f_t)
$$

Then smooth and convert to tick units:

$$
\hat B_t = \mathrm{EWMA}(B_t), \qquad \beta_t^{\text{ticks}} = \hat B_t / \log(1.0001)
$$

The raw target is:

$$
f_t^{\text{raw}} = k_{\text{basis}} \, \beta_t^{\text{ticks}}
$$

Diagnostics:

- `fee_basis_ticks_series` stores $\beta_t^{\text{ticks}}$ computed from the smoothed excess basis when `fee_use_ewma: true`, or from the raw current excess basis when `fee_use_ewma: false`.
- `fee_signal_series` also stores $\beta_t^{\text{ticks}}$ in this mode.

### 5. `lvr_fee_ewma`

This is the only feedback controller centered on the current fee level. It compares the latest increase in LP LVR to the latest increase in LP fee value:

$$
\Delta \mathrm{gap}_t
= \frac{\Delta \mathrm{LVR}_t - \Delta \mathrm{Fees}_t}{\mathrm{DEXNotional}_t}
$$

with

- $\Delta \mathrm{LVR}_t = \mathrm{LVR}_t - \mathrm{LVR}_{t-1}$
- $\Delta \mathrm{Fees}_t = \mathrm{Fees}_t - \mathrm{Fees}_{t-1}$
- `DEXNotional_t = dex_notional_y_this`

When `fee_use_ewma: true`, the smoothed gap signal is:

$$
g_t = \mathrm{EWMA}(\Delta \mathrm{gap}_t)
$$

and the raw target is:

$$
f_t^{\text{raw}} = f_t + k_{\text{lvr}} g_t
$$

If there is no DEX notional in the current step, the update is skipped and the fee is left unchanged for that step.

When `fee_use_ewma: false`, the target uses the raw valid $\Delta \mathrm{gap}_t$ observation instead of $g_t$.

### 6. `linear_asymmetric`

This mode implements the **exact stationary unbounded limit** ($\tau \to \infty$, $N \to \infty$, $\phi = 0$, symmetric baseline arrivals $\lambda^+ = \lambda^-$) of Theorems 4.1 and 6.1 from Baggiani, Herdegen, and Sánchez-Betancourt (*Optimal Dynamic Fees in Automated Market Makers*, arXiv:2506.02869v3), implemented in `core/betancourt_fees.py`.

The pool keeps separate input fees for the two swap directions:

- `fee_x_to_y`: fee charged when a trader sells token0 (`X`, risky asset) into the pool and receives token1 (`Y`, numéraire), pushing the token1-per-token0 DEX price downward (corresponds to $\mathfrak{p}$ in the paper).
- `fee_y_to_x`: fee charged when a trader sells token1 (`Y`) into the pool and buys token0 (`X`), pushing the DEX price upward (corresponds to $\mathfrak{m}$ in the paper).

#### Exact parameter mapping (zero free controller gains)

All inputs are taken directly from the simulation state and existing ABM primitives:

- Current DEX marginal price $P_t = S_{\text{pool}}^2$ (`pool.price`), external CEX/oracle midprice $m_t$ (`ref.m`), and active Uniswap v3 liquidity $L_t$ (`pool.L_active`, local virtual CPMM depth $p_t = L_t$ with level function $\varphi(y) = L_t^2 / y$).
- Virtual risky reserve $y_t = L_t / \sqrt{P_t}$ (units: token0).
- Expected trade notional $\bar{V}_Y = \exp(\mu_T + \tfrac{1}{2}\sigma_T^2)$ (units: token1) from `trader_mean` and `trader_sigma`, giving expected risky trade size $\bar{\delta}_t = \bar{V}_Y / m_t$ (units: token0) and dimensionless local CPMM finite-trade impact $\epsilon_t = \bar{\delta}_t / y_t = \bar{V}_Y \sqrt{P_t} / (m_t L_t)$.
- Demand semi-elasticity from `core/noise_demand.py`: $\alpha = 10000\,\kappa_{\text{bps}}$ (dimensionless) and $k = \alpha / \bar{V}_Y$ (units: $\text{token1}^{-1}$), matching Section 2 of arXiv:2506.02869v3 ($c^a = 0$). **Requirement:** `noise_fee_kappa > 0` is mandatory because optimal fees diverge as $1/k$ when demand is inelastic (Corollary 4.2). The legacy `asymmetric_fee_slope` keyword is retained in `simulate(...)` only for signature/provenance stability and is unused by this controller.

#### Optimal directional targets and Uniswap v3 input-fee conversion

With discrete-trade CPMM rates $Z_+(y_t) = P_t / (1 + \epsilon_t)$ and $Z_-(y_t) = P_t / (1 - \epsilon_t)$, the exact stationary unbounded Theorem 4.1 / 6.1 solution is:

$$
\mathfrak{p}^*_t = \frac{1}{k\,Z_+(y_t)\,\bar{\delta}_t} + \left(1 - \frac{m_t}{Z_+(y_t)}\right)
= 1 + \frac{m_t}{P_t}(1 + \epsilon_t)\left(\frac{1}{\alpha} - 1\right),
$$

$$
\mathfrak{m}^*_t = \frac{1}{k\,Z_-(y_t)\,\bar{\delta}_t} + \left(\frac{m_t}{Z_-(y_t)} - 1\right)
= \frac{m_t}{P_t}(1 - \epsilon_t)\left(1 + \frac{1}{\alpha}\right) - 1 \quad (\epsilon_t < 1;\; \text{continuous limit } -1 \text{ for } \epsilon_t \ge 1).
$$

Converting from the paper's external-markup convention ($(1-\mathfrak{p}) Z_+$, $(1+\mathfrak{m}) Z_-$) to non-negative Uniswap v3 input-deducted fees ($(1 - f_{X\to Y}) Z_+$, $Z_- / (1 - f_{Y\to X})$) with rebates disabled ($\mathfrak{m}^* \le 0$ floored at $0$):

$$
f^{x\to y,\text{raw}}_t = \mathrm{clip}\!\left(\mathfrak{p}^*_t,\; f_{\min},\; f_{\max}\right),
\qquad
f^{y\to x,\text{raw}}_t = \mathrm{clip}\!\left(\frac{\max(0, \mathfrak{m}^*_t)}{1 + \max(0, \mathfrak{m}^*_t)},\; f_{\min},\; f_{\max}\right).
$$

Sign convention and spread identity:

- When unclamped, the effective fee-adjusted bid/ask quotes sit at $m_t(1 - 1/\alpha)$ and $m_t(1 + 1/\alpha)$, centered symmetrically around the external price $m_t$.
- If $P_t > m_t$, token0 is expensive on the DEX: `X_to_Y` is the adverse-selection direction, so `fee_x_to_y` rises and `fee_y_to_x` falls.
- If $P_t < m_t$, token0 is cheap on the DEX: `Y_to_X` is the adverse-selection direction, so `fee_y_to_x` rises and `fee_x_to_y` falls.
- If `pool.L_active <= EPS_LIQ` (liquidity desert), the local virtual CPMM depth is degenerate and both committed directional fees are held unchanged for that block.

#### Optional EWMA, bounded steps, and directional elastic noise demand

- The controller diagnostic signal is the signed log gap $z_t = \log P_t - \log m_t$. When `fee_use_ewma: false` (default for `linear_asymmetric`), the raw block-open $P_t$ is used directly; when `fee_use_ewma: true`, $z_t$ is smoothed via EWMA and evaluated at $P_{\text{eff}} = m_t \exp(\hat{z}_t)$.
- Both directional targets pass independently through the shared bounded step rule (`fee_step_bps_min`, `fee_step_bps_max`, `[f_min, f_max]`). Set `fee_step_bps_min: 0.0` and `fee_step_bps_max` $\ge 10^4 f_{\max}$ to apply the unconstrained single-block target.
- Noise-trader arrivals support two explicit regimes via `noise_demand_mode` (default `"fee_only"` for full backward compatibility):
  - `noise_demand_mode: "fee_only"` (default / A06b): directional fee-only response via `core.noise_demand.directional_noise_arrival_rates`:
    $$\lambda_{X\to Y,t} = \tfrac{1}{2}\,\text{noise\_arrival\_rate}(\lambda_{\text{ref}}, f_{X\to Y,t}, \kappa_{\text{bps}}), \qquad \lambda_{Y\to X,t} = \tfrac{1}{2}\,\text{noise\_arrival\_rate}(\lambda_{\text{ref}}, f_{Y\to X,t}, \kappa_{\text{bps}}).$$
    Note: because price-blind noise traders ignore the pool mispricing $P_t - m_t$, combining `fee_only` with non-negative `linear_asymmetric` fees causes one-way destabilizing order flow whenever $|P_t - m_t|/m_t > 1/\alpha$.
  - `noise_demand_mode: "all_in_cex"` (consistent with the Section 2 HJB of arXiv:2506.02869v3): directional arrival rates respond to the non-negative all-in execution cost relative to the CEX midprice $m_t$ via `core.noise_demand.all_in_cex_noise_arrival_rates`:
    $$c_{X\to Y,t} = \max\!\left(0,\, 1 - (1 - f_{X\to Y,t})\frac{P_t}{m_t}\right), \qquad c_{Y\to X,t} = \max\!\left(0,\, \frac{P_t}{m_t(1 - f_{Y\to X,t})} - 1\right),$$
    $$\lambda_{d,t} = \tfrac{1}{2}\,\lambda_{\text{ref}}\exp\!\big(-\kappa_{\text{bps}}(10^4 c_{d,t} - 1)\big), \qquad d \in \{X\to Y,\, Y\to X\}.$$
    Under `linear_asymmetric`, both directional costs remain strictly positive ($\ge 1/\alpha - O(\epsilon_t)$), so the `max(0, .)` clamp is inactive and non-negative fee flooring self-stabilizes the pool price toward $m_t$.
- The legacy `fee_series` output records the midpoint of the two directional fees for backward-compatible summaries; actual applied directional fees are returned in `fee_x_to_y_series` and `fee_y_to_x_series`, and directional noise rates in `noise_x_to_y_arrival_rate_series` and `noise_y_to_x_arrival_rate_series`.

## Shared Update Mechanism

Regardless of fee mode, the raw target passes through the same bounded step controller.

### 1. Block-open update for volatility/toxicity/asymmetric schedules

At the start of each block, volatility, toxicity, and linear-asymmetric schedules compute their signal from pre-block information and apply the resulting bounded fee step before LP, trader, JIT, or arbitrage execution in that block.

### 2. Delayed staging for realized-LVR feedback

The optional LVR-feedback artifact is different because its signal uses realized outcomes from the current block. Its bounded target is staged in `fee_next` and committed at the start of the next block.

### 3. Bounded step rule

Given the current fee `pool.f`, define:

- `min_step = fee_step_bps_min / 1e4`
- `max_step = fee_step_bps_max / 1e4`
- `\Delta f = f_t^{\text{raw}} - pool.f`

If $|\Delta f| < \mathrm{min\_step}$, nothing is staged.

Otherwise, use the clipped step:

$$
\Delta f^{\text{clip}}
= \mathrm{sign}(\Delta f)\min(|\Delta f|, \mathrm{max\_step})
$$

and then clamp the staged fee to the allowed range:

$$
f_{t+1}^{\text{staged}} = \mathrm{clip}(pool.f + \Delta f^{\text{clip}}, f_{\min}, f_{\max})
$$

For volatility/toxicity schedules, the clipped and clamped value is applied immediately to `pool.f` at block open. For `linear_asymmetric`, the same rule is applied independently to the `X_to_Y` and `Y_to_X` directional fee paths. For realized-LVR feedback, the clipped and clamped value is written to `fee_next` and committed on the following block.

## Diagnostics Returned By `simulate(...)`

- `fee_series`: the currently applied fee path (`pool.f`) before the newly staged value is committed next block. In `linear_asymmetric`, this is the midpoint of the two directional fees for backward-compatible summaries.
- `fee_x_to_y_series`: directional input fee applied to `X_to_Y` swaps; equals `fee_series` for symmetric modes.
- `fee_y_to_x_series`: directional input fee applied to `Y_to_X` swaps; equals `fee_series` for symmetric modes.
- `noise_arrival_rate_series`: total per-second expected noise arrival intensity committed for each block (equals `noise_x_to_y_arrival_rate_series + noise_y_to_x_arrival_rate_series`).
- `noise_x_to_y_arrival_rate_series` / `noise_y_to_x_arrival_rate_series`: directional per-second expected noise arrival intensities for `X_to_Y` and `Y_to_X` swaps.
- `fee_use_ewma`: boolean resolved smoothing choice after applying legacy per-mode defaults.
- `fee_sigma_series`: volatility-controller signal after the optional smoothing switch.
- `fee_basis_ticks_series`: fee-adjusted basis signal in tick units after the optional smoothing switch.
- `fee_signal_series`: controller-specific plotted signal.
- `fee_imb_series`: end-of-step reserve imbalance in the active band; useful for diagnostics, but not a fee-controller input.

## Implementation Reference

- File: `scripts/run.py`
- Function: `simulate(...)`
- Relevant block: `# ================== Dynamic fee controller ==================`
