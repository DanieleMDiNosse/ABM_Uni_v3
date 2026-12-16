---
title: Agent Behaviour Details
nav_order: 3
---

# Agent Behaviour Details

This page documents the *implemented* agent logic in `scripts/run.py`.
It is intentionally “code-first”: when in doubt, trust the implementation over any paper/spec.

The most important “global semantics” to understand before reading any individual agent:
- **Discrete blocks with micro-steps**: one simulation step `t` is one “block”. Inside each block there are `block_time = B` *micro-steps* where trader intents arrive while the DEX state is frozen. The CEX diffuses each micro-step; a smart-router intent that is routed directly to the CEX also applies immediate CEX impact before that micro-step's diffusion.
  - In the intended interpretation, **one micro-step is one second**, so one block lasts `B` seconds.
- **Validated snapshots for intent formation** (block start): `agent_S_ref`, `agent_tick_ref`, `cex_ref_for_agents` are copied from the **end of the previous block** and held fixed as the “validated state” for many decisions (slippage baselines, LP recenter/out-of-range counting, arb target price).
- **Mempool execution at the block boundary**: intents are collected during micro-steps, but the DEX (pool) state does not change until the mempool is replayed at the end of the block.
- **Execution ordering**: mempool replay executes **arbitrage first**, then shuffles all other intents uniformly at random; JIT liquidity, when enabled, is inserted as `jit_mint → target_swap → jit_burn` around one targeted swap.
- **CEX impact is immediate**: every time an action “touches the CEX” (smart-router CEX routing, arb hedge leg, LP mint/burn conversion, JIT burn conversion), permanent impact is applied immediately via `ref.apply_impact_only(Δa)` and the rebalancing benchmark is updated via `_broadcast_price_move(ref.m)`.
---

## Notation (as used in code)
- Tokens:
  - `X` / token0: “ETH-like”
  - `Y` / token1: “USDC-like”
- Prices:
  - `m = ref.m`: CEX mid price in `Y per X`
  - `S = pool.S`: DEX sqrt-price, so $P = S^2$ (i.e., `P = pool.price`) is also `Y per X`
- Fees:
  - In the symmetric fee modes, `f = pool.f` is the taker fee and `r = pool.r = 1 - f` is the fee-on-input multiplier used in quotes/swaps.
  - In `linear_asymmetric` mode, the committed input fees are direction-specific: `f_{X_to_Y}` and `f_{Y_to_X}`, with `r_side = 1 - f_side`. Quotes, swaps, arbitrage, and JIT sizing use the fee for their input direction. `pool.f` is retained as the midpoint of the two directional fees for legacy diagnostics; it is not the fee applied to a directional swap. See [Fee schedules](fee_schedules.md#6-linear_asymmetric) for the block-open controller formula and diagnostics.
- Time:
  - `t`: block/step index, `t = 0, 1, …, T-1`
  - `k`: micro-step index inside a block, `k = 0, 1, …, B-1`
- “Validated snapshot” variables (copied at block start from end of previous block):
  - `agent_S_ref`: validated DEX sqrt-price
  - `agent_tick_ref`: validated active tick
  - `cex_ref_for_agents`: validated CEX price

---

## Block timeline (what happens when)

At a high level, each block `t` follows this structure:

1) **Freeze validated snapshot** (decision reference):
   - `agent_S_ref ← validated_S`
   - `agent_tick_ref ← validated_tick`
   - `cex_ref_for_agents ← validated_cex`

2) **Apply the dynamic fee update**:
   - Volatility/toxicity schedules compute and apply the block fee at the *start* of the block from pre-block information.
   - The `linear_asymmetric` schedule computes and commits the two directional fees at block open from the pre-block state `(pool.price, ref.m, pool.L_active)` via the stationary unbounded limit of Baggiani–Herdegen–Sánchez-Betancourt Theorems 4.1 & 6.1 (`core/betancourt_fees.py`), requiring `noise_fee_kappa > 0`.
   - LVR-feedback schedules, if enabled, commit the previously staged `fee_next` at the start of the next block because their signal uses realized in-block outcomes.

3) **Update bookkeeping benchmark** (LVR rebalancer) at block start:
   - `_rebalance_all(ref.m, pool.S)` aligns the benchmark exposures to current positions before any within-block moves.

4) **Compute the active-LP width signal** `w_ticks` once per block:
   - Uses an EWMA of `|log m_t - log m_{t-1}|` plus binomial noise; see “Narrow-LP width signal”.

5) **Micro-step loop (mempool intake; DEX frozen)**
   - Repeat `B = block_time` times:
     - Sample smart-router arrivals per micro-step:
       - if `smart_trades_per_second` is set: `n_smart ~ Poisson(smart_trades_per_second)`
       - else (legacy): `n_smart ~ Poisson(smart_trades_per_block / B)`
     - Sample noise-trader arrivals per micro-step:
       - if `noise_trades_per_second` is set: `n_noise ~ Poisson(noise_trades_per_second)`
       - else (legacy): `n_noise ~ Poisson(noise_trades_per_block / B)`
     - Smart-router intents that fail the DEX competitiveness test execute immediately on the CEX, applying impact before diffusion.
     - Diffuse the CEX price: `ref.diffuse_only()`, then `_broadcast_price_move(ref.m)`.
   - During this loop, **DEX price does not move**. The CEX can move through both immediate smart-router CEX fills and diffusion.

6) **Append block arb intent** (executes first later):
   - `mempool_orders.append({"type": "arb", "arb_ref_m": cex_ref_for_agents})`

7) **Schedule LP intents into the same mempool**
   - Determine which LPs are “due” this block (geometric review clock with mean `tau`, plus cooldown handling).
   - Enqueue burns, recenters, and new mints (Poisson targets) as `lp_burn`, `lp_recenter`, `lp_mint` orders.

8) **Plan JIT target (optional)**
   - If Jiter is enabled and triggers this block (`Bernoulli(p_jit)`), select the **single largest swap intent** by input size (normalized to token1 using `cex_ref_for_agents`) and mark it as a JIT target.

9) **Replay the mempool (DEX execution)**
   - Execute all mempool orders with:
     - **arb first**, then
     - **all non-arb orders shuffled**, with
     - `jit_mint → target_swap → jit_burn` inserted around the targeted swap (if any).
   - LP mint/burn conversions and arb hedge legs apply immediate CEX impact during this phase.

10) **Settle PnL and update “validated” snapshot**
   - Traders’ DEX flows are settled at the end-of-block CEX price `ref.m`.
   - The arb accumulator is settled at `arb_ref_m = cex_ref_for_agents` (validated snapshot used for the arb target).
   - Then:
     - `validated_S ← pool.S`
     - `validated_tick ← pool.tick`
     - `validated_cex ← ref.m`

---

## Mempool order types (actual dict payloads)

The mempool is a Python list of dictionaries `mempool_orders`. These are the order types the engine understands:

- **Swap intent** (smart/noise):
  - `{"type": "swap", "agent": "smart"|"noise", "side": "X_to_Y"|"Y_to_X", "amount": dx_or_dy, "unit": "dx"|"dy", "m_submit": m_now, "min_output": min_out, "jit_target": optional_id}`
- **Arb intent**:
  - `{"type": "arb", "arb_ref_m": cex_ref_for_agents}`
- **LP mint**:
  - `{"type": "lp_mint", "lp_id": lp.id, "lower": tick, "upper": tick, "eta": eta}`
- **LP burn**:
  - `{"type": "lp_burn", "lp_id": lp.id, "lower": tick, "upper": tick, "L": pos.L}`
- **LP recenter** (one non-interleaved burn-then-mint mempool action):
  - `{"type": "lp_recenter", "lp_id": lp.id, "old_lower": tick, "old_upper": tick, "old_L": pos.L, "new_lower": tick, "new_upper": tick, "eta": eta}`
  - The burn is committed before the replacement mint is attempted. This is not a transactional all-or-nothing operation: if the replacement mint fails, the old position remains burned.
- **JIT wrappers** (injected at execution time, not part of original intake):
  - `{"type": "jit_mint", "target_id": some_id}`
  - `{"type": "jit_burn", "target_id": some_id}`

---

## Arbitrageur
- Encoded by `preview_arbitrage_to_target(...)`, `arbitrage_to_target(...)`, and the `type == "arb"` branch inside `execute_mempool_orders()`.
- **Information / timing**:
  - The arb target uses the **validated** CEX snapshot `arb_ref_m = cex_ref_for_agents` (end of previous block), not the intra-block diffused `ref.m`.
  - The arb intent is inserted once per block and executed **first** in the mempool replay.
- **No-arb band** (as implemented):
  Let `f_t` be the currently committed input fee for the prospective arb direction, `r_t = 1 - f_t`, and `flash_loan_mult = 1 + flash_loan_fee`. In symmetric fee modes `f_t = pool.f`; in `linear_asymmetric` mode the code chooses `f_{Y_to_X}` for an upward arb and `f_{X_to_Y}` for a downward arb before constructing the band and executing the DEX leg.
  The arb band is constructed from the snapshot `m_ref = cex_ref_for_agents` as:

  $$
  P^{\min} = \frac{m_{\text{ref}}\,(1 - f_{Y\to X})}{1+\phi},\qquad
  P^{\max} = \frac{m_{\text{ref}}(1+\phi)}{1 - f_{X\to Y}}.
  $$

  Diagnostic series `band_lo` / `band_hi` use the same direction-specific fees (`f_{Y_to_X}` on the lower edge and `f_{X_to_Y}` on the upper edge; identical to `pool.r` in symmetric modes). A tiny tolerance is used around the band (`1e-9`) to avoid noisy flip-flopping.
- **Profitability filter (pre-trade)**:
  - The arb **previews** the full path on a cloned pool and computes an *expected* net profit that includes flash funding.
  - The arb is skipped if the preview direction is `None` or if `expected_profit <= 0`.
  - Preview uses the same direction-specific fee-on-input multiplier `r_t` and tick-crossing logic as the live arb, but does **not** allocate fees to LP positions (it is a dry-run).
- **Profit computation (as coded)**:
  - Let `prev_in` be the pre-fee DEX input required to hit the band edge in the preview.
  - For `"up"` (DEX cheap, input is `dy`):
    - `expected_flash_fee = (flash_loan_mult - 1) * prev_in`
    - `expected_profit = prev_x_out * arb_ref_m - flash_loan_mult * prev_in`
  - For `"down"` (DEX expensive, input is `dx`):
    - `notional_y = prev_in * arb_ref_m`
    - `expected_flash_fee = (flash_loan_mult - 1) * notional_y`
    - `expected_profit = prev_y_out - flash_loan_mult * notional_y`
- **Execution + hedge semantics**:
  - If the DEX is cheap (“up”): buy token0 on DEX (input token1), then **sell** the token0 output on the CEX; CEX impact is applied immediately.
  - If the DEX is expensive (“down”): sell token0 on DEX (input token0), then **buy** token0 on the CEX to hedge/repay; CEX impact is applied immediately.
  - In both directions the DEX leg is executed via `swap_exact_to_target(...)` with span-by-span fee allocation:
    - `"up"` allocates fees in token1 per span
    - `"down"` allocates fees in token0 per span
  - LP rebalancers touched by the arb swap are batch-updated via `_flush_pending_rebalance()` right after the arb swap finishes.
- **PnL measurement**:
  - The arb accumulator records only the DEX leg flows (with flash funding folded into the input via `flash_loan_mult`).
  - **Settlement uses `arb_ref_m` (the validated snapshot), not the end-of-block `ref.m`**:
    - `arb_acc.settle(arb_ref_m)`
  - The hedge leg does still move the simulated CEX price immediately via impact (`ref.apply_impact_only(...)`), affecting *everyone else* and future steps; it is just not re-marked into the arb PnL number.

---

## Traders (Smart Router + Noise Trader)

Both trader types share the same size distribution and micro-step arrival process:
- **Arrival per micro-step**:
  - Smart-router:
    - if `smart_trades_per_second` is set: `n_smart ~ Poisson(smart_trades_per_second)`
    - else (legacy): `n_smart ~ Poisson(smart_trades_per_block / block_time)`
  - Noise trader:
    - if `noise_trades_per_second` is set: `n_noise ~ Poisson(noise_trades_per_second)`
    - else (legacy): `n_noise ~ Poisson(noise_trades_per_block / block_time)`
- **Size** (token1 notional):
  - $Y_{\text{notional}} \sim \exp\!\bigl(\mathcal{N}(\mu, \sigma^2)\bigr)$, with $\mu = \texttt{trader\_mean}$ and $\sigma = \texttt{trader\_sigma}$
- **Direction**:
  - Randomly chosen each intent: `side ∈ {X_to_Y, Y_to_X}`

### Smart Router
- Implemented via `maybe_enqueue_smart_router_intent(m_now)` (submission during micro-steps) and the `'agent': 'smart'` branches in `execute_mempool_orders()` (execution at block boundary).
- **Arrival process**:
  - During each micro-step:
    - if `smart_trades_per_second` is set: `N ~ Poisson(smart_trades_per_second)`
    - else (legacy): `N ~ Poisson(smart_trades_per_block / block_time)`
- **Trade sizing and direction**:
  - Draw token1 notional `Y_not ~ exp(N(trader_mean, trader_sigma^2))`.
  - Random direction `side ∈ {X_to_Y, Y_to_X}`.
- **Best-execution routing (implemented)**:
  - At submission, the router compares a DEX quote against a CEX benchmark using the *current* CEX price `m_now = ref.m` (this is the current micro-step price, not the validated snapshot).
  - If the DEX quote is not competitive, the trade is executed **on the CEX immediately**:
    - **X_to_Y**: sell token0 on CEX (negative `Δa`), receive `dy = dx * m_now`.
    - **Y_to_X**: buy token0 on CEX (positive `Δa`), receive `dx = dy / m_now`.
    - CEX impact is applied immediately; this route is recorded as “executed” with **realized PnL = 0** (fair exchange at the current CEX price), i.e. it bypasses later DEX settlement revaluation.
  - Otherwise, the router enqueues a DEX swap intent into the mempool.
- **Competitiveness test (exact comparisons in code)**:
  - For `X_to_Y`:
    - Convert the drawn token1 notional to a token0 size using the current CEX: `dx = Y_notional / m_now`.
    - Compute a live DEX quote: `dy_out_dex = pool.quote_x_to_y(dx)`.
    - Compare against the CEX value in token1: `dy_out_cex = dx * m_now`.
    - Route to CEX if: `dy_out_dex < theta_T * dy_out_cex`.
  - For `Y_to_X`:
    - Use `dy = Y_notional`.
    - Compute a live DEX quote: `dx_out_dex = pool.quote_y_to_x(dy)`.
    - Compare against the CEX output in token0: `dx_out_cex = dy / m_now`.
    - Route to CEX if: `dx_out_dex < theta_T * dx_out_cex`.
- **Execution-time slippage gate (implemented)**:
  - At mempool replay, the engine re-quotes the live pool and **skips** if `final_quote <= min_output` (note the inclusive `<=`).
  - `min_output` is computed at submission from a *baseline* that uses:
    - the **validated DEX snapshot price** `agent_S_ref^2` (i.e., $S_{\text{ref}}^2$), and
    - the **currently committed input-side fee** via `r_side = 1 - f_side` (`pool.r` in symmetric fee modes).
    - Baseline for `X_to_Y`: `dx * r_{X_to_Y} * (agent_S_ref^2)`.
    - Baseline for `Y_to_X`: `(dy * r_{Y_to_X}) / (agent_S_ref^2)`.
    - `min_output = baseline * (1 - slippage_tolerance)`.
- **DEX execution details**:
  - Swaps execute through direction-aware wrappers around `pool.swap_x_to_y(dx)` or `pool.swap_y_to_x(dy)` with fee allocation callback `allocate_fees`; in `linear_asymmetric` mode the wrapper temporarily applies the appropriate input-side fee.
  - After each swap, `_flush_pending_rebalance()` updates the LVR benchmark for LPs whose positions were touched.
  - If the swap ends up being a numerical/no-liquidity no-op (`used_amount <= EPS_LIQ`), the pool tick/S is rolled back to the pre-swap state.
- **PnL settlement**:
  - DEX swap flows are revalued at the end-of-block CEX price: `sr_acc.settle(settlement_m)` with `settlement_m = ref.m`.
  - CEX-routed trades contribute `0` realized PnL (by construction) and are excluded from later settlement revaluation.

---

## Noise Trader
- Implemented via `maybe_enqueue_noise_trader_intent(...)` and the `'agent': 'noise'` branches in `execute_mempool_orders`.
- Same size process as smart router, with **no best-execution check**: it always enqueues a DEX swap intent (subject to the same direction-specific execution-time slippage gate based on the validated DEX snapshot baseline described above).
- Arrival intensity responds exponentially to committed block-open fees via `core/noise_demand.py` when `noise_fee_kappa > 0`:
  - In symmetric fee modes, total micro-step arrival intensity is `noise_arrival_rate(noise_lambda_micro, pool.f, noise_fee_kappa)` with 50/50 side assignment.
  - In `linear_asymmetric` mode, directional intensities are `0.5 * noise_arrival_rate(noise_lambda_micro, f_side, noise_fee_kappa)` for `X_to_Y` and `Y_to_X` independently (implemented equivalently via Poisson superposition/thinning with total rate `rate_xy + rate_yx` and `P(X_to_Y) = rate_xy / (rate_xy + rate_yx)`).
- Trades execute in shuffled mempool order (arb remains first), and DEX flow PnL is settled at end-of-step `ref.m`.

---

## Liquidity Providers (strategic passive + active narrow)
- LP objects: `LPAgent`, `Position`; management logic in `scripts/run.py` via mempool intents `lp_mint`, `lp_burn`, `lp_recenter`.
- **Scheduling / eligibility**:
  - Each non-JIT LP has a review clock (`next_review`) drawn from a geometric distribution.
    - Legacy: mean waiting time `tau` is in **blocks**.
    - Optional real-time mode: if `tau_seconds` is set, mean waiting time is in **seconds** and the scheduler advances the review clock by `block_time` seconds per block.
  - After burns, LPs enter a cooldown drawn from 3–8 base units. In legacy block-based mode this is 3–8 blocks; when `tau_seconds` is set, the code multiplies that draw by `block_time`, so the cooldown scales in seconds rather than blocks. Cooldown is enforced block-to-block; it does not retroactively cancel already-enqueued intents in the current mempool.
  - Block-level Poisson targets schedule actions among eligible LPs:
    - Legacy per-block targets: `narrow_mints_per_block`, `passive_mints_per_block`, `passive_burns_per_block`.
    - Optional real-time targets:
      - `*_per_second` define intensities per micro-step (second), so the per-block mean scales as `lambda_block = block_time * lambda_second`.
- **LP types in the code**:
  - **Active narrow** (`is_active_narrow=True`, `is_passive=False`): can TP/SL burn and recenter; uses the dynamic `w_ticks` width signal for new mints and recenters.
  - **Passive** (`is_passive=True`): does not TP/SL burn or recenter; can be randomly burned (preferred `passive_burns_per_second`, legacy `passive_burns_per_block`) and can mint with a passive width rule.
  - **Seed/background LPs** (`is_seed=True`): created by `bootstrap_initial_binomial_hill_sharded(...)` to provide initial liquidity; excluded from cohort PnL/wealth aggregates but otherwise behave like passive LPs in scheduling.
- **Initialization**:
  - **Active vs passive composition**:
    - The simulation assigns *exactly* `round((1 - passive_lp_share) * N_LP)` LPs as “active narrow” by shuffling LP indices once (seeded RNG) and taking the first `target_active`.
    - The remaining LPs are marked passive.
  - **Initial liquidity (“binomial hill”)**:
    - The pool is bootstrapped by `bootstrap_initial_binomial_hill_sharded(pool, ref, LPs, N=initial_binom_N, L_total=initial_total_L, num_seed_lps=20, seed_lp_id_base=10_000, seed_is_passive=True)`.
    - This creates 20 seed LPs (IDs `10_000…10_019`) and distributes one-tick positions across them so their future burns are staggered.
  - **Initial cash inventories (cash-budgeted LPs)**:
    - Strategic LPs (non-seed, non-JIT) start with token1 cash only:
      - Compute total seed principal at `t=0`: `seed_total_x`, `seed_total_y`.
      - Value it at the initial CEX price `m0`: `initial_seed_value_y = seed_total_x * m0 + seed_total_y`.
      - Set each strategic LP’s wallet to `wallet_y = initial_seed_value_y / N_LP`, `wallet_x = 0`.
    - Seed LPs start with their liquidity already deployed as positions and begin with `wallet_y = 0`.
  - **Note**: `LPAgent.mintProb` is set to `0.0` and is not used for targeting; mint/burn events are scheduled explicitly via Poisson targets in the mempool scheduler.
- **Active narrow TP/SL burns (implemented)**:
  - For active narrow LPs only (`is_passive=False`), each open position is evaluated with `pos.PnL_y(agent_S_ref, ref.m)` and burned if it breaches:
    - TP: `pnl >= theta_TP * pos.hodl0_value_y`
    - SL: `pnl <= -theta_SL * pos.hodl0_value_y`
- **Passive random burns (implemented)**:
  - For passive LPs, burns are not TP/SL-triggered. Instead:
    - Collect all positions belonging to **due** passive LPs.
    - Draw `n_burn_intents` from the preferred real-time intensity when `passive_burns_per_second` is set; otherwise fall back to the legacy per-block target `Poisson(passive_burns_per_block)`.
    - Enqueue each sampled position as an `lp_burn` intent.
- **Recenter rule (implemented)**:
  - On each LP review when the LP is due, each position records a consecutive out-of-range **review observation** (`out_steps`) based on the **validated** tick snapshot `agent_tick_ref`. It is not updated on blocks in which the LP is not due, so it does not count consecutive calendar blocks; a position can re-enter range between reviews without resetting this counter.
  - If `out_steps >= k_out_threshold` (per-LP random integer in `[k_out_min, k_out_max]`), the LP enqueues:
    1) burn of the old position, then
    2) mint of a new range centered around `agent_S_ref` using the **current** `w_ticks` (same width signal as new narrow mints).
- **Cash-budgeted minting (implemented)**:
  - Strategic LPs hold **token1 cash only** (`wallet_y`); `wallet_x` is kept at 0 by construction.
  - A utilization factor is drawn as:
    - `z ~ LogNormal(mint_mu, mint_sigma)`
    - `eta = min(1, z)`  (with guards for non-finite draws)
  - For a candidate range and reference snapshot `S_ref = agent_S_ref`, with CEX price at execution `m_exec = ref.m`:
    - Compute deposit coefficients `(a0, a1)` using `minted_amounts_at_S(1.0, sa, sb, S_ref)`.
    - `L_max = wallet_y / (a0 * m_exec + a1)`, `L_new = eta * L_max`.
  - **Mint composition (as implemented)**:
    - The token amounts used for wallet debits and for the stored `Position.amt*_init` are computed at the **validated snapshot** `S_ref = agent_S_ref` via `minted_amounts_at_S(L_new, sa, sb, S_ref)` (not at the live execution-time `pool.S`).
    - This is a bookkeeping convention: the pool only tracks liquidity, while per-position amounts are tracked in `Position` objects.
  - **Immediate CEX conversion + impact**:
    - On mint: LP effectively buys the required token0 on CEX (positive `Δa`) at `m_exec`; impact is applied immediately.
    - On burn: LP converts any withdrawn token0 into token1 on CEX (negative `Δa`) at `m_exec`; impact is applied immediately.
  - **Cashflow identities (how wallets are updated)**:
    - On mint, after choosing `(amt0, amt1)` and execution-time CEX price `m_exec`:
      - `cost_y = amt0 * m_exec + amt1`
      - `wallet_y ← wallet_y - cost_y`, `wallet_x ← 0`
    - On burn, at execution-time `(S_exec = pool.S, m_exec = ref.m)`:
      - Compute current principal: `(amt0_now, amt1_now) = pos.current_amounts(S_exec)`
      - Include uncollected fees: `amt0_total = amt0_now + fees0`, `amt1_total = amt1_now + fees1`
      - Convert to token1: `wallet_y ← wallet_y + amt1_total + amt0_total * m_exec`, `wallet_x ← 0`
      - Set `lp.cooldown ← randint(3, 8)` in legacy block units, or `block_time * randint(3, 8)` when `tau_seconds` is active (implemented with `np.random.randint(3, 9)` and then scaled).
- **Mint range construction (tick-based, active and passive fallback)**:
  - For a desired total width in ticks `width_ticks`:
    - `n_bands = max(1, round(width_ticks / tick_spacing))`
    - `upper = lower + n_bands * tick_spacing`
  - The “centered around `S_now`” logic solves for `lower` such that the arithmetic mean of sqrt-price boundaries equals `S_now`:
    - Let `g = pool.g` and `base_s = pool.base_s` so that `S(tick) = base_s * g^tick`.
    - Define `denom = 1 + g^(n_bands * tick_spacing)`.
    - Compute a real-valued `lower_real = log((2*S_now/base_s)/denom, g)` and snap to the tick grid.
- **Passive LP ranges**:
  - Passive LPs can be parameterized either by `passive_width_pct` (preferred) or `passive_width_ticks` fallback.
  - When `passive_width_pct` is set, the code builds a symmetric ±% band in **price**, snaps to tick spacing, and ensures `upper > lower`.
  - Specifically, with `half = passive_width_pct / 200`:
    - `P_low = P_now * (1 - half)`, `P_high = P_now * (1 + half)`
    - `S_low = S_now * sqrt(1 - half)`, `S_high = S_now * sqrt(1 + half)`
    - ticks are computed from `log(S/base_s, g)` and then snapped so that `lower` is floored to the tick grid and `upper` is ceiled to the next tick grid boundary.

---

## Narrow-LP width signal
This is the signal used for **new narrow mints** and **recenters**.

The engine updates an EWMA of **absolute** CEX log-returns once per block:

$$
v_t = \left|\log m_t - \log m_{t-1}\right|,\qquad D_t = \text{EWMA}(v_t;\, \tau_{\text{hl}})
$$
where $\tau_{\text{hl}} = \texttt{basis\_half\_life}$ is the half-life parameter.

Convert to “ticks” units using `TICK_LN = log(1.0001)`:

$$
\sigma^{\text{ticks}}_t = D_t / \log(1.0001)
$$

Add mean-zero binomial noise (in tick units, snapped to spacing):

$$
K_t \sim \text{Binomial}(n_b, p_b),\quad
\varepsilon_t = (K_t - n_b p_b)\cdot \Delta_{\text{tick}}
$$
where $n_b = \texttt{binom\_n}$, $p_b = \texttt{binom\_p}$, and $\Delta_{\text{tick}} = \texttt{tick\_spacing}$.

Width before snapping:

$$
w^{\text{raw}}_t = w_{\min} + s \cdot \sigma^{\text{ticks}}_t + \varepsilon_t
$$
where $s = \texttt{slope\_s}$ is the volatility-to-width scaling factor.

Then the code snaps to the tick grid and clamps to `[w_min_ticks, w_max_ticks]` in *band units* (multiples of `tick_spacing`).

---

## Jiter (JIT LP searcher)
Jiter is a synthetic, dedicated “searcher LP” that can insert a one-tick position right before a selected swap and remove it immediately after (`jit_mint → swap → jit_burn`). Its sizing rule is designed to be simple, deterministic, and cheap to compute.

### Enablement and target selection
- Enabled when `p_jit > 0`, `N_jit > 0`, and `liquidity_perc_jit > 0`.
- Each block, participates with Bernoulli probability `p_jit`.
- Target selection is the **single largest swap intent** in the current mempool (ignores the special `'arb'` order), measured by *input value in token1* using the validated snapshot price `cex_ref_for_agents`:
  - if `unit == "dx"`: compare `dx * cex_ref_for_agents`
  - if `unit == "dy"`: compare `dy`
- Note: `N_jit` currently acts only as an enable/disable knob; the implementation always targets exactly one swap.

### Execution wrapper (what actually runs)
- The chosen swap dict is tagged in-place with `o["jit_target"] = id(o)` and recorded in `jit_targets`.
- During mempool replay, any swap carrying that tag is wrapped as:
  - `{"type": "jit_mint", "target_id": jit_target}`
  - the swap itself
  - `{"type": "jit_burn", "target_id": jit_target}`
- If `jit_mint` decides to skip (unprofitable or numerically unsafe), it removes bookkeeping (`jit_targets.pop(...)`). The already-enqueued `jit_burn` then becomes a no-op because no position was opened.

### Placement (one tick, with boundary handling)
At `jit_mint` execution time (i.e., after any earlier mempool orders have potentially moved the pool), Jiter uses the *current* pool state (`pool.tick`, `pool.S`) to choose a one-tick band:
- Start from the current active tick band.
- If `pool.S` is extremely close to the band boundary in the swap direction, shift one tick into the direction the swap will move (up for `Y_to_X`, down for `X_to_Y`). This prevents a near-zero denominator in the sizing formulas.

### Mint size selection (`L_target`) — the procedure used in `scripts/run.py`
All quantities below are evaluated at `jit_mint` execution time:
- `S_now = pool.S`, `tick_now = pool.tick` (current DEX state)
- `m_exec = ref.m` (current CEX price used to value principal/fees in token1)
- `side` and `amount_in` are taken from the target swap plan:
  - `side == "Y_to_X"` ⇒ input token is `Y` and `amount_in` is in token1
  - `side == "X_to_Y"` ⇒ input token is `X` and `amount_in` is in token0

**Step 1 — read existing liquidity in the band**
- Compute existing active liquidity in the chosen tick band:
  - `E = L_existing_band = max(EPS_LIQ, pool.bidx.active_liquidity_at_tick(lower))`

**Step 2 — cap the maximum mint size**
- Enforce a post-mint share cap `q_max = liquidity_perc_jit`:
  - `L_share_cap = (q_max / (1 - q_max)) * E` so that `L/(E+L) <= q_max`
- Enforce a numeric safety cap to avoid huge `L` (float stability):
  - `L_cap_numeric = 1e6 * max(1, E)`
- Set `L_max = min(L_share_cap, L_cap_numeric)`; if `L_max <= 0`, Jiter skips.

**Step 3 — compute how much of the swap can stay inside the tick**
The one-tick position only earns fees on the part of the swap that is processed while the price remains inside that tick.

The code computes `k_cap`, the *pre-fee input per unit total liquidity* that can be processed inside this tick before hitting the boundary:
- Let `f = f_side` be the currently committed fee for the target swap direction and `r = 1 - f`. In symmetric fee modes this is `pool.f` and `pool.r`; in `linear_asymmetric` mode it is the target side's directional fee. If `f <= 0` or `r <= 0`, Jiter skips.
- Here `sa_band` / `sb_band` are the sqrt-price boundaries of the chosen tick band (from `pool.s_lower(...)` / `pool.s_upper(...)` after the boundary-aware tick shift).
- If `side == "Y_to_X"` (price increases):
  - `k_cap = (sb_band - S_now) / r`
  - fees are paid in token1, so `v_fee = 1`
- If `side == "X_to_Y"` (price decreases):
  - `k_cap = (1/sa_band - 1/S_now) / r`
  - fees are paid in token0 and are valued in token1 at `m_exec`, so `v_fee = m_exec`
- If the denominator is too small (price numerically on the boundary) or `k_cap <= 0`, Jiter skips.

Given total tick liquidity `E + L`, the in-range (pre-fee) input processed inside the tick is:
- `in_range_input(L) = min(amount_in, k_cap * (E + L))`

**Step 4 — compute the flash financing cost per unit liquidity**
Minted principal scales linearly with liquidity in a fixed tick band. The code:
- Computes unit-liquidity minted amounts: `(amt0_unit, amt1_unit) = minted_amounts_at_S(1.0, sa, sb, S_now)`.
- Values principal per unit liquidity in token1: `V_per_L_y = amt0_unit * m_exec + amt1_unit`.
- Sets the per-liquidity financing cost:
  - `c_flash = jit_flash_loan_fee * max(0, V_per_L_y)`

**Step 5 — choose `L_target` with a closed-form rule**
Define the added liquidity needed for the *entire* swap to stay inside the tick:
- `L_full = max(0, amount_in / k_cap - E)`

Then the code uses this piecewise decision:
- If `c_flash <= 0`: set `L_target = L_max` (no financing cost ⇒ mint as much as allowed).
- Else compute two scalars in token1:
  - `A = amount_in * f * v_fee` (total fee value if the whole swap stays in-range),
  - `b = f * v_fee * k_cap` (fee value per unit `L` in the crossing regime).
- If `b - c_flash <= 0`: set `L_target = 0` (even the best-case marginal fee capture does not cover marginal financing cost).
- Else if `L_max <= L_full`: set `L_target = L_max` (still in the “crossing” regime at the cap, where profit is linear in `L`).
- Else (full-in-range regime is reachable):
  - Compute the interior maximizer `L_star = sqrt((A * E) / c_flash) - E`.
  - Clamp it to the feasible interval: `L_target = min(L_max, max(L_full, max(0, L_star)))`.
  - If this yields `L_target <= 0`, Jiter skips.

**Step 6 — final profitability filter (uses the chosen `L_target`)**
Even after the closed-form choice, the engine re-checks profitability using the actual minted principal for `L_target`:
- Compute principal for `L_target`: `(amt0, amt1) = minted_amounts_at_S(L_target, sa, sb, S_now)`.
- Flash fee: `flash_fee_y = jit_flash_loan_fee * (amt0 * m_exec + amt1)` (if the borrowed value is positive).
- Expected in-range fee value in token1:
  - `L_total_tick = E + L_target`
  - `fee_share = L_target / L_total_tick`
  - `in_range_input = min(amount_in, k_cap * L_total_tick)`
  - `fee_total_value_y = in_range_input * f * v_fee`
  - `expected_fee_capture_y = fee_share * fee_total_value_y`
- Skip if `expected_fee_capture_y - flash_fee_y <= 0`.

**Profit model (math summary, matches the code path above)**
Let:
- `E` be the existing band liquidity (`L_existing_band`),
- `L` be the added JIT liquidity,
- `a` be the swap pre-fee input (`amount_in`),
- `f` be the taker fee for the target swap's input direction,
- `v` be the token-to-token1 conversion factor (`v_fee`),
- `k` be the tick capacity per unit liquidity (`k_cap`), and
- `c` be the financing cost per unit liquidity (`c_flash`).

Then the sizing rule is derived from the objective:

$$
\Pi(L) = \frac{L}{E+L}\,f\,v\,\min\!\bigl(a,\,k(E+L)\bigr) - cL.
$$

Define the “full-in-range” threshold (the smallest `L` that keeps the whole swap inside the tick):

$$
L_{\text{full}} = \max\!\left(0,\; \frac{a}{k} - E\right).
$$

In the full-in-range regime, $\min(a, k(E+L)) = a$, so:

$$
\Pi(L) = A\frac{L}{E+L} - cL,\qquad A = fva,
$$

which yields the stationary point used in code:

$$
L^* = \sqrt{\frac{AE}{c}} - E.
$$

### Accounting model (flash-funded mint, impactful burn)
- Mint is treated as flash-funded:
  - Jiter may run negative inventories (`wallet_x`, `wallet_y`) temporarily.
  - No CEX conversion impact is applied at mint time (principal is “borrowed”, not bought).
  - The flash fee is deducted from `wallet_y` and accumulated in `flash_fees_paid_y`.
- Burn withdraws principal + fees and then converts any net token0 inventory to token1 at the **current** `ref.m`, applying immediate CEX impact.
- The JIT “success” activity marker is recorded only if the targeted swap actually executed (i.e., it was not skipped by the execution-time slippage gate).

---

## Rebalancing benchmark (LVR bookkeeping) — how LP “hedged PnL” is computed

This model computes loss-versus-rebalancing (LVR) by comparing each LP’s wealth to a *delta-hedged benchmark* tracked in `LPAgent.rebalancer` (`RebalancerState` in `core/agents.py`).

Key mechanics:
- **Benchmark token0 exposure**:
  - `x_target = lp_token0_exposure(lp, S_now)` includes token0 in wallet plus token0 principal plus uncollected token0 fees.
- **Benchmark accrual on every CEX move**:
  - Whenever the CEX price changes (diffusion or impact), `_broadcast_price_move(M_new)` accrues:
    - `ΔR = x_prev * (M_new - last_M)`
    - `cumulative_R += ΔR`
    - `last_M ← M_new`
- **Rebalancing to the new exposure**:
  - `_rebalance_lp_to_target(lp, M_now, S_now)` updates the benchmark’s `x_prev` to match `x_target` (and adjusts benchmark cash) whenever:
    - positions change (mint/burn), or
    - the pool price moves and a position was “touched” by a swap (batched through `_flush_pending_rebalance()`), or
    - the engine calls `_rebalance_all(...)` at block boundaries.
- **Reported hedged PnL**:
  - At end of block, LP wealth is marked to market in token1:
    - `V_lp = lp_wealth_y(lp, pool.S, ref.m)`
  - The benchmark value is:
    - `V_reb = initial_rebal_value_y + cumulative_R`
  - Hedged PnL is reported as:
    - `PnL_hedged = V_lp - V_reb`
  - (The model also records fees earned and can compute `LVR = fees_value - PnL_hedged` at the cohort level.)

---

## CEX impact model (ReferenceMarket)

Whenever an agent “touches the CEX”, `scripts/run.py` applies **permanent additive impact** immediately:
- The signed CEX trade size is `Δa` in **token0 units**:
  - `Δa > 0`: buy token0 (pushes `m` up)
  - `Δa < 0`: sell token0 (pushes `m` down)
- Impact function (from `ReferenceMarket.apply_impact_only` in `core/utils.py`):
  - `impact = kappa * sign(Δa) * |Δa|^xi`
  - `m ← max(1e-12, m + impact)`
- In `scripts/run.py`, `kappa` is set when constructing the reference market (currently `kappa = 1e-3`).

Diffusion is separate and happens via `ref.diffuse_only()` during the micro-step loop:
- In non-Heston modes, this is a GBM-style multiplicative update `m ← m * exp( … )` using `mu` and the current `sigma`.
- In Heston mode, variance is evolved first and then used for the price update.

---

## DEX fee allocation (how LPs earn fees)

Swaps charge fees on the **input** token (fee-on-input). During swap execution, the pool calls the callback `allocate_fees(...)` once per tick-span segment:
- Callback signature: `allocate_fees(token, fee_amt, tick_snapshot, L_snapshot)`
  - `token ∈ {"x","y"}` indicates which token the fee is paid in (matches swap direction).
  - `tick_snapshot` is the tick band being traversed for that segment.
  - `L_snapshot` is the active liquidity in that band before the segment is applied.
- Positions are indexed by tick coverage in `positions_by_tick[tick]`.
  - Fees are distributed pro-rata within that tick band: each position gets `fee_amt * (pos.L / total_L_in_band)`.
  - Token0 fees accumulate in `pos.fees0`; token1 fees accumulate in `pos.fees1`.
  - LP-level cumulative fee counters `lp.fees0_earned` / `lp.fees1_earned` are also incremented.
- Even if `fee_amt == 0`, the callback still marks LP owners as “touched” so the LVR benchmark can be rebalanced consistently after swaps.
