# JEDC Revision A12 — Opening Price-Gap Signal vs. Same-Block Ordinary-LP Flow LVR Diagnostics (`R1.9`, `R1.11`, `R1.12`)

## Rettifica di semantica e interpretazione

La rilettura di `scripts/analysis/signal_diagnostics.py:136–211` verifica che entrambi i prezzi usati per il gap sono i close a t−1; f_prev è anch'esso a t−1. Si tratta quindi del gap confermato all'inizio del blocco, prima dell'evoluzione intra-blocco, non del gap fresco al confine pre-replay. I CSV e i coefficienti sotto non cambiano. Le interpretazioni precedenti «drives/suppresses residual correlation», sufficienza della fee o causalità del solo controller non sono dimostrate dalle correlazioni: B dipende dalla fee e la distribuzione degli stati cambia endogenamente. Il testo corrente del manoscritto e la lettera adottano questa rettifica; i blocchi B31 e le interpretazioni sotto restano la versione storica. Si veda `docs/jedc_reviewer_alignment_audit.md`. Nessun risultato o produttore è modificato.

## 1. Scientific Claim & Scope (`E20`)

**Claim:** Under the revised experimental protocol (`QE-M128` Heston discretization and `indexed_v1` primitive RNG coupling), the pre-replay opening absolute log-price gap $g_t = |\ln P_t^{\mathrm{open}} - \ln m_t^{\mathrm{open}}|$ is a direct, statistically strong predictor of same-block ordinary-LP flow LVR residual $Y_t = \Delta \mathrm{Fee}_t^{\mathrm{ord}} - \Delta H_t^{\mathrm{ord}}$ across all four fee schedules (`matched_toxicity`, `volatility_dex`, `volatility_cex`, and `toxicity`). Moreover, while the excess gap beyond the inherited fee band $B_t = \max(0,\, g_t + \ln(1 - f_{t^-}))$ remains strongly correlated with $Y_t$ under constant and volatility-based fees ($r \in [0.57, 0.63]$, $\rho \in [0.45, 0.58]$), the price-gap (`toxicity`) controller drives the residual correlation between $B_t$ and $Y_t$ close to zero ($r = 0.012 \pm 0.071$ in the 4-policy campaign; $r = 0.084 \pm 0.078$ across the $N=6$ long-horizon `A08`/`A09` runs) by widening the fee wedge specifically in high-gap blocks so that block fee revenue $\Delta \mathrm{Fee}_t^{\mathrm{ord}}$ matches realized flow LVR $Y_t$.

At the same time, following `R1.9` and `docs/jedc_a12_signal_description.md`, we retain two explicit qualifications:
1. $g_t$ and $B_t$ are **stale-quote price-gap / arbitrage-pressure proxies** rather than direct measures of trader private information.
2. Under the baseline calibration, the price-gap (`toxicity`) rule and the `volatility_cex` rule are **external-reference (oracle-assisted) benchmarks** because they observe $m_t$, whereas `volatility_dex` is a **self-contained on-chain controller** that relies solely on validated DEX prices.

---

## 2. Experimental Design & Provenance

- **Config:** `configs/experiments/jedc_A12_signal_diagnostics_v1.yml`
- **Analysis & Figure Runner:** `scripts/analysis/signal_diagnostics.py`
- **Unit & Integration Tests:** `tests/test_signal_diagnostics.py`
- **Artifacts Root:** `abm_results/scenarios/jedc_revision_A12_signal/pilot_1500_300_v1/`
- **Manuscript Figures:**
  - `paper/images/jedc_a12_signal_lvr_diagnostics.pdf` (`.png`)
  - `paper/images/jedc_a12_microstructure_band_visibility.pdf` (`.png`)

### Two Complementary Empirical Datasets
1. **Four-Policy Paired Campaign (`pilot_1500_300_v1`):**
   - Evaluates all four schedules (`matched_toxicity` at constant $5.5722$ bps, `volatility_dex`, `volatility_cex`, and `toxicity`) in `Model1` (`passive_share = 0.5`, `p_jit = 0.0`, `impact_scale = 1.0`) with `DEX_price` and `CEX_price` explicitly recorded in `record_keys`.
   - Horizon: $T = 1500$ blocks, post-burn-in evaluation window $[300, 1500)$ ($1200$ blocks per run), paired across $N = 3$ independent seeds (`1701, 1702, 1703`; 12 runs total, $3600$ post-burn-in blocks per policy).
   - Verified exact primitive RNG coupling across all 4 policies and exact cohort accounting conservation (`seed + passive + active + jit == all_lp`).
2. **Long-Horizon Retained Reconciliation (`A08_long_q0.5` and `A09_long_impact1.0`):**
   - Evaluates `matched_toxicity` ($5.5722$ bps) and `toxicity` on the already-certified long-horizon runs ($T = 13000$, post-burn-in window $[3000, 13000)$, $10{,}000$ blocks per run) from `A08` (`passive_share = 0.5`, seeds `1501, 1502, 1503`) and `A09` (`impact_scale = 1.0`, seeds `1601, 1602, 1603`), providing $N = 6$ long-horizon seeds ($60{,}000$ post-burn-in blocks per policy).
   - Note on `A05`/`A06`/`A07` archives: Those earlier campaigns recorded cohort accounting series (`fee_flow`, `H`, `V`, `V_reb`) and `pool_Empty_fee`, but omitted `DEX_price` and `CEX_price` from `record_keys`. `A08` and `A09` included `DEX_price` and `CEX_price` in `NATIVE`, enabling exact long-horizon verification without modifying historical archives.

---

## 3. Quantitative Results (`R1.9`, `R1.12`)

### 3.1 Four-Policy Paired Campaign ($T=1500$, Window $[300, 1500)$, $N=3$ Seeds `1701..1703`, Sample SD `ddof=1`)

| Fee Schedule | Applied Fee (bps) | Raw Gap $g_t$ (bps) | Excess Gap $B_t$ (bps) | $\mathrm{Pearson}(g_t, Y_t)$ | $\mathrm{Spearman}(g_t, Y_t)$ | $\mathrm{Pearson}(B_t, Y_t)$ | $\mathrm{Spearman}(B_t, Y_t)$ | $\mathrm{Pearson}(g_t, \Delta\mathrm{Fee}_t)$ | Window $\Delta\mathrm{Fee}^{\mathrm{ord}}$ | Window $Y^{\mathrm{ord}}$ ($\mathrm{LVR}$) | Window $\Delta H^{\mathrm{ord}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `matched_toxicity` (constant) | $5.57 \pm 0.00$ | $4.45 \pm 0.12$ | $0.72 \pm 0.07$ | $0.534 \pm 0.044$ | $0.387 \pm 0.015$ | $0.633 \pm 0.085$ | $0.451 \pm 0.020$ | $0.528 \pm 0.083$ | $38.90 \pm 2.87$ | $37.64 \pm 3.61$ | $+1.26 \pm 5.88$ |
| `volatility_dex` (on-chain) | $2.31 \pm 0.46$ | $3.07 \pm 0.56$ | $1.21 \pm 0.11$ | $0.447 \pm 0.152$ | $0.480 \pm 0.027$ | $0.571 \pm 0.166$ | $0.547 \pm 0.009$ | $0.668 \pm 0.079$ | $21.33 \pm 3.86$ | $32.57 \pm 4.34$ | $-11.24 \pm 7.73$ |
| `volatility_cex` (oracle) | $1.70 \pm 0.10$ | $2.74 \pm 0.11$ | $1.28 \pm 0.11$ | $0.611 \pm 0.074$ | $0.559 \pm 0.020$ | $0.627 \pm 0.097$ | $0.582 \pm 0.005$ | $0.536 \pm 0.104$ | $27.91 \pm 3.98$ | $33.90 \pm 5.76$ | $-5.99 \pm 2.54$ |
| `toxicity` (price-gap, oracle) | $6.06 \pm 0.04$ | $6.66 \pm 0.12$ | $1.23 \pm 0.02$ | $0.345 \pm 0.021$ | $0.468 \pm 0.028$ | $0.012 \pm 0.071$ | $0.050 \pm 0.017$ | $0.416 \pm 0.036$ | $59.28 \pm 3.53$ | $39.33 \pm 7.61$ | $+19.95 \pm 4.18$ |

*(Entries report across-seed $\text{mean} \pm \text{SD}$ with `ddof=1`; $\text{MCSE} = \text{SD}/\sqrt{3}$ is reported in `summary_correlations.csv`.)*

### 3.2 Long-Horizon Reconciliation ($T=13000$, Window $[3000, 13000)$, `A08` + `A09`)

| Dataset ($10{,}000$ blocks/seed) | Fee Schedule | Seeds ($N$) | Applied Fee (bps) | Raw Gap $g_t$ (bps) | Excess Gap $B_t$ (bps) | $\mathrm{Pearson}(g_t, Y_t)$ | $\mathrm{Spearman}(g_t, Y_t)$ | $\mathrm{Pearson}(B_t, Y_t)$ | $\mathrm{Spearman}(B_t, Y_t)$ | Window $\Delta\mathrm{Fee}^{\mathrm{ord}}$ | Window $Y^{\mathrm{ord}}$ ($\mathrm{LVR}$) | Window $\Delta H^{\mathrm{ord}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A08_long_q0.5` | `matched_toxicity` | $3$ (`1501..1503`) | $5.57 \pm 0.00$ | $4.37 \pm 0.05$ | $0.64 \pm 0.03$ | $0.448 \pm 0.048$ | $0.406 \pm 0.010$ | $0.487 \pm 0.054$ | $0.461 \pm 0.009$ | $293.08 \pm 4.66$ | $209.51 \pm 23.18$ | $+83.57 \pm 20.74$ |
| `A08_long_q0.5` | `toxicity` | $3$ (`1501..1503`) | $5.11 \pm 0.08$ | $5.60 \pm 0.11$ | $1.03 \pm 0.02$ | $0.356 \pm 0.026$ | $0.435 \pm 0.011$ | $0.081 \pm 0.066$ | $0.067 \pm 0.008$ | $344.66 \pm 20.64$ | $215.88 \pm 25.27$ | $+128.78 \pm 8.22$ |
| `A09_long_impact1.0` | `matched_toxicity` | $3$ (`1601..1603`) | $5.57 \pm 0.00$ | $4.39 \pm 0.06$ | $0.65 \pm 0.03$ | $0.495 \pm 0.028$ | $0.402 \pm 0.014$ | $0.540 \pm 0.026$ | $0.458 \pm 0.010$ | $300.73 \pm 11.07$ | $211.05 \pm 22.66$ | $+89.68 \pm 13.59$ |
| `A09_long_impact1.0` | `toxicity` | $3$ (`1601..1603`) | $5.11 \pm 0.19$ | $5.61 \pm 0.21$ | $1.03 \pm 0.04$ | $0.313 \pm 0.081$ | $0.444 \pm 0.001$ | $0.087 \pm 0.103$ | $0.059 \pm 0.011$ | $359.33 \pm 20.56$ | $214.53 \pm 24.89$ | $+144.80 \pm 13.09$ |
| **Pooled Long** | `matched_toxicity` | $6$ | $5.57 \pm 0.00$ | $4.38 \pm 0.05$ | $0.65 \pm 0.03$ | $0.471 \pm 0.043$ | $0.404 \pm 0.011$ | $0.514 \pm 0.047$ | $0.459 \pm 0.008$ | $296.91 \pm 8.67$ | $210.28 \pm 20.52$ | $+86.63 \pm 16.04$ |
| **Pooled Long** | `toxicity` | $6$ | $5.11 \pm 0.13$ | $5.61 \pm 0.15$ | $1.03 \pm 0.03$ | $0.334 \pm 0.059$ | $0.440 \pm 0.009$ | $0.084 \pm 0.078$ | $0.063 \pm 0.010$ | $351.99 \pm 20.10$ | $215.20 \pm 22.44$ | $+136.79 \pm 13.13$ |

### 3.3 Mechanistic Interpretation
1. **Why raw opening gap $g_t$ correlates with flow LVR $Y_t$ across all regimes:**
   At the opening of block $t$, $g_t = |\ln P_t^{\mathrm{open}} - \ln m_t^{\mathrm{open}}|$ measures the stale-quote discrepancy accumulated since the last block execution. Priority arbitrageurs trade at the start of the block replay whenever $g_t$ exceeds the combined fee-and-flash-loan threshold. Larger opening gaps induce larger priority arbitrage trades against standing liquidity, generating larger same-block rebalancing deficits $Y_t$ (`Pearson` $0.345$–$0.611$, `Spearman` $0.387$–$0.559$).
2. **Why excess gap $B_t$ diverges between non-targeted and price-gap schedules:**
   Under `matched_toxicity`, `volatility_dex`, and `volatility_cex`, the inherited fee $f_{t^-}$ is either constant or driven by smoothed squared returns rather than the contemporaneous CEX–DEX level wedge. Consequently, when $g_t$ spikes above the fee band, $B_t > 0$ directly tracks the uncompensated arbitrage bite (`Pearson` $0.571$–$0.633$, `Spearman` $0.451$–$0.582$), and in high-gap bins ($g_t \ge 10$ bps) mean block LVR $Y_t$ substantially exceeds mean block fee income $\Delta \mathrm{Fee}_t^{\mathrm{ord}}$.
   By contrast, under the `toxicity` schedule, $f_t$ is updated proportionally to the EWMA of $B_t$. Whenever a persistent price gap opens, the inherited band $b_t^- = -\ln(1 - f_{t^-})$ widens alongside $g_t$, suppressing marginal excess-gap sensitivity (`Pearson(B_t, Y_t)` drops to $0.012 \pm 0.071$ in the 4-policy campaign and $0.084 \pm 0.078$ in the long runs) while raising the fee charged on swaps in high-gap bins ($[10,20)$ and $[20,40)$ bps) so that mean block fee flow matches or slightly exceeds mean block LVR residual.

---

## 4. Visual Clarity of the No-Arbitrage Band (`R1.11`)

To address `R1.11` (the light grey band in Figure 1 of the original submission was almost invisible under the $1\text{ bp}$ static fee because $\pm 2.0\text{ bps}$ around $\$1{,}940$ spans only $\approx \$0.78$ over a $\$30$ vertical price range), `paper/images/jedc_a12_microstructure_band_visibility.pdf` introduces three visual improvements using the exact retained trajectory `paper/tables/microstructure_price_zoom_values.csv`:
1. **High-contrast amber band (`#fde68a`) with explicit dark-amber boundary lines (`#b45309`)** for both $\mathrm{band}_{\mathrm{low}} = m_{t-1}(1-f_t)/(1+\phi_{\mathrm{flash}})$ and $\mathrm{band}_{\mathrm{high}} = m_{t-1}(1+\phi_{\mathrm{flash}})/(1-f_t)$.
2. **Magnifying inset on Panel (a)** zooming into blocks $5222$–$5230$, making the $\pm 2.0\text{ bps}$ ($\approx \$0.78$) static band clearly visible in price units.
3. **Bottom panels (c)–(d) in signed log-deviation basis points** relative to $m_{t-1}$, $10^4 \ln(P_t / m_{t-1})$ vs. $\pm 10^4 \ln((1+\phi_{\mathrm{flash}})/(1-f_t))$, directly contrasting the flat $\pm 2.0\text{ bps}$ static corridor with the state-contingent widening of the price-gap corridor up to $\pm 70\text{ bps}$ during stale-quote episodes.

---

## 5. Draft Manuscript Block `B31` (for Section 4.1 / Section 4.2)

```latex
\paragraph{Empirical validation of the opening price-gap proxy.}
To verify that the opening CEX--DEX price gap captures block-level adverse-selection pressure as intended, we evaluate the block-level relationship between the pre-replay opening absolute log-price gap $g_t = |\ln P_t^{\mathrm{open}} - \ln m_t^{\mathrm{open}}|$, the excess gap beyond the inherited fee band $B_t = \max(0,\, g_t + \ln(1 - f_{t^-}))$, and the same-block ordinary-LP flow LVR residual $Y_t = \Delta\mathrm{Fee}_t^{\mathrm{ord}} - \Delta H_t^{\mathrm{ord}}$. Figure~\ref{fig:a12_signal_diagnostics} reports the binned conditional profiles of $Y_t$ and $\Delta\mathrm{Fee}_t^{\mathrm{ord}}$ across opening-gap bins together with across-seed Pearson ($r$) and Spearman ($\rho$) correlations ($N=3$ paired seeds under the revised \texttt{QE-M128} and \texttt{indexed\_v1} protocol). Across all four fee rules, the raw opening gap $g_t$ is strongly and positively associated with same-block ordinary-LP flow LVR ($r = 0.534 \pm 0.044$, $\rho = 0.387 \pm 0.015$ under the constant $5.57$~bps mean-matched control; $r = 0.447 \pm 0.152$, $\rho = 0.480 \pm 0.027$ under on-chain DEX volatility; $r = 0.611 \pm 0.074$, $\rho = 0.559 \pm 0.020$ under oracle-assisted CEX volatility; and $r = 0.345 \pm 0.021$, $\rho = 0.468 \pm 0.028$ under the price-gap controller). Reconciling against the long-horizon $T=13{,}000$ campaigns ($N=6$ pooled seeds over blocks $[3000,13000)$ from our LP-composition and CEX-impact experiments) confirms virtually identical long-run correlations ($r = 0.471 \pm 0.043$, $\rho = 0.404 \pm 0.011$ for the constant $5.57$~bps control and $r = 0.334 \pm 0.059$, $\rho = 0.440 \pm 0.009$ for the price-gap rule). Crucially, under the constant and volatility-based rules, high opening gaps ($g_t \ge 10$~bps) generate large uncompensated excess gaps $B_t$ that correlate strongly with $Y_t$ ($r \in [0.571, 0.633]$), leaving block fee revenue well below realized flow LVR in stressed bins. Under the price-gap controller, by contrast, the inherited fee band widens with $B_t$, driving the residual correlation between $B_t$ and $Y_t$ close to zero ($r = 0.012 \pm 0.071$ in the four-policy campaign and $r = 0.084 \pm 0.078$ across the long runs) and raising fee collection in high-gap bins to match realized flow LVR.
```
