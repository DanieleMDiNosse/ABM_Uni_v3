# Point-by-point response to the reviewers

**Authors:** Daniele Maria Di Nosse and Fabrizio Lillo  


We thank both reviewers for their careful reading and constructive suggestions. Their reports helped us see two weaknesses in the original paper. The explanation of the model placed too much weight on technical detail before making its economic purpose clear. More importantly, some of our conclusions were broader than the comparisons supporting them.

We have revised the paper with these concerns in mind. We introduce the agents and market mechanisms more gradually, explain the benchmarks before using them, and distinguish familiar mechanisms from the questions our simulations can help quantify. We also extend the comparisons beyond the original low constant fee. The revised experiments examine higher constant fees, changes in the composition and fee sensitivity of trading demand, short-lived liquidity provision, the mix of active and passive providers, and external-market price impact.

The central message is now more specific and grounded in a unified, ten-seed Feller-satisfying Heston simulation suite (`2κθ/σ_v² = 1.10`, `QE-M/128`, `indexed_v1`: 726 unique trajectories in the mechanism-decomposition campaign plus 360 unique trajectories regenerating the full cross-scenario and block-time sweeps). Dynamic fees are not always better than constant fees. In the settings we study, a rule based on the price gap between the pool and the external market improves both ordinary-LP hedged profit and smart-trader DEX participation relative to a constant fee chosen in a separate calibration sample (`4.52` bps in Model 1). Making uninformed demand sensitive to fees compresses absolute profits sharply (by 68.2% at the strongest sensitivity tested), although the relative advantage over the retained constant fee remains positive across all three sensitivity levels. Most importantly, when short-lived JIT liquidity enters under the Feller-satisfying volatility process, it erodes virtually the entire ordinary-LP monetary PnL premium over the constant control (by 98.3%, leaving the monetary gap statistically indistinguishable from zero), while the price-gap rule still retains more than twice the smart-router execution share at virtually identical ordinary-LP profit.

Below, we reproduce the reviewers' comments and respond to each in turn. The R1 and R2 identifiers are used only to make this exchange easier to follow. Quoted passages preserve the original wording; PDF line breaks and line-end word splitting have been removed for readability. After each response, we identify the relevant sections, figures, tables or equations in the revised manuscript PDF. All page references refer to the page numbers printed in that manuscript, not to pages of this response letter or the original submission.

A brief note on the reported numbers may help. Unless stated otherwise, profits refer to active and passive standing liquidity providers together, excluding the initial background liquidity and the short-lived provider. We call these “ordinary LPs.” Their hedged profit measures performance relative to a self-financing rebalancing portfolio, rather than the gain from simply holding assets whose prices rise. Monetary amounts are in token1. All experiments in the revised manuscript run for 13,000 blocks under the unified Feller-satisfying Heston specification (`2κθ/σ_v² = 1.10`, `QE-M/128`, baseline block duration `B = 5` s) and measure flow outcomes over the post-burn-in window `[3000,13000)` (`10,000` blocks per run). Constant-fee controls are frozen on two separate calibration seeds (`21001–21002`), and every evaluation cell uses ten disjoint paired seeds (`22001–22010`) synchronized via the `indexed_v1` protocol. Where we report “±”, it is the sample standard deviation (`ddof = 1`) across seeds, supplemented by the Monte Carlo standard error (`MCSE = SD / sqrt(10)`). For policy differences, we first take the difference within each seed and then summarize those paired differences. Both the cross-scenario summary in Section 4.2 (`B = 5` s across Models 0–2) and the Model 2 block-time sweep in Section 4.4 (`B ∈ {2, 4, 5, 6, 8, 12, 16}` s) have been fully regenerated under this exact same Feller-satisfying `QE-M/128` and `indexed_v1` protocol, so no legacy non-Feller sweeps remain in the manuscript.

## Responses to Reviewer 1

### R1.1 — Readability, title and abstract

**Comment:**

> The paper contains a lot of material, it can be difficult to read for standard readers of JEDC (economists unfamiliar with terms like minting, burning, gas, flash-loans, jiter and a impressive list of acronyms). The arcane language is a blessing, as well as a curse. On the one hand, in fact, the paper can be used to acquire familiarity with mechanisms, definitions, wording and themes of (some) DeFi markets and there are good pointers to the (recent) literature; on the other hand, there are parts that are just tough and quite difficult to read and digest.
>
> I think that the pros are outweighing the cons, even at this stage, and I would publish the paper trying to improve is readability if possible.
>
> • The title is not very informative and may deter readers...
>
> • The abstract too can be improved, it’s filled with freshly defined acronyms and, for instance, I found hard to appreciate, at inception, arguments such as
>
> The analysis suggests that dynamic fee adjustments can improve hedged LP profitability mainly by increasing fee income in states associated with stale-price risk. Depending on the configuration, these rules may also affect realized LVR, but the current aggregate results support compensation for LVR more directly than a reduction of LVR itself.

**Response:** We agree that the original opening asked too much of a reader who was not already familiar with decentralized exchanges. We have rewritten the abstract around a simple economic question: can trading fees compensate liquidity providers for stale-price losses without driving traders away?

The revised abstract explains the market setting in ordinary language before presenting the findings. It no longer introduces the full list of agents and numerical methods at the outset. In the introduction, we explain what the model is intended to compare and why both provider profits and trader participation matter. The title also presents the paper as an evaluation of fee rules, rather than the proposal of a new mechanism.

Our aim is to give the reader a reason to engage with the detailed model before asking them to work through its notation.

**Location:** Title and Abstract (p. 1); Section 1, “Introduction” (pp. 1–4); Section 3.1.5, “Agent Roadmap, Intents, and Mempool Execution” (pp. 12–13).

### R1.2 — Pinpoint references for books [14] and [24]

**Comment:**

> Refs [14] and [24] are full books, it would be nice to be more specific (chapter, pages).

**Response:** We have added the relevant chapters and page ranges so that the reader does not need to search an entire book. The references are Cartea, Jaimungal and Penalva, *Algorithmic and High-Frequency Trading*, Chapter 10, pp. 244–278, and Guéant, *The Financial Mathematics of Market Liquidity*, Chapter 11, pp. 215–255. These are the two books identified as [14] and [24] in the report.

**Location:** Section 1, “Introduction” (p. 2), and Section 2.1, “Analytical and Theoretical Approaches” (pp. 4–5), for the pinpoint book references.

### R1.3 — Model roadmap, agents and reference market

**Comment:**

> The structure of the model include 4 kinds of agents: arbitrageurs, noise traders, liquidity providers (passive, active, jiter, that is MEV-like), endowed with budgets, review clocks, and risk management + perhaps other structural fees. There is also the need to define a data-generation process for the price in the competing centralised exchange (CEX).

**Response:** We have added a roadmap before the detailed agent descriptions. It first separates traders who demand liquidity from agents who supply it. Noise traders submit trades directly to the pool. Smart routers compare the pool with an external market. Arbitrageurs trade when the prices at the two venues are sufficiently far apart. On the supply side, passive providers maintain broad ranges, active providers manage narrower positions, and the optional JIT provider supplies liquidity only around a selected trade.

We then explain the constraints on these actions. Standing providers have limited cash and do not reconsider their positions continuously: they act when their review clock permits, subject to cooldown and other eligibility conditions. Active providers also use recentering and take-profit/stop-loss rules. A scheduled opportunity is therefore not necessarily a completed action.

The external market has two roles: it supplies a reference price and gives smart traders an alternative place to trade. We now distinguish trades completed there during order arrival from orders that wait for the pool's block replay. This makes the sequence easier to follow before introducing the price process and accounting equations. We discuss the limitations of the external-market specification in R2.6 and R2.7.

**Location:** Section 3.1.5, “Agent Roadmap, Intents, and Mempool Execution” (pp. 12–13); Section 3.2, “Reference Market (CEX)” (pp. 13–15); Section 3.4, “Agents” (pp. 17–25).

### R1.4 — Meaning of HODL

**Comment:**

> The text mentions HODL benchmark, but what is this? From investopedia, “HODL, or “hold on for dear life,” is a term used in cryptocurrency communities to describe a strategy of holding onto investments for an extended period, regardless of market volatility”.

**Response:** We now explain HODL as a buy-and-hold strategy: the investor keeps the initial quantities of both tokens instead of placing them in the pool. The portfolio is valued at the current external price.

This matters because buy-and-hold and rebalancing answer different questions. The former asks whether providing liquidity did better than keeping the original assets. The latter helps separate the economics of liquidity provision from exposure to market price movements. We introduce this distinction before interpreting the profit measures.

**Location:** Section 1, “Introduction” (p. 2); Section 3.3, “LVR and PnL Accounting” (pp. 15–17); performance definitions in Section 3.4.2, “Liquidity Providers” (pp. 22–23).

### R1.5 — Relevance and novelty of all three findings

**Comment:**

> Overall, the relevance of the results should be discussed or put into perspective:
>
> 1. The first result appears to be well established in the literature.
>
> First, under block-time execution, static fees are insufficient to compensate standing LPs for stale-quote adverse selection, especially when liquidity is concentrated.
>
> 2. The second one may be more novel.
>
> Second, dynamic fees can improve hedged LP profitability, but the aggregate decomposition shows that this improvement is primarily due to higher fee income rather than necessarily lower cumulative LVR [this is essentially adverse selection cost]
>
> 3. Reword the third one...
>
> Third, fee adaptivity creates an endogenous trade-off: it compensates standing liquidity by widening the fee wedge, but it also reduces smart-router DEX share and, when very short-lived liquidity provision is allowed, can redirect part of the enlarged fee pool toward latency-sensitive liquidity providers.

**Response:** This comment helped us sharpen the contribution. We no longer present losses from stale pool prices as a new mechanism, nor suggest that constant fees are generally unable to compensate providers. In Model 1 under the Feller-satisfying ten-seed evaluation, ordinary-LP hedged profit changes from −41.77 ± 17.12 at a constant fee of 1 bp to +127.73 ± 10.87 at 5 bps, while smart DEX execution share falls from 30.12% to 12.70%. Restoring provider profit while more than halving smart participation is not, by itself, a satisfactory economic outcome. The original low-fee comparison was therefore not enough to establish the value of adapting fees over time.

The revised comparison asks what the dynamic rule adds beyond a higher constant fee. To construct a fairer reference, we first run the dynamic rule on a separate calibration sample (seeds 21001–21002) and measure its average fee. We then charge that single fee throughout the ten evaluation runs (seeds 22001–22010), without re-choosing it after seeing their outcomes. This is what we mean by a calibration-matched constant (`4.5182` bps in Model 1); it does not impose equal realized average fees in the evaluation sample (where price-gap averages `4.43` bps). Against this reference, the price-gap rule earns `+133.81 ± 16.34` rather than `+109.74 ± 11.33` (paired gain `+24.08 ± 20.07`, MCSE `6.35`, positive in `9/10` seeds), while its smart DEX execution share is `28.25%` rather than `13.68%` (`+14.57 ± 1.18` pp, `10/10` seeds). Its fee income is higher (`259.84` vs `232.24`), but its accounting loss-versus-rebalancing residual is not lower (`126.03` vs `122.50`). The improvement is thus better described as compensation for losses, not their elimination, alongside more than double the router participation of the constant control.

We have also rewritten the third finding. Whether a fee rule performs well depends on who continues to trade and who receives the fees. Against its matched constant, the price-gap rule improves both mean profit and smart-trader participation, but it does not outperform every static fee. In the paired ten-seed JIT experiment, enabling short-lived liquidity provision reduces the ordinary-LP monetary profit advantage from `+24.08 ± 20.07` (MCSE `6.35`) to `+0.40 ± 13.70` (MCSE `4.33`, `6/10` positive)—a paired erosion of `+23.68 ± 9.22` (`10/10` seeds), or `98.34%` descriptive erosion—leaving the monetary PnL premium statistically indistinguishable from zero. Yet smart DEX share changes only modestly, from `28.25%` to `27.83%` under price-gap fees and from `13.68%` to `13.14%` under the constant control. Thus, with JIT active, the price-gap rule delivers virtually the same ordinary-LP profit (`+86.26` vs `+85.86`) while preserving more than twice the smart-router execution share. Neither metric alone captures the full outcome. These comparisons replace the earlier, overly general statement about an “endogenous trade-off.”

**Location:** Abstract (p. 1); Section 1, “Introduction” (pp. 1–4); Section 4.3, “Mechanism decomposition: fee levels, demand elasticity, and market structure” (pp. 39–46); Section 5, “Conclusions” (p. 50). Further details appear in responses R2.1–R2.4 below.

### R1.6 — Fee policies versus model specifications

**Comment:**

> End of p 21: “We consider three modes, based on: static...”. Modes or models? Moreover, I read “We consider something based on static”. Static what? This is not good English (even if I perfectly got the point: one mode (?) / model has constant fees).

**Response:** We have replaced this wording with a clear distinction. A **fee policy** determines the fee charged on a trade: it can be constant, respond to volatility, or respond to the price gap. There are two volatility variants, depending on whether they use pool prices or external-market prices.

A **model specification**, by contrast, determines which liquidity providers are present. Thus, changing the fee policy and changing the provider population are separate choices. “Static” now consistently means a constant trading fee.

**Location:** Section 3.5, “Dynamic Fee Schedules” (pp. 25–28), and Section 4.2, “Cross-scenario outcome summary” (pp. 35–38).

### R1.7 — Flash loans, gas and MEV

**Comment:**

> • Section 3.4.1: at this stage, the reader may not know what a flash-loan is, “φflash the flash-loan fee, interpreted as a proportional cost on the borrowed principal”, even though it is explained a few lines later... can exposition be improved?
>
> • p 15: just to know, is this relevant? “where cfix ≥ 0 captures fixed costs (e.g. gas)”.
>
> • The description of arbitrageurs appears to be good, ok!
>
> • p 19, around half: very dense text. MEV, just to begin with, means “maximal extractable value cryptocurrency profit strategies” and again that may be very hard for the newbie... I do not have easy solutions because there is no easy way to describe complex objects. However, I liked the description of the Jiter!

**Response:** We have moved the explanations ahead of the financing notation. A flash loan allows an agent to borrow and repay within the same transaction. If repayment fails, the transaction does not complete. The loan still carries a proportional financing fee, so it is not free capital.

We distinguish this fee from gas, the cost of on-chain execution. In the simulations discussed here, the fixed-cost term is set to zero while the proportional borrowing cost is retained. This choice keeps the comparison focused on the trading and financing wedges. It does not tell us how positive gas costs or competition for transaction priority would change the results.

We also explain maximal extractable value, or MEV, as profit obtainable by selecting or ordering transactions. In our setting, the relevant examples are priority arbitrage and liquidity supplied immediately before, and withdrawn immediately after, a selected swap. We have retained the arbitrageur explanation that the reviewer found helpful.

**Location:** Agent roadmap in Section 3.1.5 (p. 12); Section 3.4.1, “Arbitrageurs” (pp. 17–19), including the gas-cost explanation on p. 18; “JIT LP (Jiter)” paragraph in Section 3.4.2 (p. 22).

### R1.8 — The 90% JIT cap and optimized mint size

**Comment:**

> What is the meaning of the sentence “The mint size is not a fixed 90% liquidity target...”?

**Response:** The original sentence was unnecessarily indirect. The parameter sets a maximum: after adding liquidity, the JIT provider may hold at most 90% of the liquidity in the targeted tick. It is not instructed to reach that share on every occasion, and the number does not describe its share of all pool fees.

Within that limit, the agent chooses how much to supply by comparing the expected value of the complete transaction. It counts both the change in the assets returned when the position is closed and the fees earned, then subtracts borrowing costs. The preferred choice may be smaller than the cap, equal to it, or zero. A trading fee above the borrowing rate does not, by itself, guarantee a profitable opportunity.

We have updated the description to match the inventory-aware rule used in the JIT experiment. We also make clear that this experiment does not test alternative caps or financing costs.

**Location:** “JIT LP (Jiter)” paragraph in Section 3.4.2, “Liquidity Providers” (p. 22); Section 4.3.3, “Paired JIT counterfactuals, LP composition, and CEX price impact” (pp. 44–46), especially Table 7 and the JIT-entry discussion (p. 44).

### R1.9 — Why the price-gap proxy is called “toxic”

**Comment:**

> p 22: I did not understand why this would be toxic, “This controller measures arbitrage “toxicity” via the price gap that exceeds the current fee band.” Help the reader and expand.

**Response:** We now explain the economic idea before using the label. If the pool price has become stale relative to the external market, an arbitrageur may trade against it on terms that disadvantage the liquidity providers. A larger price gap can therefore indicate greater exposure to stale-price trading. “Toxicity” is shorthand for this exposure; it is not a direct observation of traders' private information.

We have also clarified when the signal is measured. It uses the confirmed pool and external prices from the end of the previous block, together with the inherited fee. Those values are available when the next block begins. They are not the fresh prices observed just before replay, after prices have evolved within the block.

The simulations support a strong association between this signal and subsequent losses across the full post-burn-in evaluation window `[3000,13000)` over all ten paired seeds (`100,000` blocks per policy in Model 1). Under the constant `4.52` bps control, correlations with same-block flow LVR are `0.528 ± 0.073` (Pearson) and `0.404 ± 0.024` (Spearman) for the raw gap `g_t`, and `0.573 ± 0.057` / `0.470 ± 0.026` for the excess gap `B_t` beyond the inherited fee band; fees cover only `41.4%` of flow LVR in high-gap blocks (`g_t ≥ 10` bps), yielding mean block PnL `−1.322` token1 in `[40,+inf)`. Under the price-gap rule, by contrast, the excess-gap correlation collapses close to zero (`0.078 ± 0.073` Pearson, `0.071 ± 0.015` Spearman), fees cover `116.6%` of flow LVR across high-gap blocks, and mean block PnL remains positive even in the `[40,+inf)` bin (`+0.033` token1/block at mean applied fee `70.46` bps).

These numbers help explain the signal, but they do not prove that the controller removes adverse selection. The fee changes the distribution of price gaps and trading outcomes, and the loss measure is an accounting residual derived from fees and hedged profit. We therefore describe the correlations as simulation diagnostics, not a causal test or proof that no further information remains in the gap.

**Location:** “Opening price-gap (toxicity) fee” paragraph in Section 3.5 (p. 27); Section 4.1, “Microstructure diagnostics and opening price-gap validation” (pp. 30–35); Table 2 (p. 34) and Figure 3 (p. 35).

### R1.10 — The fixed 50/50 passive–active split

**Comment:**

> Results, Section 4, p 24.
>
> (It is assumed an equal split of the LP population, 50-50 is fixed, as opposed to endogenous. This may be a major flaw of your results that, indeed, hold only if that 50-50 is there. Any comment?)

**Response:** We agree that the equal split should not be treated as innocuous. We have compared five active-provider shares—20%, 40%, 50%, 60% and 80%—while keeping total initial capital, background liquidity and fee controls unchanged across ten paired seeds, giving 100 runs across two fee policies.

The composition matters substantially. As the active share rises from 20% to 80%, ordinary-LP hedged profit under the price-gap rule falls by 49.4%, from `209.65 ± 19.08` to `106.01 ± 9.88` (all-LP hedged profit falls 53.6%, from `250.88` to `116.53`), because aggregate flow LVR more than triples (`58.3` to `186.9`), while smart DEX execution share rises from `25.97%` to `29.32%`. Changing the population therefore affects both aggregate profit and trader participation, not only how a fixed amount is shared.

The mean comparison between fee rules nevertheless survives across all five compositions. In ascending order of the active share, the mean paired price-gap advantages over the constant `4.52` bps control are `+73.34 ± 17.24` (MCSE `5.45`, `10/10` positive), `+31.09 ± 15.91` (`5.03`, `10/10`), `+24.08 ± 20.07` (`6.35`, `9/10`), `+20.10 ± 18.34` (`5.80`, `8/10`) and `+19.16 ± 19.16` (`6.06`, `8/10`)—positive by at least `3.2× MCSE` at every composition, with positive mean gains for both active and passive cohorts (though 2 of 10 individual seeds are negative at 60% and 80% active share). We interpret this as sensitivity to an imposed population mix, not a model of how providers would choose strategies or evidence of an optimal mix. A share of agents also need not equal the same share of capital, liquidity or fees.

**Location:** Section 4.3.3, “Paired JIT counterfactuals, LP composition, and CEX price impact” (pp. 44–46); Table 8, Panel A (p. 45), and Figure 7(a) (p. 46).

### R1.11 — Visibility of the no-arbitrage band

**Comment:**

> I do not see any no-arbitrage band in the figure, I just cannot see it...

**Response:** We have made the band easier to see rather than asking the reader to infer it from faint shading. Complementing the full price-level trajectory in Figure 1(a), the revised Figure 1(b) (rendered from the paired Feller Model 0 evaluation trajectory `seed 22001`, blocks `9340–9400`) plots signed log-deviations in basis points relative to `m_{t-1}` using a high-contrast corridor with explicit boundary lines and a magnified inset over blocks `9346–9354` for the static regime.

This is particularly important for the low constant fee. With a 1 bp trading fee and a 1 bp flash-loan fee, the corridor is only about ±2.0 bps wide and is easily lost on a broad price axis, whereas the price-gap band widens up to ±74.6 bps during stressed episodes in the same window. The revised display also identifies the lagged reference price `m_{t-1}` around which the corridor is drawn.

**Location:** Figure 1(b) (p. 32) and its explanation in Section 4.1, “Microstructure diagnostics and opening price-gap validation” (pp. 30–31).

### R1.12 — A common seed does not align inputs

**Comment:**

> I’m not sure using the seed in this way is useful, “attenuated in the same representative seed”. I believe that, beginning with the same seed has nothing to do with the alignment of the time series in the two cases. In different markets, the presence of different agents and mechanisms dis-align the random noise that are drawn. This occurs immediately. Hence, the action of the agents (even of the same agent) are different and there is really no point in comparing them. Take an abstract Model A, fix seed 123 so that the agents are heterogenous based on random variables xi, i = 1, .... Now consider abstract Model B, fix seed 123 but at some point, say, three more draws y1, y2, y3 are needed for functioning, and agents are now heterogenous based on x1, x2, x3, y1 = x4, y2 = x5, y3 = x6, ... in the twin simulation. Agents, as well as actions and consequences are path dependent and there is some ontological slippage: the fourth agent “is” x4 in the first case and “is” x7 in the second case, even if the seed is the same. The only reasonable way to compare things would be to save the random numbers used with a given seed, so that (the same) agents needing random inputs can be given the very same draws in different models.

**Response:** We agree with the reviewer. Starting two simulations with the same seed is not enough: if one model needs an extra random draw, all later draws in a shared sequence can become misaligned. The original wording did not adequately distinguish this from a genuinely controlled comparison.

For example, suppose two runs start from the same random sequence. In the first, the next number is used for the next market shock. In the second, an extra agent decision consumes that number first, so the market shock uses the following number instead. Although both runs began with the same seed, they no longer face the same market shock. A difference in profits could then reflect different shocks as well as different policies.

For the new experiments, we use the `indexed_v1` protocol. Rather than taking the next number from a single stream, the simulator assigns random inputs to a particular component and event. An additional draw in one part of the model therefore does not shift unrelated draws elsewhere. The retained records check which inputs are shared across the comparisons.

This aligns the relevant exogenous inputs, not the outcomes. Prices, routing choices, eligible actions and profits may still differ because the policies change the market. We also do not assume automatic alignment across different populations or numerical integration schemes. All figures and tables across Sections 4.1–4.4—including Figures 1–2 (paired Feller `seed 22001` realizations, explicitly qualified as illustrative rather than ensemble averages), Section 4.2 (Figure 4 and Tables 3–4), Section 4.3, and Section 4.4 (Figures 8–9)—are generated under this unified `indexed_v1` Feller protocol.

**Location:** Experimental protocol at the start of Section 4 (p. 28) and random-input example at the start of Section 4.3 (p. 39); paired single-seed qualification in Section 4.1 (pp. 30–33); unified ten-seed paired tables and figures in Sections 4.2 and 4.4 (pp. 35–38, 47–49).

### R1.13 — Appreciated material, anti-JIT directions and typos

**Comment:**

> • p 6: the following is an interesting interpretation/observation: being a smart LP is akin to be a trader, not an LP! Good!
>
> Their work, along with others, suggests that liquidity provision in Uniswap v3 is an active trading strategy akin to market-making in traditional markets - requiring optimization and sometimes rapid response to market changes. This blurs the line between LPs and traders: the most successful LPs behave like informed agents, adjusting positions to manage inventory and risks.
>
> • Beginning of p 7: good summary of the literature.
>
> • The description of arbitrageurs appears to be good, ok!
>
> • I liked the conceptual definition of noise trader in 3.4.4: “ignore the CEX price, mt, and thus have no valuation discipline”, i.e., they trade randomly.
>
> • In the conclusion, I liked the call for “anti-JIT features (e.g., time-weighted fee attribution, liquidity “stickiness” requirements, or penalties for ultra-short-lived liquidity)”. It is envisioning a touch of regulation in a deregulated system, where jiters (may) eat all the gains...
>
> Typos and misc
>
> • beginnng of p2 : in[35], missing space;
>
> • p 34: it can [use?] time liquidity to capture, missing word?

**Response:** We appreciate these comments and have retained the interpretation of active liquidity provision as a form of market making, together with the literature and agent explanations the reviewer found useful. We also retain the distinction between noise traders and traders who compare valuations across venues. Using an external price to convert the units of a noise order does not turn that trader into a valuation-based router.

The anti-JIT ideas remain in the discussion as directions for future work. Requiring liquidity to remain in the pool, weighting fee attribution by time, or penalizing very short-lived positions may change the incentives, but we have not tested these remedies and do not present them as established solutions. The missing citation space and the sentence about timing liquidity provision have also been corrected.

**Location:** Section 2, “Literature Review” (pp. 4–8); Section 3.4, “Agents” (pp. 17–25); Section 1, “Introduction” (pp. 1–4); anti-JIT research directions in Section 5, “Conclusions” (p. 50).

## Responses to Reviewer 2

### R2.1 — A low static baseline does not establish adaptivity's value

**Comment:**

> However, even the novel results are not yet firmly established. For example, the fee-income result may be an artifact of the starting point and of inelastic demand: if raising fees raises net fee income, the natural reading is that the initial fee is simply too low. The result therefore appears specific to one fee configuration and may not extend to other starting points.

**Response:** We agree. Showing that a dynamic fee outperforms a constant fee of 1 bp does not tell us whether changing the fee over time is useful, or whether the pool simply needs a higher fee. We have therefore added constant fees of 1, 5, 10, 15, 30 and 100 bps, alongside the dynamic rules and their matched constant controls.

The controls are chosen in a separate calibration sample, using seeds 21001–21002, and kept fixed before evaluation on ten disjoint paired seeds (22001–22010; 240 evaluation runs across Model 0 and Model 1). For the price-gap rule in Model 1, the frozen matched constant is `4.5182` bps (`22.3937` bps in Model 0). It matches the rule's average fee in calibration, not necessarily its average in the later evaluation runs (where Model 1 price-gap averages `4.43` bps, slightly *below* the frozen control). This avoids choosing a favourable constant after seeing the test results, while not isolating timing at exactly equal realized mean fees.

The expanded comparison changes the interpretation. In Model 1, mean ordinary-LP hedged profit is `−41.77 ± 17.12` at 1 bp and `+127.73 ± 10.87` at 5 bps, while smart DEX execution share falls from `30.12%` to `12.70%`. Higher constant fees can therefore restore provider profitability while more than halving participation by smart traders. We do not regard that profit increase alone as a satisfactory economic outcome. The price-gap rule earns `+133.81 ± 16.34`, compared with `+109.74 ± 11.33` for its frozen `4.52` bps control, giving a paired gain of `+24.08 ± 20.07` (MCSE `6.35`, positive in `9/10` seeds). It also attracts more than twice the share of smart traders' executions: `28.25%` compared with `13.68%` (`+14.57 ± 1.18` pp, `10/10` seeds), and Pareto-dominates static 5 bps (`+127.73`, `12.70%` share) as well. This share counts smart trades executed on the pool out of those executed on either venue; it is not a share of total-market volume. In Model 0, price-gap (`+584.76 ± 34.31`, `19.90%` share) beats its matched constant (`+445.76 ± 19.20`, `8.38%` share) by `+138.99 ± 36.02` (MCSE `11.39`, `10/10` positive) and Pareto-dominates static 30 bps (`+569.98`, `7.16%`).

At the other extreme, the calibration-selected 100 bps fee earns the largest profit (`+2933.92` in Model 1, `+1620.20` in Model 0) but attracts only `0.96%` of smart executions in Model 1 and `3.16%` in Model 0. Its position at the edge of the grid also prevents us from identifying a global optimum. We therefore judge the policies by profit and participation together, rather than treating the highest provider profit as sufficient evidence of the best policy.

**Location:** Section 4.3.1, “Static fee grid and mean-matched dynamic comparison” (pp. 39–42); Table 5 (p. 40) and Figure 5 (p. 41).

### R2.2 — Captive noise demand and fee sensitivity

**Comment:**

> Moreover, the demand side is fee-inelastic by construction for a large share of flow. Noise traders never observe the CEX price and never route; their only attenuation channel is slippage, which, if I understood correctly, does not respond to the fee. If so, roughly half of taker flow mechanically supports the "higher fees => higher fee income" result.

**Response:** This is an important limitation of the baseline. Noise traders do not compare venues and their arrival rate does not respond directly to the fee. Their slippage limit can prevent execution, but it is not a model of willingness to trade at a higher price. The baseline can therefore make large fees look attractive by keeping uninformed demand in the pool.

We have examined this dependence in two steps across ten paired evaluation seeds. First, a 420-cell experiment changes the mix of smart and noise arrivals while holding their total potential rate at `0.32` per second. Noise accounts for 25%, 50% or 75% of those arrivals (`3:1`, `1:1`, `1:3` smart:noise). In Model 1, the paired price-gap advantage over the frozen `4.52` bps control remains positive across all three mixes: `+11.55 ± 12.57` (MCSE `3.98`, `8/10` positive; `+50.30` vs `+38.75`) in the router-heavy `3:1` case, `+24.08 ± 20.07` (`6.35`, `9/10`) at `1:1`, and `+51.23 ± 27.58` (`8.72`, `10/10`) in the noise-heavy `1:3` case (and in Model 0, `+29.65 ± 15.72` [`9/10`], `+138.99 ± 36.02` [`10/10`], and `+341.27 ± 51.73` [`10/10`]). We also report who pays ordinary-LP fees. Under the baseline `1:1` mix and the constant `4.52` bps control, noise traders contribute `55%`, arbitrageurs `40%` and smart routers `5%`; under price-gap fees, the burden shifts to `46%` noise, `45%` arbitrageurs and `9%` smart routers (whereas static `100` bps extracts `91%–95%` of its fees from captive noise traders while executing only `0.7%–1.0%` of router flow). Fee income cannot therefore be attributed to noise traders in the same proportion under every policy.

Second, a 70-cell experiment makes noise arrivals respond directly to the fee using `0.16 × exp[−κ(f_bps − 1)]` per second. The three choices—`κ = 0`, `ln(2)/9` and `ln(10)/9`—represent no response, a fall to half the reference intensity at 10 bps, and a fall to one tenth. The reference is the intensity at 1 bp. These are deliberately specified sensitivity cases, not elasticities estimated from market data.

The resulting decline in absolute profit is substantial. Under price-gap fees, ordinary-LP hedged profit contracts by `68.2%`, from `133.81 ± 16.34` to `87.02 ± 10.77` and `42.59 ± 5.47` (as fee revenue falls `259.8 → 164.1` while flow LVR barely moves `126.0 → 121.6`). Under the constant `4.52` bps control, hedged profit drops by `78.1%`, from `109.74 ± 11.33` to `76.44 ± 10.70` and `24.01 ± 8.96`, as post-burn-in noise arrivals fall from `7,965` to `6,089` and `3,251` (versus `7,965`, `6,428` and `4,521` under price-gap fees). The paired price-gap advantage remains positive across all three sensitivity levels with a non-monotonic rebound at strong sensitivity—`+24.08 ± 20.07` (MCSE `6.35`, `9/10` positive), `+10.57 ± 15.05` (MCSE `4.76`, `7/10`), and `+18.58 ± 5.62` (MCSE `1.78`, `10/10` positive)—because the constant `4.52` bps fee deters far more calm-block noise arrivals than the low calm-block fee of the price-gap rule. Smart DEX execution share stays close to `28.3%–28.5%` under price-gap fees and `13.3%–13.7%` under the constant control across these cases. This stable conditional share does not mean that total activity is preserved: fewer noise traders arrive as fees discourage participation. We have not searched for the best constant fee under elastic demand or combined this experiment with JIT entry.

**Location:** Section 3.4.4, “Noise Trader” (pp. 24–25); Section 4.3.2, “Demand-mix sensitivity, fee incidence by payer, and fee-elastic noise flow” (pp. 42–44); Table 6 (p. 43) and Figure 6 (p. 44).

### R2.3 — Leakage and whether it approaches 100%

**Comment:**

> Also, result 3 points to a form of leakage, not a genuine trade-off (let alone an endogenous one): a higher fee raises gross fee income, but part of it leaks through routing to the CEX, and through JIT. Framed this way, the natural quantitative question is: are there reasonable parameter values under which leakage from routing and JIT reaches or approaches 100%, so that dynamic fees deliver no protection to standing LPs? This is the kind of question the ABM is well suited to answer.

**Response:** We agree that “leakage” is a clearer way to describe the concern. Higher gross fees are of limited help to standing providers if traders leave or if other liquidity providers capture much of the income. We have replaced the general trade-off claim with a quantitative comparison of the benefit that remains when JIT entry is enabled.

The JIT experiment compares otherwise matched runs with the searcher disabled and enabled. It has sixty cells: ten paired evaluation seeds (`22001–22010`) and three policies—price-gap, the frozen `4.52` bps constant control and static `100` bps—in Model 1 at the baseline demand mix.

JIT entry reduces ordinary-LP hedged profit by `47.56 ± 12.79` (MCSE `4.04`) under price-gap fees (`+133.81 → +86.26`), `23.88 ± 5.19` (MCSE `1.64`) under the constant `4.52` bps control (`+109.74 → +85.86`), and `1,522.50 ± 122.59` under static `100` bps (`+2,933.92 → +1,411.42`). The searcher's shares of total pool fee revenue are `6.8%`, `6.7%` and `47.3%`, respectively. These fee shares are not the same as the fraction of the dynamic rule's *incremental* advantage that disappears.

Directly answering the reviewer's question, under the Feller-satisfying volatility specification JIT leakage **does** approach 100% of the ordinary-LP monetary PnL premium over the constant control. Comparing price-gap with the frozen `4.52` bps constant in each environment, the mean ordinary-LP monetary advantage falls from `G_off = +24.08 ± 20.07` (MCSE `6.35`, `9/10` positive) without JIT to `G_on = +0.40 ± 13.70` (MCSE `4.33`, `6/10` positive) with JIT—a paired erosion of `E = G_off − G_on = +23.68 ± 9.22` (MCSE `2.92`, positive in all `10/10` seeds), or **`98.34%`** descriptive erosion (`mean(E)/mean(G_off)`). In pure monetary hedged-PnL terms relative to the constant control, JIT entry therefore renders the ordinary-LP premium statistically indistinguishable from zero.

Participation, however, separates the two outcomes sharply. Smart DEX share under price-gap fees changes only from `28.25%` without JIT to `27.83%` with it, compared with `13.68%` to `13.14%` under the constant control (and `0.96%` to `0.13%` under static `100` bps). Thus, complete erosion of the *incremental monetary PnL advantage* over the constant control is neither zero absolute standing-LP profit (`+86.26` remains positive) nor loss of the participation edge: with JIT active, the price-gap rule achieves virtually the same ordinary-LP profit as its constant control (`+86.26` vs `+85.86`) while preserving more than twice the smart-router execution share. This sharpens the protocol-design conclusion that dynamic taker fees alone cannot protect standing LPs' incremental monetary surplus from atomic JIT extraction, motivating complementary anti-JIT primitives. We note that this experiment quantifies JIT leakage directly and does not separately isolate routing leakage.

**Location:** Section 4.3.3, “Paired JIT counterfactuals, LP composition, and CEX price impact” (pp. 44–46); Table 7 and the JIT-entry discussion (p. 44); Section 5, “Conclusions” (p. 50).

### R2.4 — Quantify effects and justify moving pieces

**Comment:**

> The model is very rich -- also long and difficult for a reader to digest -- and yields the three results above. Result 1 is already established in the literature, as the paper itself acknowledges. Result 2 is also largely known, with the possible exception of the decomposition into higher fee income versus lower realized LVR. Result 3 is, to my knowledge, novel and interesting.
>
> My main recommendation is therefore to focus on the novel results, make sure they are well established, and derive additional ones in the same direction. Also, in my view the comparative advantage of an ABM is to QUANTIFY effects, not to establish the possibility of mechanisms -- possibility results are better delivered by analytical models. In pushing the analysis of the existing novel results further, the authors should focus on quantifying the relevant effects under different parameter values. The model should then be tailored to those results: at present it has many moving pieces that do not seem to do anything (see below).

**Response:** We have used this recommendation to reorganize the revised analysis around comparisons with a clear economic question. The static-fee experiment asks whether the starting fee was too low. The demand experiments ask how much profit depends on uninformed trading. The JIT experiment measures how much of the relative benefit standing providers retain. The composition and external-impact experiments check whether two modelling choices materially affect that comparison.

These exercises give magnitudes rather than just examples of possible mechanisms. They show, for instance, that changing LP composition affects aggregate profits substantially, whereas removing external impact changes the relative fee-policy advantage only slightly in the tested setting. The price-gap diagnostics help interpret the behaviour of the rule, but are not a separate causal decomposition.

We have also narrowed the conclusions to match the experiments. Ten paired evaluation seeds per setting (726 unique trajectories across all revision experiments) allow us to report both sample dispersion and paired Monte Carlo standard errors (MCSE), while still not claiming broad parameter robustness, equilibrium, empirically calibrated demand, or the necessity of every model component. The aim is a more focused quantitative argument, not to treat the model's complexity as evidence in itself.

**Location:** Section 4.3, “Mechanism decomposition: fee levels, demand elasticity, and market structure” (pp. 39–46), and Section 4.1, “Microstructure diagnostics and opening price-gap validation” (pp. 30–35).

### R2.5 — Oracle information versus re-pegging

**Comment:**

> 1. The toxicity-based controller is quite strange given the model's informational assumptions. In the model, the on-chain snapshot contains the off-chain price m_t, so the natural mechanism is to re-peg the pool price to m_t (or quote spreads around it), which eliminates the accumulated-gap component of LVR, leaving only within-block innovation. The toxicity controller instead uses the oracle to widen fees around a stale price rather than to fix the price. The authors should either restrict controllers to on-chain observables or explicitly benchmark against the re-pegging mechanism that their informational assumptions permit.

**Response:** We agree with the underlying point: showing that external information helps a fee rule does not show that changing fees is the best use of that information. We now distinguish the rules explicitly. The DEX-volatility rule uses pool prices only, while the external-volatility and price-gap rules require an external reference and are presented as oracle-assisted benchmarks.

Our comparison keeps the concentrated-liquidity curve and position accounting fixed and changes the fee rule. Re-pegging or quoting around an oracle price would change the trading mechanism itself. It would require specifying how existing inventories and positions are treated, who bears the associated transfers, and what costs are incurred. This is a meaningful alternative, but it is outside the comparison implemented here.

We have added this scope discussion to the paper and explicitly acknowledge that we have not implemented or tested the requested re-pegging benchmark. Our results therefore cannot establish superiority over that alternative or claim that fee adaptation is the best use of an oracle.

**Location:** Architectural-scope paragraph in Section 3.1, “Uniswap v3 Market Mechanism” (p. 11), and oracle-information discussion in Section 3.5, “Dynamic Fee Schedules” (pp. 25–26).

### R2.6 — Heston, Feller condition and numerical limitations

**Comment:**

> 2. The Heston specification appears in the abstract as a central ingredient, but its role in the results is never discussed and appears narrow. Its goal is to generate time-varying volatility, without which the two volatility-based controllers would converge to a constant fee. But the chosen parameters undermine this: with kappa = 1, theta = 1e-8, sigma_v = 1e-3 (Table 1), the Feller condition 2*kappa*theta >= sigma_v^2 is violated by two orders of magnitude (2e-8 versus 1e-6), so the variance process sits at the zero boundary with intermittent excursions. It is not clear how the simulation handles this. In any case, it seems to me that a simpler two-state volatility regime process would serve the same purpose.

**Response:** We thank the reviewer for catching the Feller violation in the original parameter vector (`κ = 1`, `θ = 10⁻⁸`, `σ_v = 10⁻³`, where `2κθ/σ_v² = 0.02`, violating Feller by a factor of 50). Rather than defending a Feller-violating boundary regime, we re-parameterized the Heston process to satisfy the Feller condition strictly and re-ran the entire controlled ten-seed revision campaign (`726` unique trajectories across all experiment families, plus updated paired microstructure diagnostics) under the new Feller-satisfying specification.

Specifically, for all controlled revision experiments we adopt a data-informed, Feller-satisfying parameterization anchored to Binance Spot ETH/USDT 1-second candles over 2023 (`31,527,229` observations; Jan–Sep training, Oct–Dec holdout; 5-second log-returns aggregated into non-overlapping 300-second variance windows): `θ = 5.7348 × 10⁻⁹ s⁻¹` (`√θ ≈ 42.5%` annualized on a 24/7 calendar), `κ = 8.8600 × 10⁻⁴ s⁻¹` (conditional-variance half-life ≈ `782` s or `13.0` min), `σ_v = 3.0394 × 10⁻⁶ s⁻¹`, `v_0 = θ`, `μ = 0`, and `ρ = 0`. This yields an exact Feller ratio of **`2κθ/σ_v² = 1.10 > 1`**, so the continuous CIR variance boundary at zero is strictly inaccessible. Paths are integrated with Andersen's Quadratic-Exponential martingale-corrected scheme (`QE-M`) at `128` diffusion substeps per second (`Δt = 1/128` s), validated on six conditional-moment and martingale checks over `32,768` paths. These substeps refine only the exogenous diffusion and do not add trading opportunities or agent actions.

We are equally transparent about the substantive modeling trade-off imposed by Feller. On the same 2023 ETH/USDT data, unconstrained variance moments yield `2κθ/σ_v² ≈ 0.095 < 1` (`σ_v ≈ 1.04 × 10⁻⁵`). Enforcing `2κθ/σ_v² = 1.10` is therefore a **deliberate modeling constraint** that guarantees a strictly positive variance process at the cost of attenuating empirical variance intermittency (relative autocovariance RMSE is `91.1%` in training and `86.6%` out of sample, even though the holdout mean variance lies within `3.5%` of `θ`), while `ρ = 0` and `μ = 0` are neutral assumptions rather than estimated parameters. We explicitly report this caveat in Section 3.2.1 rather than presenting the constrained parameters as an unconstrained empirical fit of ETH volatility dynamics. Economically, moderating variance intermittency under Feller reduces the monetary PnL gap between dynamic and constant fees (from `+56.7` in the non-Feller regime to `+24.1` token1 in Model 1) and causes JIT entry to erode that monetary gap almost completely (`98.3%`), while leaving the participation advantage (`+14.6` pp) and the signal-alignment diagnostics intact.

In addition to the 726-trajectory controlled mechanism-decomposition campaign (Section 4.3), we regenerated both the full cross-scenario summary (Section 4.2: 120 trajectories across Models 0–2 and all four fee schedules at `B = 5` s) and the Model 2 block-time sweep (Section 4.4: 280 trajectories across `B ∈ {2, 4, 5, 6, 8, 12, 16}` s, giving 360 unique supplemental runs with `B = 5` shared; all 90 overlapping cells reconcile against the main campaign to `≤ 2.0 × 10⁻¹¹` on hedged PnL, DEX share, and mean fee) under the exact same Feller-satisfying `QE-M/128` specification, so no legacy non-Feller sweeps remain anywhere in the manuscript. Finally, we have not benchmarked the economic outcomes against a simpler two-state volatility process, so Heston remains a maintained stochastic-volatility specification rather than a demonstrated necessary ingredient.

**Location:** Section 3.2.1, “Heston Volatility Model” (pp. 13–14); Table 1 (pp. 29–30); Section 4.2 (pp. 35–38), Section 4.3 (p. 39), and Section 4.4 (pp. 47–49).

### R2.7 — Necessity of external-market impact

**Comment:**

> 3. The "CEX" in this model stands for the liquidity available outside the specific DEX; modeling precisely the price impact of a trade on "all liquidity not on the DEX" seems an unnecessary complication and could be dropped (or, if it is needed for the results, the authors should explain why).

**Response:** Rather than defend this assumption only verbally, we have compared the fee policies with external price impact switched on and off. The forty-cell comparison uses ten paired evaluation seeds (`22001–22010`) and two policies, price-gap and its frozen `4.52` bps constant control. Switching impact off removes the feedback from all external-execution channels while retaining the exogenous Feller-satisfying Heston diffusion.

The paired price-gap advantage is `+24.08 ± 20.07` (MCSE `6.35`, `9/10` positive) with impact ON and `+23.95 ± 18.20` (MCSE `5.75`, `9/10` positive) with impact OFF. The paired interaction (`G_OFF − G_ON`) is `−0.12 ± 3.42` token1 (MCSE `1.08`, `7/10` positive). The paired level changes (OFF minus ON) are `−0.32 ± 3.41` for price-gap and `−0.19 ± 1.36` for the constant control. Thus, the positive advantage does not require external impact feedback in the cases tested.

We interpret this as negligible sensitivity within this design, not proof of equivalence or irrelevance of impact in every external market. We tested the baseline and zero-impact cases, not a broader grid of impact strengths, and do not claim to have calibrated all liquidity outside the pool.

**Location:** Section 4.3.3, “Paired JIT counterfactuals, LP composition, and CEX price impact” (pp. 44–46); Table 8, Panel B (p. 45), and Figure 7(b) (p. 46).

### R2.8 — Curve off-peg examples

**Comment:**

> 4. Some of the deployed protocols cited as motivation in Section 2.5 -- the Curve off-peg/ imbalance-based fees -- are specific to stable-to-stable pools, where the protocol knows what the price should be (one) and can raise fees as the price deviates from it. The model here is a volatile pair, so these examples should probably be dropped.

**Response:** We agree and have removed those examples as direct motivation. A stable-asset pool with a known parity faces a different problem from a volatile pair with a changing external price. The revised discussion no longer uses the Curve off-peg mechanism as evidence for the fee rule studied here.

**Location:** Section 2.5, “Dynamic fees in deployed AMMs” (p. 8).

### R2.9 — Concentration versus out-of-range inactivity

**Comment:**

> 5. The introduction's explanation of why concentration raises both fees and LVR is incorrect. The first paragraph attributes it to the position becoming inactive when the price exits the range. That is a different risk (the impermanent-loss/one-sided-conversion channel). The correct mechanism, which the paper's own eq. (17) makes explicit, is that concentration raises the liquidity density at the current price: any given trade consumes more of the LP's liquidity, so the LP trades more with uninformed flow (earning more fees) AND more with informed flow (suffering more LVR).

**Response:** We have corrected the introduction. With the same capital, a narrower active range places more liquidity near the current price. While the position remains in range, it participates more in trades: this can increase fee income from uninformed flow, but also increases exposure to trades against stale quotes.

Leaving the range is a different issue. The position becomes one-sided and no longer supplies active liquidity, so inactivity is not the reason that in-range concentration raises both fees and adverse-selection losses. We now keep these mechanisms separate. Their combined effect on profit still depends on how long the position stays active, competing liquidity and trading conditions; the local-density argument does not by itself rank strategies by overall profitability.

**Location:** Opening paragraph of Section 1, “Introduction” (pp. 1–2), and Section 3.3, “LVR and PnL Accounting” (pp. 15–17).

### R2.10 — Continuous theory versus discrete simulation

**Comment:**

> The simulation computes LVR correctly. However, Section 4.3 uses the formula for LVR derived in Milionis et al. under continuous arbitrage (zero interblock time), zero fees, and a geometric Brownian motion for the price -- which are not the assumptions used in the paper.

**Response:** We agree that the theoretical formula should not be used as a direct explanation of the simulated scaling. It gives a useful reference point under continuous arbitrage and zero fees, whereas our model has delayed execution, positive fees, trading thresholds and changing liquidity. The cited diffusion framework also allows stochastic volatility, so the distinction is not simply geometric Brownian motion versus Heston.

We have rewritten the discussion to explain what the block-size experiment actually changes. It holds the number of blocks fixed while increasing the seconds in each block. The physical horizon therefore changes too. Longer blocks allow more price evolution and potential arrivals, but the number of completed trades, provider activity and losses remain affected by the model's rules.

The observed patterns are consequently simulation results, not a theorem of linear scaling derived from the continuous formula. This clarification does not claim that we have run a new experiment holding the physical horizon and all other clocks fixed.

**Location:** Section 4.4, “LVR vs fees vs block size” (pp. 47–49), especially Equation (71) and the accompanying theoretical qualifications (p. 47).

### R2.11 — “Sells low and buys high” relative to which price?

**Comment:**

> "Sells low and buys high" (Section 2.1): relative to the CONTEMPORANEOUS external price, the AMM does sell low and buy high -- this is the adverse-selection reading and presumably what is meant. Relative to the ENTRY price, the AMM sells the appreciating asset and buys the depreciating one ("sells high, buys low"), and it is the delta hedge in Milionis et al. that does the opposite. The authors should clarify what they mean.

**Response:** We have made the reference price explicit. The pool sells low or buys high relative to the external price at the time of the trade: its stale quote gives the arbitrageur a better price than the current outside alternative.

This is not a comparison with the LP's entry price. Relative to entry, the pool can sell an asset that has appreciated and buy one that has depreciated. The revised wording separates that inventory description from the adverse-selection comparison intended in this passage.

**Location:** Section 2.1, “Analytical and Theoretical Approaches” (pp. 4–5), and the external-price benchmark explanation in Section 3.3, “LVR and PnL Accounting” (p. 15).

### R2.12 — Definition of an intent

**Comment:**

> "Intent" (p. 11) is used repeatedly but never defined.

**Response:** We now define an intent when it first appears: it is a proposed action waiting to be executed, such as a pool swap or a liquidity instruction. It is not a completed transaction.

This distinction also clarifies the timeline. DEX orders wait for block-boundary replay and may fail the execution conditions then. Smart orders sent to the external market execute during arrival processing instead. We therefore distinguish a potential arrival, a queued intent and a completed trade rather than using the terms interchangeably.

**Location:** Section 3.1.5, “Agent Roadmap, Intents, and Mempool Execution” (pp. 12–13), with the definition of an intent on p. 12.

### R2.13 — Arrival notation, Poisson targets and LP timing

**Comment:**

> lambda_e (p. 11) is never defined. Moreover, the arrival-rate notation is inconsistent: Section 3.1.5 refers to per-block targets "controllable through lambda_e," Section 3.4.4 parameterizes arrivals as per-micro-step Bernoulli probabilities p_e, and Table 1 lists Poisson intensities lambda_smart, lambda_noise. One notation should be used throughout.

**Response:** We have rewritten this passage around the quantities the code actually draws. For traders, λ_e is the potential arrival rate of class e per second. Each one-second step draws a Poisson count, so more than one trader can arrive. At a fixed rate, a block lasting B seconds has an expected count of Bλ_e. The process is not a sequence of Bernoulli decisions allowing at most one arrival per second.

Liquidity-provider actions are scheduled differently. Mint and passive-burn targets are Poisson counts drawn once per block. Those targets are then assigned to eligible providers or positions. An LP can be selected more than once for minting, while passive burns cannot exceed the available eligible positions. Active risk-management burns and recentering follow their own state-dependent rules.

Finally, the review clock determines when a provider may reconsider a position; it is not the number of actions actually completed. Block-boundary checks, cooldowns and eligibility can all delay action. The revised text and parameter table separate these clocks and units so that per-second rates, per-block targets and realized actions are no longer confused. Legacy per-block inputs specify the block means directly.

**Location:** “Micro-step arrival counts and block-level LP targets” paragraph in Section 3.4.4 (p. 25); “Review clocks and cooldowns” paragraph in Section 3.4.2 (p. 22); execution timeline in Section 3.1.5 (pp. 12–13); Table 1 (pp. 29–30).

### R2.14 — Early smart-router definition

**Comment:**

> The "smart router" appears in the abstract and introduction but is defined only on page 20.

**Response:** We now introduce the smart router in the introduction, before its detailed model specification. It compares the pool quote, including fees and price impact, with the external alternative and sends the whole order to the better venue; it does not split the order across venues.

We also explain the participation measure where it is used. Smart DEX share is the fraction of executed smart orders sent to the pool, not its share of all trading volume. This lets the reader understand the profit–participation comparison without waiting for the later agent section.

**Location:** Smart-router definition in Section 1, “Introduction” (p. 3); roadmap in Section 3.1.5 (p. 12); Section 3.4.3, “Smart router” (pp. 23–24); participation definitions and comparison captions in Section 4.3.1, Table 5 and Figure 5 (pp. 39–41).

### R2.15 — Tick base

**Comment:**

> In eq. (1), gamma = 1.0001 is stated but its meaning is not: it is Uniswap v3's tick base (adjacent ticks differ by one basis point). Worth one sentence.

**Response:** We have added a sentence explaining that γ is the base of the pool's price grid. At tick i, the price is γ^i in token1 per token0. Moving up one tick multiplies the price by 1.0001, a relative increase of one basis point.

We distinguish this from tick spacing, which determines which grid points can be used as position boundaries. The square-root-price representation uses the square root of γ. These are related conventions, but they are not the same parameter.

**Location:** Section 3.1.1, “Discrete price grid, ticks, and square-root price” (p. 9), immediately after Equation (1).

We thank the reviewers again for helping us make both the exposition and the interpretation more precise. The revised paper aims to show not just that these mechanisms can occur, but how large their effects are in the comparisons performed, and where the evidence stops.
