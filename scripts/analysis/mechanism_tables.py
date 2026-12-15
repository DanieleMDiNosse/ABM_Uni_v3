"""Build the mechanism-decomposition tables of the paper (Section 4.3) straight from result CSVs.

Scientific claim: every number printed in Tables "static grid", "demand", "JIT" and
"composition / impact" of ``paper/ABM_paper.tex`` is read from the committed analysis
outputs under ``abm_results/scenarios/`` and nothing is typed by hand.

Units: all ``*_y`` quantities are token-1 totals over the post-burn-in window
[3000, 13000) (10,000 blocks); ``mean_fee`` is a fraction (x1e4 -> bps). Seed statistics are
sample moments (ddof = 1) over N = 3 paired seeds per cell.

Outputs (written under ``paper/tables/``):
  * ``mechanism_*.tex``  -- ``tabular`` bodies ``\\input`` by the manuscript;
  * ``mechanism_*.csv``  -- the same numbers in machine-readable form.

CLI: ``python -m scripts.analysis.mechanism_tables``
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCEN = ROOT / "abm_results" / "scenarios"
OUT = ROOT / "paper" / "tables"

A05 = SCEN / "jedc_revision_A05_benchmarks" / "long_13000_3000_parallel8_v1"
A06 = SCEN / "jedc_revision_A06_demand_mix" / "long_13000_3000_parallel8_v1"
A06B = SCEN / "jedc_revision_A06b_elastic" / "analysis_long_13000_3000_v1"
A07 = SCEN / "jedc_revision_A07_jit" / "long_13000_3000_v1"
A08 = SCEN / "jedc_revision_A08_lp_composition" / "analysis_long_13000_3000_v1"
A09 = SCEN / "jedc_revision_A09_impact" / "analysis_long_13000_3000_v1"

N_SEEDS = 3


# --------------------------------------------------------------------------- formatting
def pm(mean: float, sd: Optional[float] = None, dec: int = 1, sign: bool = True) -> str:
    """LaTeX ``mean +/- sd`` (sd omitted if None); explicit sign for mean if ``sign``."""
    m = f"{mean:+.{dec}f}" if sign else f"{mean:.{dec}f}"
    if sd is None:
        return rf"\({m}\)"
    return rf"\({m}\pm {sd:.{dec}f}\)"


def _require(df: pd.DataFrame, what: str) -> pd.DataFrame:
    if df.empty:
        raise ValueError(f"mechanism_tables: empty selection for {what}")
    return df


def _one(df: pd.DataFrame, what: str) -> pd.Series:
    _require(df, what)
    if len(df) != 1:
        raise ValueError(f"mechanism_tables: expected one row for {what}, got {len(df)}")
    return df.iloc[0]


# --------------------------------------------------------------------------- A05
A05_ROWS: List[Tuple[str, str]] = [
    ("static_1bps", "Static $1$~bp"),
    ("static_5bps", "Static $5$~bps"),
    ("static_10bps", "Static $10$~bps"),
    ("static_15bps", "Static $15$~bps"),
    ("static_30bps", "Static $30$~bps"),
    ("static_100bps", "Static $100$~bps"),
    ("volatility_dex", "DEX volatility (on-chain)"),
    ("matched_volatility_dex", "Matched constant (DEX vol.)"),
    ("volatility_cex", "CEX volatility (oracle)"),
    ("matched_volatility_cex", "Matched constant (CEX vol.)"),
    ("toxicity", "Price-gap (oracle)"),
    ("matched_toxicity", "Matched constant (price-gap)"),
]


def a05_records() -> pd.DataFrame:
    s = pd.read_csv(A05 / "summary.csv")
    s = s[s["split"] == "evaluation"]
    _require(s, "A05 evaluation split")
    assert (s["n"] == N_SEEDS).all(), "A05 evaluation cells must have N=3 seeds"
    rows = []
    for model in ("Model0", "Model1"):
        for pol, label in A05_ROWS:
            def get(cohort: str, metric: str) -> pd.Series:
                return _one(s[(s.model == model) & (s.policy == pol) & (s.cohort == cohort)
                              & (s.metric == metric)], f"A05 {model}/{pol}/{cohort}/{metric}")
            ordn = lambda m: get("ordinary", m)
            rows.append(dict(
                model=model, policy=pol, label=label,
                fee_bps=1e4 * ordn("mean_fee")["mean"], dex_share_pct=100 * ordn("smart_dex_share")["mean"],
                fee=ordn("fee_flow_y")["mean"], fee_sd=ordn("fee_flow_y")["SD"],
                lvr=ordn("lvr_flow_residual_y")["mean"], lvr_sd=ordn("lvr_flow_residual_y")["SD"],
                H=ordn("H_y")["mean"], H_sd=ordn("H_y")["SD"],
                H_passive=get("passive", "H_y")["mean"], H_passive_sd=get("passive", "H_y")["SD"],
                H_active=get("active", "H_y")["mean"], H_active_sd=get("active", "H_y")["SD"],
            ))
    return pd.DataFrame(rows)


def a05_paired() -> pd.DataFrame:
    p = pd.read_csv(A05 / "paired.csv")
    p = p[(p.metric == "H_y") & (p.reference.str.startswith("matched_"))]
    return p[["model", "cohort", "dynamic", "reference", "mean_difference", "SD_difference"]]


def a05_tex(df: pd.DataFrame) -> str:
    lines = [
        r"\begin{tabular}{lccccccc}", r"\toprule",
        r"\textbf{Fee schedule} & \textbf{\shortstack{Avg.\\fee (bps)}} & \textbf{\shortstack{DEX\\share (\%)}} "
        r"& \textbf{$\Delta\mathrm{Fee}^{\mathrm{ord}}$} & \textbf{\shortstack{Flow LVR\\$Y^{\mathrm{ord}}$}} "
        r"& \textbf{\shortstack{Hedged PnL\\$\Delta H^{\mathrm{ord}}$}} & \textbf{\shortstack{Passive\\$\Delta H$}} "
        r"& \textbf{\shortstack{Active\\$\Delta H$}} \\", r"\midrule",
    ]
    for model, title in (("Model0", r"Panel A: Model~0 (passive standing LPs only)"),
                         ("Model1", r"Panel B: Model~1 (passive and concentrated active standing LPs)")):
        lines.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{title}}}}} \\")
        for _, r in df[df.model == model].iterrows():
            act = pm(r.H_active, None, 1) if model == "Model1" else "--"
            lines.append(
                f"{r.label} & {r.fee_bps:.2f} & {r.dex_share_pct:.1f} & {r.fee:.1f} & {r.lvr:.1f} "
                f"& {pm(r.H, r.H_sd, 1)} & {pm(r.H_passive, None, 1)} & {act} \\\\")
        if model == "Model0":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- A06 (demand mix)
A06_POLICIES: List[Tuple[str, str]] = [
    ("matched_toxicity", "Constant $5.6$~bps"),
    ("toxicity", "Price-gap"),
    ("volatility_dex", "DEX volatility"),
    ("volatility_cex", "CEX volatility"),
    ("static_100bps", "Static $100$~bps"),
]
A06_MIX = {0.25: r"$3\!:\!1$ (router-heavy)", 0.5: r"$1\!:\!1$ (baseline)", 0.75: r"$1\!:\!3$ (noise-heavy)"}
# NB: ``q`` in the A06 design is the *noise* share of total taker arrivals (lambda_noise / 0.32), so
# q = 0.25 <=> lambda_smart : lambda_noise = 3 : 1.


def a06_records() -> pd.DataFrame:
    s = pd.read_csv(A06 / "summary.csv")
    t = pd.read_csv(A06 / "taker_flows.csv")
    t = t[t.estimator == "analysis_window"]
    pay = t.groupby(["model", "q", "policy", "taker"]).fee_flow_y.mean().unstack("taker")
    rows = []
    for q in sorted(A06_MIX):
        for pol, label in A06_POLICIES:
            def get(metric: str, cohort: str = "ordinary") -> pd.Series:
                return _one(s[(s.model == "Model1") & (s.q == q) & (s.policy == pol) & (s.cohort == cohort)
                              & (s.metric == metric)], f"A06 {q}/{pol}/{metric}")
            tot = pay.loc[("Model1", q, pol)].sum()
            share = 100 * pay.loc[("Model1", q, pol)] / tot
            rows.append(dict(
                noise_share=q, policy=pol, label=label, fee_bps=1e4 * get("mean_fee")["mean"],
                dex_share_pct=100 * get("smart_dex_share")["mean"],
                fee=get("fee_flow_y")["mean"], lvr=get("lvr_flow_residual_y")["mean"],
                H=get("H_y")["mean"], H_sd=get("H_y")["SD"],
                pay_noise=share["noise"], pay_arb=share["arb"], pay_smart=share["smart"]))
    return pd.DataFrame(rows)


def a06_paired() -> pd.DataFrame:
    p = pd.read_csv(A06 / "paired_policy.csv")
    p = p[(p.model == "Model1") & (p.cohort == "ordinary") & (p.metric == "H_y")
          & (p.reference.str.startswith("matched_"))]
    return p[["q", "dynamic", "reference", "mean_difference", "SD_difference"]]


# --------------------------------------------------------------------------- A06b (elastic noise)
A06B_POLICIES = [("static_1bps", "Static $1$~bp (reference)"), ("matched_toxicity", "Constant $5.6$~bps"),
                 ("toxicity", "Price-gap")]
A06B_SENS = [("zero", r"Inelastic"), ("half_at_10bps", r"Half participation at $10$~bps"),
             ("tenth_at_10bps", r"One-tenth participation at $10$~bps")]


def a06b_records() -> pd.DataFrame:
    lv = pd.read_csv(A06B / "ordinary_levels.csv")
    py = pd.read_csv(A06B / "ordinary_fees_by_payer.csv")
    rows = []
    for sens, slabel in A06B_SENS:
        for pol, plabel in A06B_POLICIES:
            sel = lv[(lv.policy == pol) & (lv.sensitivity == sens)]
            if sel.empty and pol == "static_1bps":
                # static 1 bp is the committed-fee reference: participation is unaffected by the elasticity,
                # so the inelastic cell is the only one simulated (and the one reported for every sensitivity).
                sel = lv[(lv.policy == pol) & (lv.sensitivity == "zero")]
                sens_src = "zero"
            else:
                sens_src = sens
            r = _one(sel, f"A06b {pol}/{sens}")
            pr = py[(py.policy == pol) & (py.sensitivity == sens_src)].set_index("taker")["mean"]
            tot = pr.sum()
            rows.append(dict(
                sensitivity=sens, sens_label=slabel, policy=pol, label=plabel,
                fee_bps=1e4 * r.mean_fee_mean, noise_rate=r.mean_applied_noise_rate,
                noise_participation_pct=100 * r.mean_applied_noise_rate / 0.16,
                dex_share_pct=100 * r.smart_dex_share_mean, fee=r.fee_flow_y_mean,
                lvr=r.lvr_flow_residual_y_mean, H=r.H_y_mean, H_sd=r.H_y_SD,
                pay_noise=100 * pr["noise"] / tot, pay_arb=100 * pr["arb"] / tot,
                pay_smart=100 * pr["smart"] / tot, simulated_cell=(sens_src == sens)))
    return pd.DataFrame(rows)


def a06b_gap() -> pd.DataFrame:
    c = pd.read_csv(A06B / "paired_contrasts.csv")
    c = c[(c.cohort == "ordinary") & (c.metric == "H_y") & (c.reference_policy == "matched_toxicity")]
    return c[["sensitivity", "G_mean", "G_SD"]].rename(columns={"G_mean": "gap_mean", "G_SD": "gap_sd"})


def a06_tex(a: pd.DataFrame, b: pd.DataFrame) -> str:
    head = (r"\textbf{Setting} & \textbf{Fee schedule} & \textbf{\shortstack{Avg.\\fee (bps)}} & "
            r"\textbf{\shortstack{DEX\\share (\%)}} & \textbf{$\Delta\mathrm{Fee}^{\mathrm{ord}}$} & "
            r"\textbf{\shortstack{Flow LVR\\$Y^{\mathrm{ord}}$}} & \textbf{\shortstack{Hedged PnL\\$\Delta H^{\mathrm{ord}}$}} & "
            r"\textbf{\shortstack{Fees paid by\\noise / arb / router (\%)}} \\")
    lines = [r"\begin{tabular}{llccccrc}", r"\toprule", head, r"\midrule",
             r"\multicolumn{8}{l}{\textit{Panel A: arrival mix $\lambda_{\mathrm{smart}}\!:\!\lambda_{\mathrm{noise}}$ "
             r"(inelastic noise flow, total intensity $0.32\text{ s}^{-1}$)}} \\"]
    for q in sorted(A06_MIX):
        sub = a[a.noise_share == q]
        for i, (_, r) in enumerate(sub.iterrows()):
            setting = A06_MIX[q] if i == 0 else ""
            lines.append(f"{setting} & {r.label} & {r.fee_bps:.2f} & {r.dex_share_pct:.1f} & {r.fee:.1f} & {r.lvr:.1f} "
                         f"& {pm(r.H, r.H_sd, 1)} & {r.pay_noise:.0f} / {r.pay_arb:.0f} / {r.pay_smart:.0f} \\\\")
        if q != max(A06_MIX):
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\midrule",
              r"\multicolumn{8}{l}{\textit{Panel B: fee-elastic noise participation (baseline $1\!:\!1$ mix; "
              r"participation $=2^{-(f-1\,\mathrm{bp})/9\,\mathrm{bp}}$ or $10^{-(f-1\,\mathrm{bp})/9\,\mathrm{bp}}$)}} \\"]
    for sens, slabel in A06B_SENS:
        sub = b[b.sensitivity == sens]
        for i, (_, r) in enumerate(sub.iterrows()):
            setting = slabel if i == 0 else ""
            dag = "" if r.simulated_cell else r"$^{\dagger}$"
            lines.append(f"{setting} & {r.label}{dag} & {r.fee_bps:.2f} & {r.dex_share_pct:.1f} & {r.fee:.1f} & {r.lvr:.1f} "
                         f"& {pm(r.H, r.H_sd, 1)} & {r.pay_noise:.0f} / {r.pay_arb:.0f} / {r.pay_smart:.0f} \\\\")
        if sens != A06B_SENS[-1][0]:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- A07 (JIT)
A07_POLICIES = [("matched_toxicity", "Constant $5.6$~bps"), ("toxicity", "Price-gap"),
                ("static_100bps", "Static $100$~bps")]


def a07_records() -> pd.DataFrame:
    s = pd.read_csv(A07 / "summary.csv")
    s = s[s.estimator == "analysis_window"]
    pj = pd.read_csv(A07 / "paired_jit.csv")
    pj = pj[(pj.estimator == "analysis_window") & (pj.metric == "H_y")]
    rows = []
    for pol, label in A07_POLICIES:
        def lvl(cohort: str, jit: str, metric: str) -> pd.Series:
            return _one(s[(s.policy == pol) & (s.cohort == cohort) & (s.jit == jit) & (s.metric == metric)],
                        f"A07 {pol}/{cohort}/{jit}/{metric}")
        def eff(cohort: str) -> pd.Series:
            return _one(pj[(pj.policy == pol) & (pj.cohort == cohort)], f"A07 effect {pol}/{cohort}")
        rows.append(dict(
            policy=pol, label=label, fee_bps=1e4 * lvl("ordinary", "off", "mean_fee")["mean"],
            H_off=lvl("ordinary", "off", "H_y")["mean"], H_on=lvl("ordinary", "on", "H_y")["mean"],
            eff=eff("ordinary")["mean_difference"], eff_sd=eff("ordinary")["SD_difference"],
            eff_passive=eff("passive")["mean_difference"], eff_active=eff("active")["mean_difference"],
            jiter_H=lvl("jit", "on", "H_y")["mean"], jiter_H_sd=lvl("jit", "on", "H_y")["SD"],
            jiter_fee_share=100 * lvl("jit", "on", "fee_share_total_event_flow")["mean"],
            dex_share_off=100 * lvl("ordinary", "off", "smart_dex_share")["mean"],
            dex_share_on=100 * lvl("ordinary", "on", "smart_dex_share")["mean"]))
    return pd.DataFrame(rows)


def a07_tex(df: pd.DataFrame) -> str:
    lines = [
        r"\begin{tabular}{lcccccc}", r"\toprule",
        r"\textbf{Fee schedule} & \textbf{\shortstack{$\Delta H^{\mathrm{ord}}$\\JIT off}} & "
        r"\textbf{\shortstack{$\Delta H^{\mathrm{ord}}$\\JIT on}} & \textbf{\shortstack{Paired JIT effect\\on $\Delta H^{\mathrm{ord}}$}} & "
        r"\textbf{\shortstack{Effect on\\passive / active}} & \textbf{\shortstack{Jiter\\$\Delta H$}} & "
        r"\textbf{\shortstack{Jiter share of\\event fees (\%)}} \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(f"{r.label} & {pm(r.H_off, None, 1)} & {pm(r.H_on, None, 1)} & {pm(r.eff, r.eff_sd, 1)} & "
                     f"{r.eff_passive:+.1f} / {r.eff_active:+.1f} & {pm(r.jiter_H, r.jiter_H_sd, 1)} & {r.jiter_fee_share:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- A08 / A09
def _gap(contrasts: pd.DataFrame, setting: float, cohort: str, metric: str,
         contrast: str = "policy_gap") -> pd.Series:
    sel = contrasts[(contrasts.contrast == contrast) & (contrasts.setting == setting)
                    & (contrasts.cohort == cohort) & (contrasts.metric == metric)]
    return _one(sel, f"gap {contrast}/{setting}/{cohort}/{metric}")


def _levels(levels: pd.DataFrame, setting: float, policy: str, cohort: str = "ordinary", metric: str = "H_y") -> pd.Series:
    return _one(levels[(levels.setting == setting) & (levels.policy == policy) & (levels.cohort == cohort)
                       & (levels.metric == metric)], f"level {setting}/{policy}/{cohort}/{metric}")


def a08_a09_records() -> pd.DataFrame:
    rows = []
    for panel, d, settings, label_of in (
        ("A", A08, [0.2, 0.4, 0.5, 0.6, 0.8], lambda x: rf"$q_{{\mathrm{{passive}}}}={x:g}$"),
        ("B", A09, [0.0, 1.0], lambda x: "Impact OFF ($0\\times$)" if x == 0 else "Impact ON ($1\\times$, baseline)"),
    ):
        lv = pd.read_csv(d / "levels.csv"); ct = pd.read_csv(d / "paired_contrasts.csv")
        for x in settings:
            g = lambda c, m: _gap(ct, x, c, m)
            rows.append(dict(
                panel=panel, setting=x, label=label_of(x),
                H_const=_levels(lv, x, "matched_toxicity")["mean"], H_pg=_levels(lv, x, "toxicity")["mean"],
                gap=g("ordinary", "H_y")["mean"], gap_sd=g("ordinary", "H_y")["SD"],
                gap_passive=g("passive", "H_y")["mean"], gap_active=g("active", "H_y")["mean"],
                gap_fee=g("ordinary", "fee_flow_y")["mean"], gap_lvr=g("ordinary", "lvr_flow_residual_y")["mean"]))
    return pd.DataFrame(rows)


def a09_interaction() -> pd.Series:
    ct = pd.read_csv(A09 / "paired_contrasts.csv")
    sel = ct[(ct.contrast == "change_in_policy_gap") & (ct.setting == 0.0) & (ct.cohort == "ordinary")
             & (ct.metric == "H_y")]
    return _one(sel, "A09 interaction")


def a08_a09_tex(df: pd.DataFrame, inter: pd.Series) -> str:
    lines = [
        r"\begin{tabular}{lccccccc}", r"\toprule",
        r"\textbf{Setting} & \textbf{\shortstack{$\Delta H^{\mathrm{ord}}$\\constant fee}} & "
        r"\textbf{\shortstack{$\Delta H^{\mathrm{ord}}$\\price-gap}} & \textbf{\shortstack{Paired gain\\(price-gap $-$ constant)}} & "
        r"\textbf{\shortstack{Passive\\gain}} & \textbf{\shortstack{Active\\gain}} & \textbf{\shortstack{Fee\\gain}} & "
        r"\textbf{\shortstack{Flow LVR\\difference}} \\", r"\midrule"]
    for panel, title in (("A", r"Panel A: LP composition (share of passive LPs among standing LPs, Model~1)"),
                         ("B", r"Panel B: permanent CEX price impact (Model~1)")):
        lines.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{title}}}}} \\")
        for _, r in df[df.panel == panel].iterrows():
            lines.append(f"{r.label} & {pm(r.H_const, None, 1)} & {pm(r.H_pg, None, 1)} & {pm(r.gap, r.gap_sd, 1)} & "
                         f"{pm(r.gap_passive, None, 1)} & {pm(r.gap_active, None, 1)} & {pm(r.gap_fee, None, 1)} & {pm(r.gap_lvr, None, 1)} \\\\")
        if panel == "A":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- driver
def _write(name: str, tex: str, frame: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text(tex, encoding="utf-8")
    frame.to_csv(OUT / f"{name}.csv", index=False, quoting=csv.QUOTE_MINIMAL)


def build_all() -> Dict[str, pd.DataFrame]:
    a05 = a05_records(); a06 = a06_records(); a06b = a06b_records()
    a07 = a07_records(); a89 = a08_a09_records(); inter = a09_interaction()
    _write("mechanism_static_grid", a05_tex(a05), a05)
    _write("mechanism_demand", a06_tex(a06, a06b), pd.concat([a06.assign(panel="A"), a06b.assign(panel="B")], ignore_index=True))
    _write("mechanism_jit", a07_tex(a07), a07)
    _write("mechanism_composition_impact", a08_a09_tex(a89, inter), a89)
    pd.DataFrame([dict(
        interaction_mean=inter["mean"], interaction_SD=inter["SD"])]).to_csv(OUT / "mechanism_a09_interaction.csv", index=False)
    a05_paired().to_csv(OUT / "mechanism_a05_paired_vs_matched.csv", index=False)
    a06_paired().to_csv(OUT / "mechanism_a06_paired_vs_matched.csv", index=False)
    a06b_gap().to_csv(OUT / "mechanism_a06b_gap_vs_matched.csv", index=False)
    return dict(a05=a05, a06=a06, a06b=a06b, a07=a07, a89=a89)


if __name__ == "__main__":
    build_all()
    print(f"wrote mechanism tables to {OUT}")
