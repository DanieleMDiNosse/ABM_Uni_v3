"""Regenerate the A05 joint frontier figure (paper Figure ``fig:a05_joint_model1``).

All numbers are read from the committed A05 long-horizon evaluation summary
(``abm_results/scenarios/jedc_revision_A05_benchmarks/long_13000_3000_parallel8_v1/summary.csv``);
nothing is typed by hand.  The figure has two panels:

* (a) the full static fee grid (1--100 bps) together with the dynamic rules and
  their mean-matched constant-fee controls;
* (b) a magnified view of the low-fee operating region (1--10 bps), where the
  dynamic rules and their controls lie and would otherwise overlap on the
  linear axis of panel (a).

Every policy marker is annotated directly so that all legend entries are
visible.  Units: x = smart-router DEX execution share (%), y = ordinary-LP
post-burn-in hedged PnL increment Delta H^ord in token-1 units
(window [3000, 13000), N = 3 paired seeds, error bars = +/- 1 sample SD).

Usage:  python -m scripts.analysis.mechanism_figures
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
A05 = ROOT / "abm_results" / "scenarios" / "jedc_revision_A05_benchmarks" / "long_13000_3000_parallel8_v1"
OUT = ROOT / "paper" / "images"
MODEL = "Model1"
N_SEEDS = 3

STATIC = [("static_1bps", "1 bp"), ("static_5bps", "5 bps"), ("static_10bps", "10 bps"),
          ("static_15bps", "15 bps"), ("static_30bps", "30 bps"), ("static_100bps", "100 bps")]
# (policy, legend label, color, filled marker?, short annotation)
DYNAMIC = [
    ("toxicity", "Price-gap fee (oracle)", "#009E73", True, "Price-gap"),
    ("volatility_cex", "CEX-volatility fee (oracle)", "#D55E00", True, "CEX-vol."),
    ("volatility_dex", "DEX-volatility fee (on-chain)", "#0072B2", True, "DEX-vol."),
    ("matched_toxicity", "Mean-matched price-gap control", "#009E73", False, "matched\nprice-gap"),
    ("matched_volatility_cex", "Mean-matched CEX-volatility control", "#D55E00", False, "matched\nCEX-vol."),
    ("matched_volatility_dex", "Mean-matched DEX-volatility control", "#0072B2", False, "matched\nDEX-vol."),
]


def load() -> pd.DataFrame:
    s = pd.read_csv(A05 / "summary.csv")
    s = s[(s.split == "evaluation") & (s.model == MODEL) & (s.cohort == "ordinary")]
    assert (s["n"] == N_SEEDS).all(), "A05 evaluation cells must have N=3 seeds"
    rows = []
    for pol in [p for p, _ in STATIC] + [d[0] for d in DYNAMIC]:
        def one(metric: str) -> pd.Series:
            r = s[(s.policy == pol) & (s.metric == metric)]
            assert len(r) == 1, f"expected one row for {pol}/{metric}, got {len(r)}"
            return r.iloc[0]
        h, x = one("H_y"), one("smart_dex_share")
        rows.append(dict(policy=pol, H=h["mean"], H_sd=h["SD"], x=100 * x["mean"], x_sd=100 * x["SD"]))
    return pd.DataFrame(rows).set_index("policy")


def _draw(ax, d: pd.DataFrame, annotate_static: set, annotate_dynamic: bool, offsets: dict) -> None:
    st = d.loc[[p for p, _ in STATIC]]
    ax.errorbar(st.x, st.H, xerr=st.x_sd, yerr=st.H_sd, fmt="o--", color="#2F3B52", mfc="white",
                ms=7, mew=1.6, capsize=3, lw=1.2, label="Static fee grid (1–100 bps)", zorder=3)
    for pol, lab in STATIC:
        if pol in annotate_static:
            dx, dy = offsets.get(pol, (0, 12))
            ax.annotate(lab, (d.at[pol, "x"], d.at[pol, "H"]), textcoords="offset points", xytext=(dx, dy),
                        ha="center", fontsize=9, fontweight="bold", color="#2F3B52")
    for pol, lab, col, filled, short in DYNAMIC:
        ax.errorbar(d.at[pol, "x"], d.at[pol, "H"], xerr=d.at[pol, "x_sd"], yerr=d.at[pol, "H_sd"],
                    fmt="D" if filled else "s", color=col, mfc=col if filled else "white", ms=8, mew=1.8,
                    capsize=3, lw=1.2, label=lab, zorder=4)
        if annotate_dynamic:
            dx, dy = offsets.get(pol, (0, 12))
            ax.annotate(short, (d.at[pol, "x"], d.at[pol, "H"]), textcoords="offset points", xytext=(dx, dy),
                        ha="center", fontsize=8.5, color=col,
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.7))
    ax.axhline(0, color="#7A869A", lw=0.8, ls=":")
    ax.grid(alpha=0.3)
    ax.set_xlabel("Smart-router DEX execution share (%)")


def main() -> None:
    d = load()
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.0, 5.6), gridspec_kw=dict(width_ratios=[1, 1.15]))
    _draw(a, d, {p for p, _ in STATIC}, False,
          {"static_1bps": (-4, -20), "static_100bps": (22, 6), "static_30bps": (20, 8), "static_15bps": (20, 8),
           "static_10bps": (18, 8), "static_5bps": (6, 12)})
    a.set_ylim(-420, 3400)
    a.set_ylabel(r"Ordinary-LP hedged PnL increment $\Delta H^{\mathrm{ord}}$ (token-1)")
    a.set_title("(a) Full static fee grid (1–100 bps)", fontsize=11, fontweight="bold")
    # inset rectangle marking the zoomed region of panel (b)
    xlo, xhi, ylo, yhi = 7.5, 34.0, -175.0, 330.0
    a.add_patch(plt.Rectangle((xlo, ylo), xhi - xlo, yhi - ylo, fill=False, ec="#555", ls="--", lw=1.0))
    a.annotate("zoomed in (b)", (xlo + 0.5 * (xhi - xlo), yhi), textcoords="offset points", xytext=(0, 6),
               ha="center", fontsize=8.5, color="#555")

    offs = {
        "static_1bps": (16, -22), "static_5bps": (20, -20), "static_10bps": (0, 12),
        "toxicity": (0, 16), "volatility_cex": (26, 14), "volatility_dex": (-30, 16),
        "matched_toxicity": (-6, 26), "matched_volatility_cex": (0, -34), "matched_volatility_dex": (0, -34),
    }
    _draw(b, d, {"static_1bps", "static_5bps", "static_10bps"}, True, offs)
    b.set_xlim(xlo, xhi)
    b.set_ylim(ylo, yhi)
    b.set_title("(b) Low-fee operating region (1–10 bps and dynamic rules)", fontsize=11, fontweight="bold")
    h, l = b.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"jedc_a05_joint_Model1.{ext}", dpi=200, bbox_inches="tight")
    d.round(3).to_csv(ROOT / "paper" / "tables" / "mechanism_a05_joint_frontier_Model1.csv")
    print("wrote", OUT / "jedc_a05_joint_Model1.{png,pdf}")


if __name__ == "__main__":
    main()
