"""Build all Feller-revision (v2_32w + supplemental, N=10) paper tables and figures.

Scientific claim:
Every numerical entry in the LaTeX tables and figures of ``paper/ABM_paper.tex``
(Figures 1--9 and Tables 2--8) is derived reproducibly from SHA-256-verified outputs
of the unified Feller-satisfying Heston campaigns:
  - Main campaign: ``abm_results/scenarios/jedc_revision_feller_v2_32w_20261124/``
  - Supplemental campaign: ``abm_results/scenarios/jedc_feller_supplemental_v1_20261124/``
(2*kappa*theta/sigma_v^2 = 1.10, rho = 0, mu = 0, QE-M/128, evaluation seeds
22001--22010, post-burn-in window [3000, 13000), token-1 numeraire, ddof = 1).

Usage:
    python -m scripts.analysis.build_feller_paper_assets
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = ROOT / "abm_results" / "scenarios" / "jedc_revision_feller_v2_32w_20261124"
DEFAULT_SUPP_ARCHIVE = ROOT / "abm_results" / "scenarios" / "jedc_feller_supplemental_v1_20261124"
DEFAULT_TABLES_DIR = ROOT / "paper" / "tables"
DEFAULT_IMAGES_DIR = ROOT / "paper" / "images"

N_SEEDS = 10
EXPECTED_SEEDS = list(range(22001, 22011))
STAGES_REQUIRED = ("A05-E", "A06a", "A06b", "A07", "A08", "A09", "A12")
PHI_FLASH = 1.0e-4
ZOOM_START = 9340
ZOOM_END = 9400
INSET_START = 9346
INSET_END = 9354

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

A06_MIX = {
    0.25: (r"$3\!:\!1$", r"(router-heavy)"),
    0.5: (r"$1\!:\!1$", r"(baseline)"),
    0.75: (r"$1\!:\!3$", r"(noise-heavy)"),
}

A06B_SENS = [
    ("zero", r"Inelastic", r"($\kappa=0$)"),
    ("moderate", r"Moderate", r"($50\%$ at $10$~bps)"),
    ("strong", r"Strong", r"($10\%$ at $10$~bps)"),
]

A12_POLICIES = ["matched_toxicity", "volatility_dex", "volatility_cex", "toxicity"]
BIN_LABELS = ["[0,2)", "[2,5)", "[5,10)", "[10,20)", "[20,40)", "[40,+inf)"]


# --------------------------------------------------------------------------- helpers
def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pm(mean: float, sd: Optional[float] = None, dec: int = 1, sign: bool = True) -> str:
    """Format LaTeX ``mean +/- sd`` (omitting sd when None)."""
    m = f"{mean:+.{dec}f}" if sign else f"{mean:.{dec}f}"
    if sd is None:
        return rf"\({m}\)"
    return rf"\({m}\pm {sd:.{dec}f}\)"


def _one(df: pd.DataFrame, what: str) -> pd.Series:
    if len(df) != 1:
        raise ValueError(f"Expected 1 row for {what}, got {len(df)}")
    return df.iloc[0]


def verify_archive_integrity(archive_root: Path) -> Dict[str, str]:
    """Authenticate every report CSV and seed-22001 native trajectory via SHA-256."""
    digests: Dict[str, str] = {}
    for stage in STAGES_REQUIRED:
        stage_dir = archive_root / "reports" / stage
        comp_path = stage_dir / "complete.json"
        if not comp_path.exists():
            raise FileNotFoundError(f"Missing completion receipt: {comp_path}")
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        files_map = comp.get("table_hashes") or comp.get("files") or comp.get("hashes")
        if not isinstance(files_map, dict) or not files_map:
            raise ValueError(f"Malformed complete.json in {stage_dir}")
        for fname, expected in sorted(files_map.items()):
            fpath = stage_dir / fname
            actual = sha256_file(fpath)
            if actual != expected:
                raise ValueError(f"SHA-256 mismatch for {fpath}: {actual} != {expected}")
            digests[f"reports/{stage}/{fname}"] = actual

    native_dir = archive_root / "seed22001_native"
    for pol in ("static_1bps", "toxicity"):
        comp_path = native_dir / f"Model0_{pol}_seed22001_complete.json"
        nat_path = native_dir / f"Model0_{pol}_seed22001_native.json"
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        files_map = comp.get("files") or comp.get("hashes")
        expected = files_map["native.json"]
        actual = sha256_file(nat_path)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {nat_path}: {actual} != {expected}")
        digests[f"seed22001_native/Model0_{pol}_seed22001_native.json"] = actual
    return digests


def verify_supplemental_integrity(supp_root: Path) -> Dict[str, Any]:
    """Authenticate all 6 supplemental CSVs via SHA-256 and check 90-cell main-campaign reconciliation."""
    rep_dir = supp_root / "reports"
    comp_path = rep_dir / "complete.json"
    if not comp_path.exists():
        raise FileNotFoundError(f"Missing supplemental completion receipt: {comp_path}")
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    if int(comp.get("total_cells", 0)) != 360:
        raise ValueError(f"Expected 360 supplemental cells, got {comp.get('total_cells')}")
    cx = comp.get("crosscheck") or {}
    if int(cx.get("checked_cells", 0)) != 90 or float(cx.get("exact_max_err", 1.0)) > 1e-9:
        raise ValueError(f"Supplemental 90-cell crosscheck invalid: {cx}")
    hashes = comp.get("table_hashes")
    if not isinstance(hashes, dict) or len(hashes) != 6:
        raise ValueError(f"Malformed table_hashes in {comp_path}")
    digests: Dict[str, str] = {}
    for fname, expected in sorted(hashes.items()):
        fpath = rep_dir / fname
        actual = sha256_file(fpath)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {fpath}: {actual} != {expected}")
        digests[f"supplemental/reports/{fname}"] = actual
    return dict(digests=digests, crosscheck=cx)


def load_benchmarks(archive_root: Path) -> Dict[str, Any]:
    return json.loads((archive_root / "provenance" / "benchmarks_frozen.json").read_text(encoding="utf-8"))


def _ordinary_payer_shares(makers: pd.DataFrame, filters: Mapping[str, Any]) -> Dict[str, float]:
    """Compute across-seed mean percentage share of ordinary-LP fee revenue by taker class."""
    df = makers[
        (makers["estimator"] == "analysis_window")
        & (makers["cohort"].isin(["active", "passive"]))
    ]
    for k, v in filters.items():
        df = df[df[k] == v]
    if df.empty:
        raise ValueError(f"No maker rows for {filters}")
    per_seed = df.groupby(["seed", "taker"])["fee_flow_y"].sum().unstack("taker")
    if len(per_seed) != N_SEEDS:
        raise ValueError(f"Expected {N_SEEDS} seeds for {filters}, got {len(per_seed)}")
    totals = per_seed.sum(axis=1)
    shares = per_seed.div(totals, axis=0) * 100.0
    return {t: float(shares[t].mean()) for t in ("noise", "arb", "smart")}


# --------------------------------------------------------------------------- Table builders
def build_a05_table(archive_root: Path) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    s = pd.read_csv(archive_root / "reports" / "A05-E" / "summary.csv")
    assert (s["n"] == N_SEEDS).all(), "A05-E cells must have N=10 seeds"
    rows: List[Dict[str, Any]] = []
    for model in ("Model0", "Model1"):
        for pol, label in A05_ROWS:
            def get(cohort: str, metric: str) -> pd.Series:
                return _one(
                    s[(s.model == model) & (s.policy == pol) & (s.cohort == cohort) & (s.metric == metric)],
                    f"A05-E {model}/{pol}/{cohort}/{metric}",
                )

            rows.append(
                dict(
                    model=model,
                    policy=pol,
                    label=label,
                    fee_bps=1e4 * float(get("ordinary", "mean_fee")["mean"]),
                    dex_share_pct=100.0 * float(get("ordinary", "smart_dex_share")["mean"]),
                    dex_share_sd_pct=100.0 * float(get("ordinary", "smart_dex_share")["SD"]),
                    fee=float(get("ordinary", "fee_flow_y")["mean"]),
                    fee_sd=float(get("ordinary", "fee_flow_y")["SD"]),
                    lvr=float(get("ordinary", "lvr_flow_residual_y")["mean"]),
                    lvr_sd=float(get("ordinary", "lvr_flow_residual_y")["SD"]),
                    H=float(get("ordinary", "H_y")["mean"]),
                    H_sd=float(get("ordinary", "H_y")["SD"]),
                    H_mcse=float(get("ordinary", "H_y")["MCSE"]),
                    H_passive=float(get("passive", "H_y")["mean"]),
                    H_passive_sd=float(get("passive", "H_y")["SD"]),
                    H_active=float(get("active", "H_y")["mean"]),
                    H_active_sd=float(get("active", "H_y")["SD"]),
                )
            )
    df = pd.DataFrame(rows)

    p = pd.read_csv(archive_root / "reports" / "A05-E" / "paired.csv")
    paired = p[
        (p["axis"] == "policy")
        & (p["metric"] == "H_y")
        & (p["first"].astype(str).str.startswith("matched_"))
    ][["model", "cohort", "second", "first", "mean_difference", "SD_difference", "MCSE_difference"]].rename(
        columns={"second": "dynamic", "first": "reference"}
    )

    lines = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Fee schedule} & \textbf{\shortstack{Avg.\\fee (bps)}} & \textbf{\shortstack{DEX\\share (\%)}} "
        r"& \textbf{$\Delta\mathrm{Fee}^{\mathrm{ord}}$} & \textbf{\shortstack{Flow LVR\\$Y^{\mathrm{ord}}$}} "
        r"& \textbf{\shortstack{Hedged PnL\\$\Delta H^{\mathrm{ord}}$}} & \textbf{\shortstack{Passive\\$\Delta H$}} "
        r"& \textbf{\shortstack{Active\\$\Delta H$}} \\",
        r"\midrule",
    ]
    for model, title in (
        ("Model0", r"Panel A: Model~0 (passive standing LPs only)"),
        ("Model1", r"Panel B: Model~1 (passive and concentrated active standing LPs)"),
    ):
        lines.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{title}}}}} \\")
        for _, r in df[df.model == model].iterrows():
            act = pm(r.H_active, None, 1) if model == "Model1" else "--"
            lines.append(
                f"{r.label} & {r.fee_bps:.2f} & {r.dex_share_pct:.1f} & {r.fee:.1f} & {r.lvr:.1f} "
                f"& {pm(r.H, r.H_sd, 1)} & {pm(r.H_passive, None, 1)} & {act} \\\\"
            )
        if model == "Model0":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return df, paired, "\n".join(lines) + "\n"


def build_a06_table(
    archive_root: Path, matched_m1_bps: float
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    const_label = f"Constant ${matched_m1_bps:.2f}$~bps"
    a06_policies = [
        ("matched_toxicity", const_label),
        ("toxicity", "Price-gap"),
        ("volatility_dex", "DEX volatility"),
        ("volatility_cex", "CEX volatility"),
        ("static_100bps", "Static $100$~bps"),
    ]
    a06b_policies = [
        ("static_1bps", "Static $1$~bp (ref.)"),
        ("matched_toxicity", const_label),
        ("toxicity", "Price-gap"),
    ]

    s6a = pd.read_csv(archive_root / "reports" / "A06a" / "summary.csv")
    m6a = pd.read_csv(archive_root / "reports" / "A06a" / "makers.csv")
    assert (s6a["n"] == N_SEEDS).all(), "A06a cells must have N=10 seeds"
    rows_a: List[Dict[str, Any]] = []
    for q in sorted(A06_MIX):
        for pol, label in a06_policies:
            def get_a(metric: str) -> pd.Series:
                return _one(
                    s6a[(s6a.model == "Model1") & (s6a.q == q) & (s6a.policy == pol)
                        & (s6a.cohort == "ordinary") & (s6a.metric == metric)],
                    f"A06a q={q}/{pol}/{metric}",
                )

            shares = _ordinary_payer_shares(m6a, {"model": "Model1", "q": q, "policy": pol})
            rows_a.append(
                dict(
                    noise_share=q,
                    policy=pol,
                    label=label,
                    fee_bps=1e4 * float(get_a("mean_fee")["mean"]),
                    dex_share_pct=100.0 * float(get_a("smart_dex_share")["mean"]),
                    fee=float(get_a("fee_flow_y")["mean"]),
                    lvr=float(get_a("lvr_flow_residual_y")["mean"]),
                    H=float(get_a("H_y")["mean"]),
                    H_sd=float(get_a("H_y")["SD"]),
                    H_mcse=float(get_a("H_y")["MCSE"]),
                    pay_noise=shares["noise"],
                    pay_arb=shares["arb"],
                    pay_smart=shares["smart"],
                )
            )
    df_a = pd.DataFrame(rows_a)

    p6a = pd.read_csv(archive_root / "reports" / "A06a" / "paired.csv")
    paired_a = p6a[
        (p6a["model"] == "Model1")
        & (p6a["axis"] == "policy")
        & (p6a["cohort"] == "ordinary")
        & (p6a["metric"] == "H_y")
        & (p6a["first"].astype(str).str.startswith("matched_"))
    ][["q", "second", "first", "mean_difference", "SD_difference", "MCSE_difference"]].rename(
        columns={"second": "dynamic", "first": "reference"}
    )

    s6b = pd.read_csv(archive_root / "reports" / "A06b" / "summary.csv")
    m6b = pd.read_csv(archive_root / "reports" / "A06b" / "makers.csv")
    d6b = pd.read_csv(archive_root / "reports" / "A06b" / "diagnostics.csv")
    d6b_aw = d6b[d6b["estimator"] == "analysis_window"]
    assert (s6b["n"] == N_SEEDS).all(), "A06b cells must have N=10 seeds"

    rows_b: List[Dict[str, Any]] = []
    for sens, slabel, ssub in A06B_SENS:
        for pol, plabel in a06b_policies:
            sens_src = "zero" if (pol == "static_1bps" and sens != "zero") else sens

            def get_b(metric: str) -> pd.Series:
                return _one(
                    s6b[(s6b.policy == pol) & (s6b.sensitivity == sens_src)
                        & (s6b.cohort == "ordinary") & (s6b.metric == metric)],
                    f"A06b {pol}/{sens_src}/{metric}",
                )

            shares = _ordinary_payer_shares(m6b, {"policy": pol, "sensitivity": sens_src})
            diag_sub = d6b_aw[(d6b_aw.policy == pol) & (d6b_aw.sensitivity == sens_src)]
            assert len(diag_sub) == N_SEEDS
            rows_b.append(
                dict(
                    sensitivity=sens,
                    sens_label=f"{slabel} {ssub}",
                    policy=pol,
                    label=plabel,
                    fee_bps=1e4 * float(get_b("mean_fee")["mean"]),
                    noise_arrivals=float(diag_sub["observed_noise_arrivals"].mean()),
                    noise_arrivals_sd=float(diag_sub["observed_noise_arrivals"].std(ddof=1)),
                    dex_share_pct=100.0 * float(get_b("smart_dex_share")["mean"]),
                    fee=float(get_b("fee_flow_y")["mean"]),
                    lvr=float(get_b("lvr_flow_residual_y")["mean"]),
                    H=float(get_b("H_y")["mean"]),
                    H_sd=float(get_b("H_y")["SD"]),
                    H_mcse=float(get_b("H_y")["MCSE"]),
                    pay_noise=shares["noise"],
                    pay_arb=shares["arb"],
                    pay_smart=shares["smart"],
                    simulated_cell=(sens_src == sens),
                )
            )
    df_b = pd.DataFrame(rows_b)

    p6b = pd.read_csv(archive_root / "reports" / "A06b" / "paired.csv")
    gap_b = p6b[
        (p6b.axis == "policy")
        & (p6b.cohort == "ordinary")
        & (p6b.metric == "H_y")
        & (p6b.contrast == "toxicity_minus_matched_toxicity")
    ][["sensitivity", "mean_difference", "SD_difference", "MCSE_difference"]].rename(
        columns={"mean_difference": "gap_mean", "SD_difference": "gap_sd", "MCSE_difference": "gap_mcse"}
    )

    head = (
        r"\textbf{Setting} & \textbf{Fee schedule} & \textbf{\shortstack{Avg.\\fee (bps)}} & "
        r"\textbf{\shortstack{DEX\\share (\%)}} & \textbf{$\Delta\mathrm{Fee}^{\mathrm{ord}}$} & "
        r"\textbf{\shortstack{Flow LVR\\$Y^{\mathrm{ord}}$}} & "
        r"\textbf{\shortstack{Hedged PnL\\$\Delta H^{\mathrm{ord}}$}} & "
        r"\textbf{\shortstack{Fee payer (\%)\\noise/arb/router}} \\"
    )
    lines = [
        r"\begin{tabular}{@{}llccccrc@{}}",
        r"\toprule",
        head,
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Panel A: arrival mix $\lambda_{\mathrm{smart}}\!:\!\lambda_{\mathrm{noise}}$ "
        r"(inelastic noise flow, total intensity $0.32\text{ s}^{-1}$)}} \\",
    ]
    for q in sorted(A06_MIX):
        sub = df_a[df_a.noise_share == q]
        mix_top, mix_bot = A06_MIX[q]
        for i, (_, r) in enumerate(sub.iterrows()):
            setting = mix_top if i == 0 else (mix_bot if i == 1 else "")
            lines.append(
                f"{setting} & {r.label} & {r.fee_bps:.2f} & {r.dex_share_pct:.1f} & {r.fee:.1f} & {r.lvr:.1f} "
                f"& {pm(r.H, r.H_sd, 1)} & {r.pay_noise:.0f}/{r.pay_arb:.0f}/{r.pay_smart:.0f} \\\\"
            )
        if q != max(A06_MIX):
            lines.append(r"\addlinespace[2pt]")
    lines += [
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Panel B: elastic noise participation ($1\!:\!1$ mix; "
        r"factor $2^{-(f-1\,\mathrm{bp})/9\,\mathrm{bp}}$ or $10^{-(f-1\,\mathrm{bp})/9\,\mathrm{bp}}$)}} \\",
    ]
    for sens, slabel, ssub in A06B_SENS:
        sub = df_b[df_b.sensitivity == sens]
        for i, (_, r) in enumerate(sub.iterrows()):
            setting = slabel if i == 0 else (ssub if i == 1 else "")
            dag = "" if r.simulated_cell else r"$^{\dagger}$"
            lines.append(
                f"{setting} & {r.label}{dag} & {r.fee_bps:.2f} & {r.dex_share_pct:.1f} & {r.fee:.1f} & {r.lvr:.1f} "
                f"& {pm(r.H, r.H_sd, 1)} & {r.pay_noise:.0f}/{r.pay_arb:.0f}/{r.pay_smart:.0f} \\\\"
            )
        if sens != A06B_SENS[-1][0]:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return df_a, df_b, paired_a, gap_b, "\n".join(lines) + "\n"


def build_a07_table(archive_root: Path, matched_m1_bps: float) -> Tuple[pd.DataFrame, str]:
    const_label = f"Constant ${matched_m1_bps:.2f}$~bps"
    a07_policies = [
        ("matched_toxicity", const_label),
        ("toxicity", "Price-gap"),
        ("static_100bps", "Static $100$~bps"),
    ]
    s = pd.read_csv(archive_root / "reports" / "A07" / "summary.csv")
    p = pd.read_csv(archive_root / "reports" / "A07" / "paired.csv")
    rep = pd.read_csv(archive_root / "reports" / "A07" / "replicas.csv")
    rep_on = rep[(rep.estimator == "analysis_window") & (rep.jit == "on")]
    piv = rep_on.pivot_table(index=["policy", "seed"], columns="cohort", values="fee_flow_y")
    piv["jit_share_pct"] = 100.0 * piv["jit"] / piv["all_lp"]
    assert (s["n"] == N_SEEDS).all(), "A07 cells must have N=10 seeds"

    rows: List[Dict[str, Any]] = []
    for pol, label in a07_policies:
        def lvl(cohort: str, jit: str, metric: str) -> pd.Series:
            return _one(
                s[(s.policy == pol) & (s.cohort == cohort) & (s.jit == jit) & (s.metric == metric)],
                f"A07 {pol}/{cohort}/{jit}/{metric}",
            )

        def eff(cohort: str) -> pd.Series:
            return _one(
                p[(p.axis == "jit") & (p.policy == pol) & (p.cohort == cohort) & (p.metric == "H_y")],
                f"A07 jit effect {pol}/{cohort}",
            )

        jshare = piv.loc[pol, "jit_share_pct"]
        assert len(jshare) == N_SEEDS
        rows.append(
            dict(
                policy=pol,
                label=label,
                fee_bps=1e4 * float(lvl("ordinary", "off", "mean_fee")["mean"]),
                H_off=float(lvl("ordinary", "off", "H_y")["mean"]),
                H_off_sd=float(lvl("ordinary", "off", "H_y")["SD"]),
                H_on=float(lvl("ordinary", "on", "H_y")["mean"]),
                H_on_sd=float(lvl("ordinary", "on", "H_y")["SD"]),
                eff=float(eff("ordinary")["mean_difference"]),
                eff_sd=float(eff("ordinary")["SD_difference"]),
                eff_mcse=float(eff("ordinary")["MCSE_difference"]),
                eff_passive=float(eff("passive")["mean_difference"]),
                eff_active=float(eff("active")["mean_difference"]),
                jiter_H=float(lvl("jit", "on", "H_y")["mean"]),
                jiter_H_sd=float(lvl("jit", "on", "H_y")["SD"]),
                jiter_fee_share=float(jshare.mean()),
                jiter_fee_share_sd=float(jshare.std(ddof=1)),
                dex_share_off=100.0 * float(lvl("ordinary", "off", "smart_dex_share")["mean"]),
                dex_share_on=100.0 * float(lvl("ordinary", "on", "smart_dex_share")["mean"]),
            )
        )
    df = pd.DataFrame(rows)
    lines = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Fee schedule} & \textbf{\shortstack{$\Delta H^{\mathrm{ord}}$\\JIT off}} & "
        r"\textbf{\shortstack{$\Delta H^{\mathrm{ord}}$\\JIT on}} & "
        r"\textbf{\shortstack{JIT effect\\on $\Delta H^{\mathrm{ord}}$}} & "
        r"\textbf{\shortstack{Passive /\\active}} & "
        r"\textbf{\shortstack{Jiter\\$\Delta H$}} & "
        r"\textbf{\shortstack{Jiter fee\\share (\%)}} & "
        r"\textbf{\shortstack{DEX share\\off/on (\%)}} \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{r.label} & {pm(r.H_off, None, 1)} & {pm(r.H_on, None, 1)} & {pm(r.eff, r.eff_sd, 1)} & "
            f"{r.eff_passive:+.1f}/{r.eff_active:+.1f} & {pm(r.jiter_H, r.jiter_H_sd, 1)} & "
            f"{r.jiter_fee_share:.1f} & {r.dex_share_off:.1f}/{r.dex_share_on:.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return df, "\n".join(lines) + "\n"


def build_a08_a09_table(archive_root: Path) -> Tuple[pd.DataFrame, Dict[str, float], str]:
    s08 = pd.read_csv(archive_root / "reports" / "A08" / "summary.csv")
    p08 = pd.read_csv(archive_root / "reports" / "A08" / "paired.csv")
    s09 = pd.read_csv(archive_root / "reports" / "A09" / "summary.csv")
    p09 = pd.read_csv(archive_root / "reports" / "A09" / "paired.csv")
    i09 = pd.read_csv(archive_root / "reports" / "A09" / "interactions.csv")
    assert (s08["n"] == N_SEEDS).all() and (s09["n"] == N_SEEDS).all()

    rows: List[Dict[str, Any]] = []
    for qp in (0.2, 0.4, 0.5, 0.6, 0.8):
        def lvl8(pol: str) -> float:
            mask = (
                (s08.passive_share == qp)
                & (s08.policy == pol)
                & (s08.cohort == "ordinary")
                & (s08.metric == "H_y")
            )
            return float(_one(s08[mask], f"A08 {qp}/{pol}")["mean"])

        def gap8(cohort: str, metric: str) -> pd.Series:
            return _one(
                p08[(p08.axis == "policy") & (p08.passive_share == qp)
                    & (p08.cohort == cohort) & (p08.metric == metric)],
                f"A08 gap {qp}/{cohort}/{metric}",
            )

        rows.append(
            dict(
                panel="A",
                setting=qp,
                label=rf"$q_{{\mathrm{{passive}}}}={qp:g}$",
                H_const=lvl8("matched_toxicity"),
                H_pg=lvl8("toxicity"),
                gap=float(gap8("ordinary", "H_y")["mean_difference"]),
                gap_sd=float(gap8("ordinary", "H_y")["SD_difference"]),
                gap_mcse=float(gap8("ordinary", "H_y")["MCSE_difference"]),
                gap_passive=float(gap8("passive", "H_y")["mean_difference"]),
                gap_active=float(gap8("active", "H_y")["mean_difference"]),
                gap_fee=float(gap8("ordinary", "fee_flow_y")["mean_difference"]),
                gap_lvr=float(gap8("ordinary", "lvr_flow_residual_y")["mean_difference"]),
            )
        )

    for imp, label in ((0.0, r"Impact OFF ($0\times$)"), (1.0, r"Impact ON ($1\times$, baseline)")):
        def lvl9(pol: str) -> float:
            mask = (
                (s09.impact_scale == imp)
                & (s09.policy == pol)
                & (s09.cohort == "ordinary")
                & (s09.metric == "H_y")
            )
            return float(_one(s09[mask], f"A09 {imp}/{pol}")["mean"])

        def gap9(cohort: str, metric: str) -> pd.Series:
            return _one(
                p09[(p09.axis == "policy") & (p09.impact_scale == imp)
                    & (p09.cohort == cohort) & (p09.metric == metric)],
                f"A09 gap {imp}/{cohort}/{metric}",
            )

        rows.append(
            dict(
                panel="B",
                setting=imp,
                label=label,
                H_const=lvl9("matched_toxicity"),
                H_pg=lvl9("toxicity"),
                gap=float(gap9("ordinary", "H_y")["mean_difference"]),
                gap_sd=float(gap9("ordinary", "H_y")["SD_difference"]),
                gap_mcse=float(gap9("ordinary", "H_y")["MCSE_difference"]),
                gap_passive=float(gap9("passive", "H_y")["mean_difference"]),
                gap_active=float(gap9("active", "H_y")["mean_difference"]),
                gap_fee=float(gap9("ordinary", "fee_flow_y")["mean_difference"]),
                gap_lvr=float(gap9("ordinary", "lvr_flow_residual_y")["mean_difference"]),
            )
        )

    # Note: interactions.csv stores second(1.0) - first(0.0); manuscript reports G_OFF - G_ON = -that.
    inter_row = _one(
        i09[(i09.axis == "impact_scale") & (i09.cohort == "ordinary") & (i09.metric == "H_y")],
        "A09 interaction",
    )
    assert float(inter_row["first"]) == 0.0 and float(inter_row["second"]) == 1.0
    inter_off_minus_on = dict(
        interaction_mean=-float(inter_row["mean_difference"]),
        interaction_SD=float(inter_row["SD_difference"]),
        interaction_MCSE=float(inter_row["MCSE_difference"]),
    )

    df = pd.DataFrame(rows)
    lines = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Setting} & \textbf{\shortstack{$\Delta H^{\mathrm{ord}}$\\const.}} & "
        r"\textbf{\shortstack{$\Delta H^{\mathrm{ord}}$\\price-gap}} & "
        r"\textbf{\shortstack{Paired gain\\(gap $-$ const.)}} & "
        r"\textbf{\shortstack{Passive\\gain}} & \textbf{\shortstack{Active\\gain}} & "
        r"\textbf{\shortstack{Fee\\gain}} & \textbf{\shortstack{Flow LVR\\diff.}} \\",
        r"\midrule",
    ]
    for panel, title in (
        ("A", r"Panel A: LP composition (share of passive LPs among standing LPs, Model~1)"),
        ("B", r"Panel B: permanent CEX price impact (Model~1)"),
    ):
        lines.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{title}}}}} \\")
        for _, r in df[df.panel == panel].iterrows():
            lines.append(
                f"{r.label} & {pm(r.H_const, None, 1)} & {pm(r.H_pg, None, 1)} & {pm(r.gap, r.gap_sd, 1)} & "
                f"{pm(r.gap_passive, None, 1)} & {pm(r.gap_active, None, 1)} & {pm(r.gap_fee, None, 1)} & "
                f"{pm(r.gap_lvr, None, 1)} \\\\"
            )
        if panel == "A":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return df, inter_off_minus_on, "\n".join(lines) + "\n"


def build_a12_table(archive_root: Path, matched_m1_bps: float) -> Tuple[pd.DataFrame, str]:
    cor = pd.read_csv(archive_root / "reports" / "A12" / "signal_correlations.csv")
    bins = pd.read_csv(archive_root / "reports" / "A12" / "signal_bins.csv")
    labels = {
        "matched_toxicity": f"Constant ${matched_m1_bps:.2f}$~bps",
        "volatility_dex": "DEX vol.\\ (on-chain)",
        "volatility_cex": "CEX vol.\\ (oracle)",
        "toxicity": "Price-gap (oracle)",
    }

    rows: List[Dict[str, Any]] = []
    for pol in A12_POLICIES:
        c_raw = cor[(cor.policy == pol) & (cor.signal == "raw_gap_lvr")]
        c_exc = cor[(cor.policy == pol) & (cor.signal == "excess_gap_lvr")]
        assert len(c_raw) == N_SEEDS and len(c_exc) == N_SEEDS
        b_pol = bins[bins.policy == pol]
        # Per-seed weighted means across all blocks
        per_seed = []
        for s_id, grp in b_pol.groupby("seed"):
            tot_blk = float(grp["block_count"].sum())
            assert tot_blk == 10000.0
            mean_f = float((grp["mean_f_applied_bps"].fillna(0.0) * grp["block_count"]).sum() / tot_blk)
            mean_g = float((grp["mean_raw_gap_bps"].fillna(0.0) * grp["block_count"]).sum() / tot_blk)
            per_seed.append((mean_f, mean_g))
        f_vals = np.array([x[0] for x in per_seed])
        g_vals = np.array([x[1] for x in per_seed])
        hi = b_pol[b_pol.bin_lo_bps >= 10.0]
        hi_blocks = int(hi["block_count"].sum())
        hi_cov_pct = 100.0 * float(hi["sum_fee_flow_y"].sum()) / float(hi["sum_lvr_flow_y"].sum())

        rows.append(
            dict(
                policy=pol,
                label=labels[pol],
                applied_fee_bps=float(f_vals.mean()),
                applied_fee_sd=float(f_vals.std(ddof=1)),
                mean_g_bps=float(g_vals.mean()),
                mean_g_sd=float(g_vals.std(ddof=1)),
                r_raw=float(c_raw["pearson_r"].mean()),
                r_raw_sd=float(c_raw["pearson_r"].std(ddof=1)),
                rho_raw=float(c_raw["spearman_rho"].mean()),
                rho_raw_sd=float(c_raw["spearman_rho"].std(ddof=1)),
                r_exc=float(c_exc["pearson_r"].mean()),
                r_exc_sd=float(c_exc["pearson_r"].std(ddof=1)),
                rho_exc=float(c_exc["spearman_rho"].mean()),
                rho_exc_sd=float(c_exc["spearman_rho"].std(ddof=1)),
                high_gap_blocks=hi_blocks,
                high_gap_share_pct=100.0 * hi_blocks / (N_SEEDS * 10000.0),
                high_gap_fee_lvr_pct=hi_cov_pct,
            )
        )
    df = pd.DataFrame(rows)
    lines = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Fee schedule} & \textbf{\shortstack{Applied\\fee (bps)}} & "
        r"\textbf{\shortstack{Mean\\$g_t$ (bps)}} & \textbf{$r(g_t,Y_t)$} & "
        r"\textbf{$\rho(g_t,Y_t)$} & \textbf{$r(B_t,Y_t)$} & "
        r"\textbf{$\rho(B_t,Y_t)$} & \textbf{\shortstack{High-gap\\($\ge 10$~bps)\\$\Delta\mathrm{Fee}/Y$ (\%)}} \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{r.label} & {pm(r.applied_fee_bps, r.applied_fee_sd, 2, sign=False)} & "
            f"{pm(r.mean_g_bps, r.mean_g_sd, 2, sign=False)} & "
            f"{pm(r.r_raw, r.r_raw_sd, 3, sign=False)} & {pm(r.rho_raw, r.rho_raw_sd, 3, sign=False)} & "
            f"{pm(r.r_exc, r.r_exc_sd, 3, sign=False)} & {pm(r.rho_exc, r.rho_exc_sd, 3, sign=False)} & "
            f"{r.high_gap_fee_lvr_pct:.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return df, "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- Figure builders
def _save_fig(fig: plt.Figure, stem: Path, dpi: int = 220) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_microstructure_figures(
    archive_root: Path, tables_dir: Path, images_dir: Path
) -> Dict[str, Any]:
    """Generate Figures 1a, 1b, and 2 from paired Feller Model 0 seed 22001 trajectories."""
    native_dir = archive_root / "seed22001_native"
    nat_stat = json.loads((native_dir / "Model0_static_1bps_seed22001_native.json").read_text(encoding="utf-8"))
    nat_tox = json.loads((native_dir / "Model0_toxicity_seed22001_native.json").read_text(encoding="utf-8"))

    # --- Figure 1a: full post-burn-in static trajectory & log-return histograms ---
    dex_s = np.asarray(nat_stat["DEX_price"], dtype=float)
    cex_s = np.asarray(nat_stat["CEX_price"], dtype=float)
    fee_s = np.asarray(nat_stat["fee_series"], dtype=float)
    blocks_post = np.arange(3000, 13000)
    a_flash = 1.0 + PHI_FLASH
    r_s_post = 1.0 - fee_s[3000:13000]
    m_lag_s = cex_s[2999:12999]
    lo_s_post = m_lag_s * r_s_post / a_flash
    hi_s_post = m_lag_s * a_flash / r_s_post

    fig = plt.figure(figsize=(12.2, 5.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.82, 1.0], wspace=0.31, hspace=0.48)
    ax_p = fig.add_subplot(gs[:, 0])
    ax_c = fig.add_subplot(gs[0, 1])
    ax_d = fig.add_subplot(gs[1, 1])

    ax_p.fill_between(blocks_post, lo_s_post, hi_s_post, color="#cbd5e1", alpha=0.55, label="No-arbitrage fee band")
    ax_p.plot(blocks_post, dex_s[3000:13000], color="#059669", lw=1.0, label=r"DEX price $P_t$")
    ax_p.plot(blocks_post, cex_s[3000:13000], color="#7c3aed", lw=1.1, ls="--", label=r"CEX price $m_t$")
    ax_p.set_title("CEX vs. DEX Price Trajectory (after burn-in)", fontsize=15.5, fontweight="bold")
    ax_p.set_xlabel(r"Block $t$", fontsize=14.5)
    ax_p.set_ylabel("Price (token1 / token0)", fontsize=14.5)
    ax_p.tick_params(labelsize=13.0)
    ax_p.grid(True, alpha=0.3)
    ax_p.legend(loc="upper left", fontsize=13.5, frameon=True)

    cex_ret = np.diff(np.log(cex_s[3000:13000]))
    dex_ret = np.diff(np.log(dex_s[3000:13000]))
    ax_c.hist(cex_ret, bins=55, color="#3b82f6", alpha=0.88)
    ax_c.set_yscale("log")
    ax_c.set_title("CEX log-returns", fontsize=14.5, fontweight="bold")
    ax_c.set_xlabel("Log-return", fontsize=13.5)
    ax_c.set_ylabel("Count (log)", fontsize=13.5)
    ax_c.tick_params(labelsize=12.0)
    ax_c.grid(True, alpha=0.3)

    ax_d.hist(dex_ret, bins=55, color="#f97316", alpha=0.88)
    ax_d.set_yscale("log")
    ax_d.set_title("DEX log-returns", fontsize=14.5, fontweight="bold")
    ax_d.set_xlabel("Log-return", fontsize=13.5)
    ax_d.set_ylabel("Count (log)", fontsize=13.5)
    ax_d.tick_params(labelsize=12.0)
    ax_d.grid(True, alpha=0.3)
    _save_fig(fig, images_dir / "representative_static_price_large")

    # --- Figure 1b: Non-redundant single-row high-visibility bps band comparison (ZOOM_START..ZOOM_END) ---
    dex_t = np.asarray(nat_tox["DEX_price"], dtype=float)
    cex_t = np.asarray(nat_tox["CEX_price"], dtype=float)
    fee_t = np.asarray(nat_tox["fee_series"], dtype=float)
    z_blocks = np.arange(ZOOM_START, ZOOM_END + 1)

    zoom_rows: List[Dict[str, Any]] = []
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), sharex=True)
    panel_titles = {
        "static": r"(a) Static 1 bp fee: $\pm 2.0$ bps band ($f_0 + \phi_{\mathrm{flash}}$)",
        "toxicity": '(b) Price-gap ("toxicity") fee: dynamic band',
    }

    series_map = {
        "static": (cex_s, dex_s, fee_s),
        "toxicity": (cex_t, dex_t, fee_t),
    }
    max_tox_band_bps = 0.0
    for col, mode in enumerate(("static", "toxicity")):
        cex_arr, dex_arr, fee_arr = series_map[mode]
        cex_z = cex_arr[z_blocks]
        dex_z = dex_arr[z_blocks]
        m_lag = cex_arr[z_blocks - 1]
        fee_z = fee_arr[z_blocks]
        r_z = 1.0 - fee_z
        lo = m_lag * r_z / a_flash
        hi = m_lag * a_flash / r_z
        center = m_lag
        half_band_bps = 1e4 * np.log(hi / center)
        if mode == "toxicity":
            max_tox_band_bps = float(half_band_bps.max())
        dex_dev_bps = 1e4 * np.log(dex_z / center)
        cex_dev_bps = 1e4 * np.log(cex_z / center)

        for i_blk, blk in enumerate(z_blocks):
            zoom_rows.append(
                dict(
                    fee_mode=mode,
                    block=int(blk),
                    cex_price=float(cex_z[i_blk]),
                    dex_price=float(dex_z[i_blk]),
                    m_lag=float(m_lag[i_blk]),
                    band_low=float(lo[i_blk]),
                    band_high=float(hi[i_blk]),
                    fee=float(fee_z[i_blk]),
                    half_band_bps=float(half_band_bps[i_blk]),
                )
            )

        ax = axes[col]
        ax.fill_between(
            z_blocks, -half_band_bps, half_band_bps, color="#fde68a", alpha=0.75,
            label=r"No-arbitrage band $[-\delta_t,\,+\delta_t]$ (taker + flash fee)",
        )
        ax.plot(
            z_blocks, -half_band_bps, color="#b45309", lw=1.45,
            label=r"Band boundaries ($\pm\delta_t$)",
        )
        ax.plot(z_blocks, half_band_bps, color="#b45309", lw=1.45)
        ax.plot(z_blocks, cex_dev_bps, color="#6d28d9", ls="--", lw=1.6, label=r"CEX $\ln(m_t/m_{t-1})$")
        ax.plot(z_blocks, dex_dev_bps, color="#047857", lw=1.9, label=r"DEX $\ln(P_t/m_{t-1})$")
        ax.axhline(0.0, color="#475569", lw=0.9, ls=":")
        ax.set_title(panel_titles[mode], fontsize=15.0, fontweight="bold")
        ax.set_xlabel(r"Block $t$", fontsize=14.5)
        ax.set_ylabel(r"Log deviation from $m_{t-1}$ (bps)", fontsize=14.0)
        ax.tick_params(axis="both", labelsize=13.0)
        ax.grid(True, color="#cbd5e1", alpha=0.45, lw=0.7)

        if mode == "static":
            # Magnify the narrow +/-2.0 bps corridor in the clean lower-left region
            inset_bounds = [0.11, 0.12, 0.50, 0.45]
            ins = ax.inset_axes(inset_bounds)
            mask = (z_blocks >= INSET_START) & (z_blocks <= INSET_END)
            ins.fill_between(z_blocks[mask], -half_band_bps[mask], half_band_bps[mask], color="#fde68a", alpha=0.88)
            ins.plot(z_blocks[mask], -half_band_bps[mask], color="#b45309", lw=1.35)
            ins.plot(z_blocks[mask], half_band_bps[mask], color="#b45309", lw=1.35)
            ins.plot(z_blocks[mask], cex_dev_bps[mask], color="#6d28d9", ls="--", lw=1.5)
            ins.plot(z_blocks[mask], dex_dev_bps[mask], color="#047857", lw=1.7)
            ins.axhline(0.0, color="#475569", lw=0.8, ls=":")
            ins.set_title(f"Zoom {INSET_START}–{INSET_END} ($\\pm 2.0$ bps)", fontsize=11.5, fontweight="bold")
            ins.tick_params(axis="both", labelsize=10.5)
            ins.grid(True, color="#cbd5e1", alpha=0.4, lw=0.5)

    handles_top, labels_top = axes[0].get_legend_handles_labels()
    fig.legend(
        handles_top, labels_top, loc="lower center", ncol=2, frameon=False,
        fontsize=13.5, bbox_to_anchor=(0.5, 0.005),
    )
    fig.tight_layout(rect=(0.0, 0.135, 1.0, 0.99))
    _save_fig(fig, images_dir / "jedc_a12_microstructure_band_visibility")
    pd.DataFrame(zoom_rows).to_csv(tables_dir / "feller_microstructure_zoom_seed22001.csv", index=False)

    # --- Figure 2: ACF of end-of-block DEX log-returns (lags 1..15) ---
    lags = np.arange(1, 16)

    def acf_vals(prices: np.ndarray) -> np.ndarray:
        r = np.diff(np.log(prices[3000:13000]))
        r = r - r.mean()
        denom = float(np.dot(r, r))
        return np.array([float(np.dot(r[:-k], r[k:]) / denom) for k in lags])

    acf_stat = acf_vals(dex_s)
    acf_tox = acf_vals(dex_t)
    ci95 = 1.96 / math.sqrt(len(dex_s[3000:13000]) - 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), sharey=True)
    for ax, vals, title in (
        (ax1, acf_stat, f"Static 1 bp fee (lag 1 = {acf_stat[0]:.3f})"),
        (ax2, acf_tox, f'Price-gap ("toxicity") fee (lag 1 = {acf_tox[0]:.3f})'),
    ):
        ax.axhspan(-ci95, ci95, color="#e2e8f0", alpha=0.75, label="95% white-noise band")
        ax.axhline(ci95, color="#64748b", ls=":", lw=0.9)
        ax.axhline(-ci95, color="#64748b", ls=":", lw=0.9)
        ax.axhline(0.0, color="#334155", ls="--", lw=1.0)
        ax.bar(lags, vals, width=0.68, color="#5b6df6", alpha=0.9)
        ax.set_title(title, fontsize=15.5, fontweight="bold")
        ax.set_xlabel("Lag (blocks)", fontsize=14.5)
        ax.tick_params(labelsize=13.5)
        ax.grid(True, axis="y", alpha=0.3)
    ax1.set_ylabel("Autocorrelation", fontsize=14.5)
    ax1.legend(loc="lower right", fontsize=13.5, frameon=True)
    ymin = min(float(acf_stat.min()), float(acf_tox.min())) - 0.05
    ax1.set_ylim(ymin, 0.12)
    fig.tight_layout()
    _save_fig(fig, images_dir / "microstructure_acf_static_vs_toxicity_large")

    return dict(
        seed=22001,
        zoom_window=[ZOOM_START, ZOOM_END],
        inset_window=[INSET_START, INSET_END],
        max_tox_half_band_bps=max_tox_band_bps,
        acf1_static=float(acf_stat[0]),
        acf1_toxicity=float(acf_tox[0]),
    )


def plot_a12_figure(archive_root: Path, a12_df: pd.DataFrame, images_dir: Path, matched_m1_bps: float) -> None:
    """Generate Figure 3 (jedc_a12_signal_lvr_diagnostics) on N=10 seeds, [3000,13000)."""
    bins = pd.read_csv(archive_root / "reports" / "A12" / "signal_bins.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8), sharex=True, sharey=False)
    axes_flat = axes.flatten()
    titles = {
        "matched_toxicity": f"(a) Constant fee ({matched_m1_bps:.2f} bps matched control)",
        "volatility_dex": "(b) DEX-volatility fee schedule",
        "volatility_cex": "(c) CEX-volatility fee schedule",
        "toxicity": '(d) Price-gap ("toxicity") fee schedule',
    }
    stat_by_pol = a12_df.set_index("policy")

    for ax, pol in zip(axes_flat, A12_POLICIES):
        x_pos = np.arange(len(BIN_LABELS))
        means_lvr, sds_lvr, means_fee, counts = [], [], [], []
        for b_idx in range(len(BIN_LABELS)):
            sub = bins[(bins.policy == pol) & (bins.bin_index == b_idx)]
            vals_lvr = sub["mean_lvr_flow_y"].dropna().to_numpy(dtype=float)
            vals_fee = sub["mean_fee_flow_y"].dropna().to_numpy(dtype=float)
            counts.append(int(sub["block_count"].sum()))
            means_lvr.append(float(vals_lvr.mean()) if len(vals_lvr) > 0 else 0.0)
            sds_lvr.append(float(vals_lvr.std(ddof=1)) if len(vals_lvr) > 1 else 0.0)
            means_fee.append(float(vals_fee.mean()) if len(vals_fee) > 0 else 0.0)

        ax.bar(
            x_pos - 0.17, means_lvr, width=0.34, yerr=sds_lvr, capsize=3.5,
            color="#d97706", alpha=0.88, label="Mean block flow LVR residual ($Y_t$)",
        )
        ax.bar(
            x_pos + 0.17, means_fee, width=0.34,
            color="#64748b", alpha=0.78, label=r"Mean block fee flow ($\Delta\mathrm{Fee}_t$)",
        )
        ax.axhline(0.0, color="#334155", lw=1.0, ls="--")

        y_top_max = max(
            [max(m_v, 0.0) + sds_lvr[i] for i, m_v in enumerate(means_lvr)]
            + [max(f_v, 0.0) for f_v in means_fee]
            + [0.1]
        )
        y_bot_min = min([min(m_v, 0.0) - sds_lvr[i] for i, m_v in enumerate(means_lvr)] + [-0.02])
        ax.set_ylim(y_bot_min - 0.06 * y_top_max, y_top_max * 1.56)

        for xi, (m_v, f_v, cnt) in enumerate(zip(means_lvr, means_fee, counts)):
            y_off = max(max(m_v, 0.0) + sds_lvr[xi], max(f_v, 0.0))
            lbl = f"n={cnt:,}" if cnt >= 1000 else f"n={cnt}"
            ax.text(xi, y_off + 0.028 * y_top_max, lbl, ha="center", va="bottom", fontsize=11.0, color="#1e293b")

        row = stat_by_pol.loc[pol]
        info_text = (
            f"Raw gap $g_t$: $r={row.r_raw:.3f}\\pm{row.r_raw_sd:.3f}$, "
            f"$\\rho={row.rho_raw:.3f}\\pm{row.rho_raw_sd:.3f}$\n"
            f"Excess gap $B_t$: $r={row.r_exc:.3f}\\pm{row.r_exc_sd:.3f}$, "
            f"$\\rho={row.rho_exc:.3f}\\pm{row.rho_exc_sd:.3f}$"
        )
        ax.text(
            0.025, 0.96, info_text, transform=ax.transAxes, va="top", ha="left", fontsize=12.0,
            bbox=dict(boxstyle="round,pad=0.34", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.95),
        )
        ax.set_title(titles[pol], fontsize=15.0, fontweight="bold")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(BIN_LABELS, fontsize=13.0)
        ax.tick_params(axis="y", labelsize=13.0)
        ax.set_ylabel(r"Token1 per block (mean $\pm$ SD)", fontsize=14.0)
        ax.grid(True, axis="y", color="#cbd5e1", alpha=0.5, lw=0.7)

    gap_xlabel = r"Opening log-price gap $g_t = |\ln(P_t^{\mathrm{open}}/m_t^{\mathrm{open}})|$ (bps)"
    axes_flat[2].set_xlabel(gap_xlabel, fontsize=14.0)
    axes_flat[3].set_xlabel(gap_xlabel, fontsize=14.0)
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=14.5, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0.0, 0.062, 1.0, 0.99))
    _save_fig(fig, images_dir / "jedc_a12_signal_lvr_diagnostics")


def plot_a05_joint_figure(a05_df: pd.DataFrame, tables_dir: Path, images_dir: Path) -> None:
    """Generate Figure 5 (jedc_a05_joint_Model1) on N=10 seeds, [3000,13000)."""
    static_list = [
        ("static_1bps", "1 bp"),
        ("static_5bps", "5 bps"),
        ("static_10bps", "10 bps"),
        ("static_15bps", "15 bps"),
        ("static_30bps", "30 bps"),
        ("static_100bps", "100 bps"),
    ]
    dynamic_list = [
        ("toxicity", "Price-gap fee (oracle)", "#009E73", True, "Price-gap"),
        ("volatility_cex", "CEX-volatility fee (oracle)", "#D55E00", True, "CEX-vol."),
        ("volatility_dex", "DEX-volatility fee (on-chain)", "#0072B2", True, "DEX-vol."),
        ("matched_toxicity", "Matched price-gap control", "#009E73", False, "matched\nprice-gap"),
        ("matched_volatility_cex", "Matched CEX-vol. control", "#D55E00", False, "matched\nCEX-vol."),
        ("matched_volatility_dex", "Matched DEX-vol. control", "#0072B2", False, "matched\nDEX-vol."),
    ]
    d = a05_df[a05_df.model == "Model1"].set_index("policy").copy()
    d = d.rename(columns={"dex_share_pct": "x", "dex_share_sd_pct": "x_sd"})

    def _draw(ax, annotate_static: set, annotate_dynamic: bool, offsets: Dict[str, Tuple[float, float]]) -> None:
        st = d.loc[[p for p, _ in static_list]]
        ax.errorbar(
            st.x, st.H, xerr=st.x_sd, yerr=st.H_sd, fmt="o--", color="#2F3B52", mfc="white",
            ms=8.0, mew=1.8, capsize=3.8, lw=1.5, label="Static fee grid (1–100 bps)", zorder=3,
        )
        for pol, lab in static_list:
            if pol in annotate_static:
                dx, dy = offsets.get(pol, (0, 12))
                ax.annotate(
                    lab, (d.at[pol, "x"], d.at[pol, "H"]), textcoords="offset points", xytext=(dx, dy),
                    ha="center", fontsize=12.8, fontweight="bold", color="#2F3B52",
                )
        for pol, lab, col, filled, short in dynamic_list:
            ax.errorbar(
                d.at[pol, "x"], d.at[pol, "H"], xerr=d.at[pol, "x_sd"], yerr=d.at[pol, "H_sd"],
                fmt="D" if filled else "s", color=col, mfc=col if filled else "white", ms=9.0, mew=2.0,
                capsize=3.8, lw=1.5, label=lab, zorder=4,
            )
            if annotate_dynamic:
                dx, dy = offsets.get(pol, (0, 12))
                ax.annotate(
                    short, (d.at[pol, "x"], d.at[pol, "H"]), textcoords="offset points", xytext=(dx, dy),
                    ha="center", fontsize=12.4, fontweight="medium", color=col,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.9),
                )
        ax.axhline(0.0, color="#7A869A", lw=0.9, ls=":")
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=14.8)
        ax.set_xlabel("Smart-router DEX execution share (%)", fontsize=16.8)

    fig, (a, b) = plt.subplots(1, 2, figsize=(12.8, 6.4), gridspec_kw=dict(width_ratios=[1.0, 1.16]))
    _draw(
        a,
        {p for p, _ in static_list},
        False,
        {
            "static_1bps": (-2, -26),
            "static_100bps": (42, 4),
            "static_30bps": (36, 7),
            "static_15bps": (36, 14),
            "static_10bps": (34, 4),
            "static_5bps": (2, -35),
        },
    )
    a.set_xlim(-1.0, 35.5)
    a.set_ylim(-400, 3350)
    a.set_ylabel(r"Ordinary-LP hedged PnL $\Delta H^{\mathrm{ord}}$ (token-1)", fontsize=16.8)
    a.set_title("(a) Full static fee grid (1–100 bps)", fontsize=17.0, fontweight="bold")

    xlo, xhi, ylo, yhi = 5.0, 35.5, -115.0, 340.0
    a.add_patch(plt.Rectangle((xlo, ylo), xhi - xlo, yhi - ylo, fill=False, ec="#555", ls="--", lw=1.2))
    a.annotate(
        "zoomed in (b)", (xlo + 0.5 * (xhi - xlo), yhi),
        textcoords="offset points", xytext=(0, 8), ha="center", fontsize=12.5, color="#444",
    )

    offs_b = {
        "static_1bps": (6, -30),
        "static_5bps": (-32, 18),
        "static_10bps": (30, 8),
        "toxicity": (0, 38),
        "volatility_cex": (-28, 32),
        "volatility_dex": (2, 32),
        "matched_toxicity": (-42, -32),
        "matched_volatility_cex": (6, -46),
        "matched_volatility_dex": (-38, -38),
    }
    _draw(b, {"static_1bps", "static_5bps", "static_10bps"}, True, offs_b)
    b.set_xlim(xlo, xhi)
    b.set_ylim(ylo, yhi)
    b.set_title("(b) Low-fee region (1–10 bps & dynamic)", fontsize=17.0, fontweight="bold")

    leg_h, leg_l = b.get_legend_handles_labels()
    fig.legend(
        leg_h, leg_l, loc="lower center", ncol=3, fontsize=14.6,
        frameon=False, bbox_to_anchor=(0.5, -0.015), columnspacing=1.2, handletextpad=0.5,
    )
    fig.tight_layout(rect=(0, 0.165, 1, 1))
    _save_fig(fig, images_dir / "jedc_a05_joint_Model1")
    d[["H", "H_sd", "x", "x_sd"]].round(3).to_csv(tables_dir / "mechanism_a05_joint_frontier_Model1.csv")


def plot_a06b_figure(df_b: pd.DataFrame, gap_b: pd.DataFrame, images_dir: Path, matched_m1_bps: float) -> None:
    """Generate Figure 6 (jedc_a06b_noise_elasticity) on N=10 seeds, [3000,13000)."""
    sens_order = ["zero", "moderate", "strong"]
    x = np.arange(3)
    colors = ["#007C83", "#CA6726"]
    labels = ["Price-gap", f"Constant {matched_m1_bps:.2f} bps"]
    policies = ["toxicity", "matched_toxicity"]

    with plt.rc_context({
        "font.size": 16,
        "axes.titlesize": 17.5,
        "axes.labelsize": 16,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }):
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9))
        for ax, col_m, col_sd, title, ylabel in (
            (axes[0], "H", "H_sd", "(a) Ordinary-LP PnL", "Hedged PnL (token1)"),
            (
                axes[2], "noise_arrivals", "noise_arrivals_sd",
                "(c) Noise participation", "Noise arrivals\nin evaluation window",
            ),
        ):
            for pol, col, lab, mk in zip(policies, colors, labels, ("o", "s")):
                sub = df_b[df_b.policy == pol].set_index("sensitivity").loc[sens_order]
                ax.errorbar(
                    x, sub[col_m].to_numpy(), yerr=sub[col_sd].to_numpy(),
                    color=col, marker=mk, ms=8.5, lw=2.4, capsize=5, label=lab,
                )
            ax.set_title(title, loc="left", pad=14, fontweight="bold")
            ax.set_ylabel(ylabel)

        ax = axes[1]
        g = gap_b.set_index("sensitivity").loc[sens_order]
        ax.errorbar(x, g["gap_mean"], yerr=g["gap_sd"], color="#6551A4", marker="D", ms=8.5, lw=2.4, capsize=5)
        for i, sens in enumerate(sens_order):
            m_val = float(g.at[sens, "gap_mean"])
            sd_val = float(g.at[sens, "gap_sd"])
            ax.annotate(
                f"{m_val:+.1f}", (i, m_val + sd_val), xytext=(0, 8),
                textcoords="offset points", ha="center", color="#6551A4", fontweight="bold", fontsize=15.5,
            )
        ax.set_title("(b) Paired PnL advantage", loc="left", pad=14, fontweight="bold")
        ax.set_ylabel("Paired PnL gap\n(token1)")

        axes[0].axhline(0.0, color="#667085", ls="--", lw=1.0)
        axes[1].axhline(0.0, color="#667085", ls="--", lw=1.0)
        axes[0].set_ylim(-5, 172)
        axes[1].set_ylim(-14, 60)
        axes[2].set_ylim(0, 9100)

        for a in axes.flat:
            a.set_xticks(x, ["Inelastic", "Moderate", "Strong"])
            a.set_xlim(-0.25, 2.25)
            a.grid(axis="y", alpha=0.25)

        handles, leg_labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
            ncol=2, frameon=False, fontsize=16.5,
        )
        fig.subplots_adjust(left=0.07, right=0.99, top=0.77, bottom=0.15, wspace=0.46)
        _save_fig(fig, images_dir / "jedc_a06b_noise_elasticity")


def plot_a08_figure(archive_root: Path, images_dir: Path, matched_m1_bps: float) -> None:
    """Generate Figure 7a (jedc_a08_composition) on N=10 seeds, [3000,13000)."""
    s = pd.read_csv(archive_root / "reports" / "A08" / "summary.csv")
    q_pass_vals = [0.8, 0.6, 0.5, 0.4, 0.2]  # ascending active share: 20, 40, 50, 60, 80%
    active_pct = [int(round(100 * (1.0 - q))) for q in q_pass_vals]

    panels = [
        ("ordinary", "H_y", r"(a) Standing-LP $H$ (token1)", 1.0),
        ("all_lp", "H_y", r"(b) All-LP $H$ (token1)", 1.0),
        ("ordinary", "fee_flow_y", "(c) Standing-LP fees (token1)", 1.0),
        ("all_lp", "fee_flow_y", "(d) All-LP fees (token1)", 1.0),
        ("ordinary", "lvr_flow_residual_y", "(e) Standing-LP flow LVR (token1)", 1.0),
        ("ordinary", "smart_dex_share", "(f) Smart-router DEX share", 1.0),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.8))
    styles = [
        ("toxicity", "Price-gap dynamic fee", "#0072B2"),
        ("matched_toxicity", f"Constant fee ({matched_m1_bps:.2f} bps)", "#C44E00"),
    ]
    for ax, (cohort, metric, title, scale) in zip(axes.flat, panels):
        for pol, lab, col in styles:
            means, sds = [], []
            for qp in q_pass_vals:
                r = _one(
                    s[(s.passive_share == qp) & (s.policy == pol) & (s.cohort == cohort) & (s.metric == metric)],
                    f"A08 plot {qp}/{pol}/{cohort}/{metric}",
                )
                means.append(scale * float(r["mean"]))
                sds.append(scale * float(r["SD"]))
            ax.errorbar(
                active_pct, means, yerr=sds, fmt="o-", color=col, lw=2.2, ms=7.0, capsize=4.8, label=lab,
            )
        ax.set_title(title, fontsize=16.2, fontweight="bold")
        ax.set_xlabel("Active LP share (%)", fontsize=15.5)
        ax.set_xticks(active_pct)
        ax.tick_params(labelsize=14.2)
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=16.8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.072, 1, 1))
    _save_fig(fig, images_dir / "jedc_a08_composition")


def plot_a09_figure(archive_root: Path, inter_off_minus_on: Mapping[str, float], images_dir: Path) -> None:
    """Generate Figure 7b (jedc_a09_impact_contrasts) on N=10 seeds, [3000,13000)."""
    p = pd.read_csv(archive_root / "reports" / "A09" / "paired.csv")

    def imp_off_minus_on(pol: str, metric: str) -> Tuple[float, float]:
        # paired.csv stores second(1.0) - first(0.0); negate mean for Impact OFF - ON.
        r = _one(
            p[(p.axis == "impact_scale") & (p.policy == pol) & (p.cohort == "ordinary") & (p.metric == metric)],
            f"A09 impact {pol}/{metric}",
        )
        assert float(r["first"]) == 0.0 and float(r["second"]) == 1.0
        return -float(r["mean_difference"]), float(r["SD_difference"])

    def pol_gap(imp: float) -> Tuple[float, float]:
        r = _one(
            p[(p.axis == "policy") & (p.impact_scale == imp) & (p.cohort == "ordinary") & (p.metric == "H_y")],
            f"A09 gap imp={imp}",
        )
        return float(r["mean_difference"]), float(r["SD_difference"])

    fig, axes = plt.subplots(1, 4, figsize=(12.8, 4.7))
    col = "#0072B2"

    # (a) Standing-LP dH (Impact OFF - ON)
    m_pg, sd_pg = imp_off_minus_on("toxicity", "H_y")
    m_ct, sd_ct = imp_off_minus_on("matched_toxicity", "H_y")
    axes[0].errorbar([0, 1], [m_pg, m_ct], yerr=[sd_pg, sd_ct], fmt="o", color=col, ms=8.5, lw=2.2, capsize=5.8)
    axes[0].axhline(0.0, color="#475569", ls="--", lw=1.0)
    axes[0].set_xticks([0, 1], ["Price-gap", "Constant"])
    axes[0].set_xlim(-0.45, 1.45)
    axes[0].set_ylabel(r"Token1 (mean $\pm$ SD)", fontsize=15.8)
    axes[0].set_title("(a) Standing-LP $\\Delta H$\n(Impact OFF $-$ ON)", fontsize=15.6, fontweight="bold")

    # (b) Standing-LP dFee (Impact OFF - ON)
    f_pg, fsd_pg = imp_off_minus_on("toxicity", "fee_flow_y")
    f_ct, fsd_ct = imp_off_minus_on("matched_toxicity", "fee_flow_y")
    axes[1].errorbar([0, 1], [f_pg, f_ct], yerr=[fsd_pg, fsd_ct], fmt="o", color=col, ms=8.5, lw=2.2, capsize=5.8)
    axes[1].axhline(0.0, color="#475569", ls="--", lw=1.0)
    axes[1].set_xticks([0, 1], ["Price-gap", "Constant"])
    axes[1].set_xlim(-0.45, 1.45)
    axes[1].set_title("(b) Standing-LP $\\Delta\\mathrm{Fee}$\n(Impact OFF $-$ ON)", fontsize=15.6, fontweight="bold")

    # (c) Price-gap dH gain over constant fee
    g_on, gsd_on = pol_gap(1.0)
    g_off, gsd_off = pol_gap(0.0)
    axes[2].errorbar([0, 1], [g_on, g_off], yerr=[gsd_on, gsd_off], fmt="o", color=col, ms=8.5, lw=2.2, capsize=5.8)
    axes[2].axhline(0.0, color="#475569", ls="--", lw=1.0)
    axes[2].set_xticks([0, 1], ["Impact ON", "Impact OFF"])
    axes[2].set_xlim(-0.45, 1.45)
    axes[2].set_title("(c) Price-gap $\\Delta H$ gain\nover constant fee", fontsize=15.6, fontweight="bold")

    # (d) Interaction Delta G = G_OFF - G_ON
    dm = float(inter_off_minus_on["interaction_mean"])
    dsd = float(inter_off_minus_on["interaction_SD"])
    axes[3].errorbar([0], [dm], yerr=[dsd], fmt="o", color=col, ms=8.5, lw=2.2, capsize=5.8)
    axes[3].axhline(0.0, color="#475569", ls="--", lw=1.0)
    axes[3].set_xticks([0], [r"$\Delta G$ (OFF$-$ON)"])
    axes[3].set_xlim(-0.6, 0.6)
    axes[3].set_title(
        "(d) Interaction\n$\\Delta G = G_{\\mathrm{OFF}} - G_{\\mathrm{ON}}$",
        fontsize=15.6, fontweight="bold",
    )

    for ax in axes:
        ax.tick_params(labelsize=14.0)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, images_dir / "jedc_a09_impact_contrasts")


# --------------------------------------------------------------------------- Section 4.2 & 4.4 builders
SEC42_POLICY_LABELS = [
    ("static_1bps", "Static"),
    ("toxicity", "Price-gap"),
    ("volatility_dex", "Volatility (DEX)"),
    ("volatility_cex", "Volatility (CEX)"),
]

SEC42_MODEL_LABELS = [
    ("Model0", "Model~0"),
    ("Model1", "Model~1"),
    ("Model2", "Model~2"),
]


def build_sec42_tables(supp_root: Path) -> Tuple[pd.DataFrame, str, pd.DataFrame, str]:
    """Build Section 4.2 Table 3 (routing/fee summary) and Table 4 (arbitrage counts) from Feller N=10."""
    rep = supp_root / "reports"
    rt = pd.read_csv(rep / "sec42_routing_summary.csv")
    arb = pd.read_csv(rep / "sec42_arb_summary.csv")
    assert (rt["n"] == N_SEEDS).all(), "sec42 routing rows must have N=10"
    assert (arb["n"] == N_SEEDS).all(), "sec42 arb rows must have N=10"

    # --- Table 3: routing & fee summary ---
    rt_lines = [
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Fee mode} & \textbf{DEX share (\%)} & \textbf{Passive fees} & "
        r"\textbf{Active fees} & \textbf{Total fees} & \textbf{Avg.\ fee (bps)} \\",
        r"\midrule",
    ]
    for m_idx, (m_key, m_lab) in enumerate(SEC42_MODEL_LABELS):
        for p_key, p_lab in SEC42_POLICY_LABELS:
            r = _one(rt[(rt.model == m_key) & (rt.policy == p_key)], f"sec42 routing {m_key}/{p_key}")
            act_cell = (
                r"\multicolumn{1}{c}{--}"
                if m_key == "Model0"
                else pm(float(r.active_fees_mean), float(r.active_fees_SD), 2, sign=False)
            )
            fee_cell = (
                r"\(1.00\) (fixed)"
                if p_key == "static_1bps"
                else pm(float(r.avg_fee_bps_mean), float(r.avg_fee_bps_SD), 2, sign=False)
            )
            rt_lines.append(
                f"{m_lab} & {p_lab} & "
                f"{pm(float(r.dex_share_pct_mean), float(r.dex_share_pct_SD), 2, sign=False)} & "
                f"{pm(float(r.passive_fees_mean), float(r.passive_fees_SD), 2, sign=False)} & "
                f"{act_cell} & "
                f"{pm(float(r.total_fees_mean), float(r.total_fees_SD), 2, sign=False)} & "
                f"{fee_cell} \\\\"
            )
        if m_idx < len(SEC42_MODEL_LABELS) - 1:
            rt_lines.append(r"\midrule")
    rt_lines += [r"\bottomrule", r"\end{tabular}"]

    # --- Table 4: arbitrage counts ---
    arb_cols = [
        ("static_1bps", "Static"),
        ("volatility_dex", "Volatility (DEX)"),
        ("volatility_cex", "Volatility (CEX)"),
        ("toxicity", "Price-gap"),
    ]
    arb_lines = [
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Arbitrage outcome} & \textbf{Static} & "
        r"\textbf{Volatility (DEX)} & \textbf{Volatility (CEX)} & \textbf{Price-gap} \\",
        r"\midrule",
    ]
    for m_idx, (m_key, m_lab) in enumerate(SEC42_MODEL_LABELS):
        for outcome in ("Arb Exec", "No Arb", "Arb Rej"):
            dec = 2 if outcome == "Arb Rej" else 0
            cells = []
            for p_key, _ in arb_cols:
                r = _one(
                    arb[(arb.model == m_key) & (arb.policy == p_key) & (arb.outcome == outcome)],
                    f"sec42 arb {m_key}/{p_key}/{outcome}",
                )
                cells.append(pm(float(r["mean"]), float(r["SD"]), dec, sign=False))
            arb_lines.append(f"{m_lab} & {outcome} & " + " & ".join(cells) + r" \\")
        if m_idx < len(SEC42_MODEL_LABELS) - 1:
            arb_lines.append(r"\midrule")
    arb_lines += [r"\bottomrule", r"\end{tabular}"]

    return rt, "\n".join(rt_lines) + "\n", arb, "\n".join(arb_lines) + "\n"


def plot_sec42_heatmap_figure(supp_root: Path, images_dir: Path) -> None:
    """Generate Figure 4 (jedc_sec42_pnl_heatmap) on Feller N=10, post-burn-in [3000,13000)."""
    hm = pd.read_csv(supp_root / "reports" / "sec42_heatmap_summary.csv")
    cohorts = ["Smart Router", "Noise Trader", "Arbitrageur", "JIT", "Active LP", "Passive LP"]
    col_specs = [
        (m, p, f"M{m[-1]}\n{plab}")
        for m in ("Model0", "Model1", "Model2")
        for p, plab in (
            ("static_1bps", "static"),
            ("toxicity", "price-gap"),
            ("volatility_dex", "vol DEX"),
            ("volatility_cex", "vol CEX"),
        )
    ]

    means = np.full((len(cohorts), len(col_specs)), np.nan, dtype=float)
    sds = np.full((len(cohorts), len(col_specs)), np.nan, dtype=float)
    for r_i, coh in enumerate(cohorts):
        for c_i, (m, p, _) in enumerate(col_specs):
            row = _one(hm[(hm.model == m) & (hm.policy == p) & (hm.cohort == coh)], f"hm {m}/{p}/{coh}")
            if bool(row["active"]):
                means[r_i, c_i] = float(row["mean"])
                sds[r_i, c_i] = float(row["SD"])

    vmax = float(np.nanmax(np.abs(means)))
    vmax_round = math.ceil(vmax / 50.0) * 50.0
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad(color="#ffffff")
    norm = mcolors.TwoSlopeNorm(vmin=-vmax_round, vcenter=0.0, vmax=vmax_round)

    fig, ax = plt.subplots(figsize=(13.4, 6.5))
    masked = np.ma.masked_invalid(means)
    im = ax.imshow(masked, cmap=cmap, norm=norm, aspect="auto")

    for r_i in range(len(cohorts)):
        for c_i in range(len(col_specs)):
            val = means[r_i, c_i]
            if not np.isfinite(val):
                continue
            sd = sds[r_i, c_i]
            rgba = cmap(norm(val))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            txt_col = "#ffffff" if lum < 0.45 else "#111827"
            ax.text(
                c_i, r_i, f"{val:+.1f}\n±{sd:.1f}",
                ha="center", va="center", fontsize=11.0, fontweight="medium", color=txt_col,
            )

    ax.set_xticks(np.arange(len(col_specs)))
    ax.set_xticklabels([lbl for _, _, lbl in col_specs], fontsize=12.4)
    ax.set_yticks(np.arange(len(cohorts)))
    ax.set_yticklabels(cohorts, fontsize=14.0, fontweight="medium")
    ax.tick_params(length=0)

    # Subtle grid between cells and stronger dividers separating M0 / M1 / M2
    ax.set_xticks(np.arange(-0.5, len(col_specs), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(cohorts), 1), minor=True)
    ax.grid(which="minor", color="#e2e8f0", linestyle="-", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    for sep in (3.5, 7.5):
        ax.axvline(sep, color="#475569", lw=1.6, zorder=4)
    for spine in ax.spines.values():
        spine.set_edgecolor("#cbd5e1")
        spine.set_linewidth(0.9)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Mean post-burn-in hedged PnL (token-1)", fontsize=13.5, labelpad=8)
    cbar.ax.tick_params(labelsize=12.2)

    fig.tight_layout()
    _save_fig(fig, images_dir / "jedc_sec42_pnl_heatmap")


SEC44_STYLES = [
    ("static_1bps", "Static (1 bp)", "#111827", "-", "o"),
    ("toxicity", "Price-gap", "#D55E00", "--", "s"),
    ("volatility_cex", "Volatility (CEX)", "#0072B2", ":", "^"),
    ("volatility_dex", "Volatility (DEX)", "#009E73", "-.", "D"),
]


def plot_sec44_blocksize_figures(supp_root: Path, images_dir: Path) -> None:
    """Generate Figures 8 and 9 (Model 2 block-time sweep on Feller N=10, B in {2,4,5,6,8,12,16})."""
    rep = supp_root / "reports"
    df_r = pd.read_csv(rep / "sec44_blocksize_ratio_summary.csv")
    df_d = pd.read_csv(rep / "sec44_blocksize_dlvr_summary.csv")
    b_ticks = sorted(df_r["block_time"].unique().tolist())

    panels = [
        ("active", "Active LPs"),
        ("passive", "Passive LPs"),
        ("jiter", "Jiter (conditional)"),
    ]

    # --- Figure 8: Median R_t = dLVR / dFee vs block size B ---
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.0), sharex=True)
    for ax, (coh, title) in zip(axes, panels):
        for pol, lab, col, ls, mk in SEC44_STYLES:
            sub = df_r[(df_r.cohort == coh) & (df_r.policy == pol)].sort_values("block_time")
            bt = sub["block_time"].to_numpy(dtype=float)
            med = sub["median_R"].to_numpy(dtype=float)
            sm = sub["seed_median_mean"].to_numpy(dtype=float)
            sd = sub["seed_median_SD"].to_numpy(dtype=float)
            ax.plot(bt, med, color=col, ls=ls, marker=mk, ms=6.6, lw=2.4, label=lab, zorder=3)
            ax.fill_between(bt, sm - sd, sm + sd, color=col, alpha=0.13, lw=0, zorder=2)
        if coh != "jiter":
            ax.axhline(1.0, color="#475569", ls="--", lw=1.1, zorder=1)
        ax.axhline(0.0, color="#94a3b8", ls=":", lw=1.0, zorder=1)
        ax.set_title(title, fontsize=17.2, fontweight="bold")
        ax.set_xlabel(r"Block size $B$ (s)", fontsize=16.5)
        ax.set_xticks(b_ticks)
        ax.tick_params(axis="x", labelsize=14.0)
        ax.tick_params(axis="y", labelsize=14.5)
        ax.grid(True, alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel(r"Median $R_t = \Delta\mathrm{LVR}_t / \Delta F_t$", fontsize=16.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, frameon=False,
        fontsize=16.0, bbox_to_anchor=(0.5, 1.03), columnspacing=1.2, handletextpad=0.5,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    _save_fig(fig, images_dir / "jedc_sec44_blocksize_ratio")

    # --- Figure 9: Median per-block dLVR (x 10^3) vs block size B ---
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.0), sharex=True)
    for ax, (coh, title) in zip(axes, panels):
        for pol, lab, col, ls, mk in SEC44_STYLES:
            sub = df_d[(df_d.cohort == coh) & (df_d.policy == pol)].sort_values("block_time")
            bt = sub["block_time"].to_numpy(dtype=float)
            med = 1e3 * sub["median_dLVR"].to_numpy(dtype=float)
            sm = 1e3 * sub["seed_median_mean"].to_numpy(dtype=float)
            sd = 1e3 * sub["seed_median_SD"].to_numpy(dtype=float)
            ax.plot(bt, med, color=col, ls=ls, marker=mk, ms=6.6, lw=2.4, label=lab, zorder=3)
            ax.fill_between(bt, sm - sd, sm + sd, color=col, alpha=0.13, lw=0, zorder=2)
        ax.axhline(0.0, color="#475569", ls="--", lw=1.0, zorder=1)
        ax.set_title(title, fontsize=17.2, fontweight="bold")
        ax.set_xlabel(r"Block size $B$ (s)", fontsize=16.5)
        ax.set_xticks(b_ticks)
        ax.tick_params(axis="x", labelsize=14.0)
        ax.tick_params(axis="y", labelsize=14.5)
        ax.grid(True, alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel(r"Median $\Delta\mathrm{LVR}_t$ per block ($\times 10^{-3}$)", fontsize=16.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, frameon=False,
        fontsize=16.0, bbox_to_anchor=(0.5, 1.03), columnspacing=1.2, handletextpad=0.5,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    _save_fig(fig, images_dir / "jedc_sec44_blocksize_dlvr")


# --------------------------------------------------------------------------- Main orchestrator
def _write_table(tables_dir: Path, name: str, tex: str, df: pd.DataFrame) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
    df.to_csv(tables_dir / f"{name}.csv", index=False, quoting=csv.QUOTE_MINIMAL)


def build_all(
    archive_root: Path = DEFAULT_ARCHIVE,
    tables_dir: Path = DEFAULT_TABLES_DIR,
    images_dir: Path = DEFAULT_IMAGES_DIR,
    supp_root: Path = DEFAULT_SUPP_ARCHIVE,
) -> Dict[str, Any]:
    input_digests = verify_archive_integrity(archive_root)
    supp_info = verify_supplemental_integrity(supp_root)
    input_digests.update(supp_info["digests"])
    bench = load_benchmarks(archive_root)
    matched_m1_bps = 1e4 * float(bench["Model1"]["matched_fees"]["toxicity"])

    a05_df, a05_paired, a05_tex = build_a05_table(archive_root)
    a06_a, a06_b, a06_paired, a06b_gap, a06_tex = build_a06_table(archive_root, matched_m1_bps)
    a07_df, a07_tex = build_a07_table(archive_root, matched_m1_bps)
    a89_df, a09_inter, a89_tex = build_a08_a09_table(archive_root)
    a12_df, a12_tex = build_a12_table(archive_root, matched_m1_bps)
    rt42_df, rt42_tex, arb42_df, arb42_tex = build_sec42_tables(supp_root)

    _write_table(tables_dir, "mechanism_static_grid", a05_tex, a05_df)
    _write_table(
        tables_dir,
        "mechanism_demand",
        a06_tex,
        pd.concat([a06_a.assign(panel="A"), a06_b.assign(panel="B")], ignore_index=True),
    )
    _write_table(tables_dir, "mechanism_jit", a07_tex, a07_df)
    _write_table(tables_dir, "mechanism_composition_impact", a89_tex, a89_df)
    _write_table(tables_dir, "mechanism_a12_signal_correlations", a12_tex, a12_df)
    _write_table(tables_dir, "mechanism_sec42_routing", rt42_tex, rt42_df)
    _write_table(tables_dir, "mechanism_sec42_arb", arb42_tex, arb42_df)

    a05_paired.to_csv(tables_dir / "mechanism_a05_paired_vs_matched.csv", index=False)
    a06_paired.to_csv(tables_dir / "mechanism_a06_paired_vs_matched.csv", index=False)
    a06b_gap.to_csv(tables_dir / "mechanism_a06b_gap_vs_matched.csv", index=False)
    pd.DataFrame([a09_inter]).to_csv(tables_dir / "mechanism_a09_interaction.csv", index=False)

    micro_meta = plot_microstructure_figures(archive_root, tables_dir, images_dir)
    plot_a12_figure(archive_root, a12_df, images_dir, matched_m1_bps)
    plot_sec42_heatmap_figure(supp_root, images_dir)
    plot_a05_joint_figure(a05_df, tables_dir, images_dir)
    plot_a06b_figure(a06_b, a06b_gap, images_dir, matched_m1_bps)
    plot_a08_figure(archive_root, images_dir, matched_m1_bps)
    plot_a09_figure(archive_root, a09_inter, images_dir)
    plot_sec44_blocksize_figures(supp_root, images_dir)

    git_head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    output_files = [
        tables_dir / "mechanism_static_grid.tex",
        tables_dir / "mechanism_static_grid.csv",
        tables_dir / "mechanism_demand.tex",
        tables_dir / "mechanism_demand.csv",
        tables_dir / "mechanism_jit.tex",
        tables_dir / "mechanism_jit.csv",
        tables_dir / "mechanism_composition_impact.tex",
        tables_dir / "mechanism_composition_impact.csv",
        tables_dir / "mechanism_a12_signal_correlations.tex",
        tables_dir / "mechanism_a12_signal_correlations.csv",
        tables_dir / "mechanism_sec42_routing.tex",
        tables_dir / "mechanism_sec42_routing.csv",
        tables_dir / "mechanism_sec42_arb.tex",
        tables_dir / "mechanism_sec42_arb.csv",
        tables_dir / "mechanism_a05_joint_frontier_Model1.csv",
        tables_dir / "mechanism_a05_paired_vs_matched.csv",
        tables_dir / "mechanism_a06_paired_vs_matched.csv",
        tables_dir / "mechanism_a06b_gap_vs_matched.csv",
        tables_dir / "mechanism_a09_interaction.csv",
        tables_dir / "feller_microstructure_zoom_seed22001.csv",
    ]
    for stem in (
        "representative_static_price_large",
        "jedc_a12_microstructure_band_visibility",
        "microstructure_acf_static_vs_toxicity_large",
        "jedc_a12_signal_lvr_diagnostics",
        "jedc_sec42_pnl_heatmap",
        "jedc_a05_joint_Model1",
        "jedc_a06b_noise_elasticity",
        "jedc_a08_composition",
        "jedc_a09_impact_contrasts",
        "jedc_sec44_blocksize_ratio",
        "jedc_sec44_blocksize_dlvr",
    ):
        output_files.append(images_dir / f"{stem}.pdf")
        output_files.append(images_dir / f"{stem}.png")

    manifest = dict(
        schema="feller_paper_assets_v3_unified",
        git_head=git_head,
        archive_root=str(archive_root.relative_to(ROOT)) if archive_root.is_relative_to(ROOT) else str(archive_root),
        supp_root=str(supp_root.relative_to(ROOT)) if supp_root.is_relative_to(ROOT) else str(supp_root),
        supp_crosscheck=supp_info["crosscheck"],
        n_seeds=N_SEEDS,
        evaluation_seeds=EXPECTED_SEEDS,
        window=[3000, 13000],
        benchmarks_frozen=bench,
        microstructure=micro_meta,
        a09_interaction_off_minus_on=a09_inter,
        verified_inputs_count=len(input_digests),
        outputs={p.name: sha256_file(p) for p in output_files},
    )
    (tables_dir / "feller_paper_assets_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--supp-archive", type=Path, default=DEFAULT_SUPP_ARCHIVE)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    args = parser.parse_args()
    manifest = build_all(args.archive, args.tables_dir, args.images_dir, args.supp_archive)
    summary = dict(
        status="OK",
        outputs=len(manifest["outputs"]),
        microstructure=manifest["microstructure"],
        supp_crosscheck=manifest["supp_crosscheck"],
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
