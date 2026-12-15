"""Three-panel A06b paper comparison from retained CSVs; no simulations.

H: ordinary-LP hedged PnL, token1, blocks [3000,13000).
Bars show sample SD (ddof=1), including paired seed differences for the H gap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "abm_results/scenarios/jedc_revision_A06b_elastic"
ANALYSIS = BASE / "analysis_long_13000_3000_v1"
RAW = BASE / "long_13000_3000_10workers_v1"
SENS = ["zero", "half_at_10bps", "tenth_at_10bps"]
POLICIES = ["toxicity", "matched_toxicity"]
METRICS = ["H_y", "noise_arrivals", "smart_dex_share"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load():
    """Authenticate cached inputs and reconstruct plotted statistics independently."""
    manifest = json.loads((ANALYSIS / "analysis_manifest.json").read_text())
    for path, expected in [
        (ANALYSIS / "ordinary_levels.csv", manifest["outputs"]["ordinary_levels.csv"]),
        (ANALYSIS / "paired_contrasts.csv", manifest["outputs"]["paired_contrasts.csv"]),
        (RAW / "replicas.csv", manifest["input_tables"]["replicas.csv"]),
    ]:
        assert sha(path) == expected, f"Input digest mismatch: {path}"
    levels = pd.read_csv(ANALYSIS / "ordinary_levels.csv").set_index(["policy", "sensitivity"])
    pairs = pd.read_csv(ANALYSIS / "paired_contrasts.csv")
    raw = pd.read_csv(RAW / "replicas.csv")
    raw = raw[(raw.cohort == "ordinary") & (raw.estimator == "analysis_window")
              & raw.policy.isin(POLICIES)].copy()
    assert len(raw) == 18 and not raw.duplicated(["policy", "sensitivity", "seed"]).any()
    assert set(raw.seed) == {1201, 1202, 1203}
    assert (raw.start_block == 3000).all() and (raw.end_block_exclusive == 13000).all()
    assert set(raw.model) == {"Model1"} and set(raw.numeraire) == {"token1"}
    for policy in POLICIES:
        for sensitivity in SENS:
            cell = raw[(raw.policy == policy) & (raw.sensitivity == sensitivity)]
            assert len(cell) == 3
            for metric in METRICS:
                row = levels.loc[(policy, sensitivity)]
                assert row[f"{metric}_n"] == 3
                np.testing.assert_allclose(
                    [cell[metric].mean(), cell[metric].std(ddof=1)],
                    [row[f"{metric}_mean"], row[f"{metric}_SD"]], rtol=1e-10, atol=1e-10)
    gaps = []
    for sensitivity in SENS:
        cell = raw[raw.sensitivity == sensitivity].pivot(index="seed", columns="policy", values="H_y")
        g = cell.toxicity - cell.matched_toxicity
        row = pairs[(pairs.cohort == "ordinary") & (pairs.metric == "H_y")
                    & (pairs.reference_policy == "matched_toxicity") & (pairs.sensitivity == sensitivity)]
        assert len(row) == 1
        np.testing.assert_allclose([g.mean(), g.std(ddof=1)], row[["G_mean", "G_SD"]].iloc[0], atol=1e-10)
        assert (g > 0).all()
        gaps.append(dict(sensitivity=sensitivity, mean=g.mean(), SD=g.std(ddof=1)))
    return levels, pd.DataFrame(gaps), raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory; existing paths are rejected")
    args = parser.parse_args()
    levels, gaps, raw = load()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.size": 18, "axes.titlesize": 19, "axes.labelsize": 18,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "white", "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    x = np.arange(3)
    colors = ["#007C83", "#CA6726"]
    labels = ["Price-gap", "Constant 5.5722 bps"]
    panels = [(axes[0], "H_y", 1, "(a) Ordinary-LP PnL", "Hedged PnL (token1)"),
              (axes[2], "noise_arrivals", 1, "(c) Noise participation", "Noise arrivals\nin evaluation window")]
    export = []
    for ax, metric, factor, title, ylabel in panels:
        for policy, color, label, marker in zip(POLICIES, colors, labels, ["o", "s"]):
            rows = levels.loc[policy].loc[SENS]
            means = rows[f"{metric}_mean"].to_numpy() * factor
            sds = rows[f"{metric}_SD"].to_numpy() * factor
            ax.errorbar(x, means, yerr=sds, color=color, marker=marker, ms=8,
                        lw=2.3, capsize=5, label=label)
            for i, (mean, sd) in enumerate(zip(means, sds)):
                export.append(dict(panel=title, policy=policy, sensitivity=SENS[i],
                                   metric=metric, mean=mean, SD=sd, n=3))
        ax.set_title(title, loc="left", pad=16, fontweight="bold")
        ax.set_ylabel(ylabel)
    ax = axes[1]
    ax.errorbar(x, gaps["mean"], yerr=gaps.SD, color="#6551A4", marker="D", ms=8, lw=2.3, capsize=5)
    for i, row in gaps.iterrows():
        ax.annotate(f"{row['mean']:.1f}", (i, row['mean'] + row.SD), xytext=(0, 9),
                    textcoords="offset points", ha="center", color="#6551A4", fontweight="bold")
        export.append(dict(panel="b", policy="price-gap minus constant", sensitivity=row.sensitivity,
                           metric="paired_H_gap", mean=row['mean'], SD=row.SD, n=3))
    ax.set_title("(b) Paired PnL advantage", loc="left", pad=16, fontweight="bold")
    ax.set_ylabel("Paired PnL gap\n(token1)")
    axes[0].axhline(0, color="#667085", ls="--", lw=1)
    axes[1].axhline(0, color="#667085", ls="--", lw=1)
    axes[1].set_ylim(-5, 125)
    axes[2].set_ylim(0, 9000)
    for ax in axes.flat:
        ax.set_xticks(x, ["Inelastic", "Moderate", "Strong"])
        ax.set_xlim(-0.2, 2.2)
        ax.grid(axis="y", alpha=0.22)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.76, bottom=0.15, wspace=0.52)
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"noise_elastico_vs_non_elastico.{ext}", dpi=220)
    plt.close(fig)
    pd.DataFrame(export).to_csv(out / "plotted_statistics.csv", index=False)
    raw.to_csv(out / "plotted_seed_inputs.csv", index=False)
    config = ROOT / "configs/experiments/jedc_A06b_elastic_long_v1.yml"
    shutil.copy2(config, out / "config_snapshot.yml")
    shutil.copy2(__file__, out / "plot_noise_elasticity.py")
    metadata = dict(seeds=[1201, 1202, 1203], window=[3000, 13000], simulations_run=False,
                    git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    scope="Three-panel paper figure; two policies, no static-frontier claim",
                    checks="Input hashes; 18 seed rows; 18 marginal mean/SD pairs; 3 paired H mean/SD pairs",
                    versions=dict(matplotlib=matplotlib.__version__, pandas=pd.__version__, numpy=np.__version__),
                    inputs={str(p.relative_to(ROOT)): sha(p) for p in [
                        ANALYSIS / "analysis_manifest.json", ANALYSIS / "ordinary_levels.csv",
                        ANALYSIS / "paired_contrasts.csv", RAW / "replicas.csv", config]},
                    outputs={p.name: sha(p) for p in out.iterdir() if p.is_file()})
    (out / "figure_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(dict(output=str(out), checks="PASS", H_gap=gaps.to_dict("records")), indent=2))


if __name__ == "__main__":
    main()
