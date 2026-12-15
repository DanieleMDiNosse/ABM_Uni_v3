"""Tests for the Feller v2_32w (N=10) paper table and figure generator."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd
import pytest

from scripts.analysis import build_feller_paper_assets as assets

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = assets.DEFAULT_ARCHIVE
SUPP_ARCHIVE = assets.DEFAULT_SUPP_ARCHIVE


@pytest.mark.skipif(
    not (ARCHIVE.exists() and SUPP_ARCHIVE.exists()),
    reason="Feller v2_32w or supplemental archive not present",
)
def test_build_feller_paper_assets_end_to_end(tmp_path: Path) -> None:
    tables_dir = tmp_path / "tables"
    images_dir = tmp_path / "images"
    manifest = assets.build_all(ARCHIVE, tables_dir, images_dir, SUPP_ARCHIVE)

    assert manifest["n_seeds"] == 10
    assert manifest["window"] == [3000, 13000]
    assert manifest["verified_inputs_count"] >= 76
    assert manifest["supp_crosscheck"]["checked_cells"] == 90
    assert manifest["supp_crosscheck"]["exact_max_err"] < 1e-9

    # Check every table + figure output exists and is non-empty
    for fname in manifest["outputs"]:
        if fname.endswith((".tex", ".csv")):
            p = tables_dir / fname
        else:
            p = images_dir / fname
        assert p.exists() and p.stat().st_size > 100, f"Missing/empty output {p}"

    # Reconcile generated tables against p4_summary.json
    p4 = json.loads((ARCHIVE / "p4_analysis" / "p4_summary.json").read_text(encoding="utf-8"))

    # A05-E Model1 toxicity vs matched
    a05 = pd.read_csv(tables_dir / "mechanism_static_grid.csv")
    tox = a05[(a05.model == "Model1") & (a05.policy == "toxicity")].iloc[0]
    mat = a05[(a05.model == "Model1") & (a05.policy == "matched_toxicity")].iloc[0]
    p4_pair = [r for r in p4["a05e"]["paired"] if r["model"] == "Model1" and r["dynamic"] == "toxicity"][0]
    assert math.isclose(tox["H"] - mat["H"], p4_pair["dH"]["mean"], abs_tol=1e-9)
    assert math.isclose(tox["fee"] - tox["lvr"], tox["H"], abs_tol=1e-9)

    # Reconcile Section 4.2 routing table against Section 4.3 A05-E & A07
    rt42 = pd.read_csv(tables_dir / "mechanism_sec42_routing.csv")
    rt_m1_tox = rt42[(rt42.model == "Model1") & (rt42.policy == "toxicity")].iloc[0]
    assert math.isclose(rt_m1_tox["dex_share_pct_mean"], tox["dex_share_pct"], abs_tol=1e-9)
    assert math.isclose(rt_m1_tox["avg_fee_bps_mean"], tox["fee_bps"], abs_tol=1e-9)

    # A07 JIT erosion & smart DEX share preservation
    a07 = pd.read_csv(tables_dir / "mechanism_jit.csv").set_index("policy")
    g_off = a07.at["toxicity", "H_off"] - a07.at["matched_toxicity", "H_off"]
    g_on = a07.at["toxicity", "H_on"] - a07.at["matched_toxicity", "H_on"]
    p4_a07_mat = [r for r in p4["a07"]["contrasts"] if r["reference"] == "matched_toxicity"][0]
    assert math.isclose(g_off, p4_a07_mat["G_off"]["mean"], abs_tol=1e-9)
    assert math.isclose(g_on, p4_a07_mat["G_on"]["mean"], abs_tol=1e-9)
    assert a07.at["toxicity", "dex_share_on"] > 2.0 * a07.at["matched_toxicity", "dex_share_on"]

    rt_m2_tox = rt42[(rt42.model == "Model2") & (rt42.policy == "toxicity")].iloc[0]
    assert math.isclose(rt_m2_tox["dex_share_pct_mean"], a07.at["toxicity", "dex_share_on"], abs_tol=1e-9)

    # A09 interaction sign check: G_OFF - G_ON = -0.125
    inter = pd.read_csv(tables_dir / "mechanism_a09_interaction.csv").iloc[0]
    assert math.isclose(inter["interaction_mean"], p4["a09"]["D_off_minus_on"]["mean"], abs_tol=1e-9)
    assert math.isclose(inter["interaction_SD"], p4["a09"]["D_off_minus_on"]["sd"], abs_tol=1e-9)

    # A12 correlations match p4_summary.json
    a12 = pd.read_csv(tables_dir / "mechanism_a12_signal_correlations.csv").set_index("policy")
    p4_corr = {(r["policy"], r["signal"]): r for r in p4["a12"]["correlations"]}
    p4_mat_r = p4_corr["matched_toxicity", "excess_gap_lvr"]["pearson"]["mean"]
    p4_tox_r = p4_corr["toxicity", "excess_gap_lvr"]["pearson"]["mean"]
    assert math.isclose(a12.at["matched_toxicity", "r_exc"], p4_mat_r, abs_tol=1e-9)
    assert math.isclose(a12.at["toxicity", "r_exc"], p4_tox_r, abs_tol=1e-9)

    # No stale historical 5.57 / 5.6 bps label in generated LaTeX tables
    for tex_file in tables_dir.glob("mechanism_*.tex"):
        txt = tex_file.read_text(encoding="utf-8")
        assert "5.57" not in txt and "$5.6$" not in txt, f"Stale matched fee in {tex_file.name}"
        if tex_file.name in ("mechanism_demand.tex", "mechanism_jit.tex", "mechanism_a12_signal_correlations.tex"):
            assert "4.52" in txt, f"Expected 4.52 bps label in {tex_file.name}"


def test_verify_archive_integrity_detects_tampering(tmp_path: Path) -> None:
    """Integrity verifier must raise if any report CSV hash mismatches complete.json."""
    stage_dir = tmp_path / "reports" / "A05-E"
    stage_dir.mkdir(parents=True)
    csv_path = stage_dir / "summary.csv"
    csv_path.write_text("col\n1\n", encoding="utf-8")
    (stage_dir / "complete.json").write_text(
        json.dumps({"table_hashes": {"summary.csv": "0" * 64}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        assets.verify_archive_integrity(tmp_path)


def _active_latex_text(raw: str) -> str:
    """Strip LaTeX comment lines and \\iffalse ... \\fi blocks to inspect active manuscript text."""
    out: list[str] = []
    in_iffalse = False
    for line in raw.splitlines():
        s = line.strip()
        if s.startswith("%"):
            continue
        if s == r"\iffalse":
            in_iffalse = True
            continue
        if in_iffalse:
            if s == r"\fi":
                in_iffalse = False
            continue
        out.append(re.sub(r"(?<!\\)%.*$", "", line))
    return "\n".join(out)


def test_manuscript_and_response_letter_synchronized_to_feller_v2() -> None:
    """Verify paper/ABM_paper.tex (unified Feller, zero historical/legacy disclaimers) and response letter."""
    tex_raw = (ROOT / "paper" / "ABM_paper.tex").read_text(encoding="utf-8")
    tex = _active_latex_text(tex_raw)
    resp = (ROOT / "docs" / "jedc_response_to_reviewers.md").read_text(encoding="utf-8")

    stale_tex_tokens = [
        "5.5722", "5.57", "60.06", "159.89", "159.9", "103.18", "103.2",
        "56.7", "129.5", "216.55", "142.37", "86.887", "N=3",
        "5222", "-0.458", "-0.024", "0.633", "0.012",
        # Zero historical / legacy non-Feller "travel diary" disclaimers anywhere in paper/ABM_paper.tex
        "historical exploratory", "legacy non-Feller", "original-submission exploratory",
        "original submission", "100-seed", "50-seed", "100 seeds", "50 runs",
        "images/analysis/png/pnl_heatmap.png",
        "model2_blocksize_ratio_combined.pdf",
        "model2_delta_lvr_blocksize_combined.pdf",
        "9020", "8696", "8680",
        # Never cite internal analysis script paths or code identifiers in manuscript captions/text
        "scripts/analysis", "build_feller_paper_assets", "generated by \\texttt{",
        "indexed_v1", "ddof", "seed 22001", "qe-m/128", "feller-satisfying", "feller-capped",
    ]
    for tok in stale_tex_tokens:
        assert tok.lower() not in tex.lower(), f"Stale/legacy token {tok!r} found in active paper/ABM_paper.tex"

    # Feller condition should only be discussed in the Reference Market (CEX) section
    cex_start = tex.index(r"\subsection{Reference Market (CEX)}")
    cex_end = tex.index(r"\subsection{LVR and PnL Accounting}")
    tex_outside_cex = tex[:cex_start] + tex[cex_end:]
    assert "feller" not in tex_outside_cex.lower(), (
        "Feller condition should only be stated in the Reference Market (CEX) section"
    )

    stale_resp_tokens = [
        "5.5722", "5.57", "60.06", "159.89", "103.18", "129.51", "216.55",
        "142.37", "86.887", "seeds 610", "seeds 710", "1010–1012",
        "three independent simulation seeds", "Three seeds per long-run",
        "0.633 ± 0.085", "0.012 ± 0.071", "51.228", "20.459",
        "(historical exploratory baseline)", "(historical exploratory sweep)",
        "historical original-submission benchmarks",
    ]
    for tok in stale_resp_tokens:
        assert tok not in resp, f"Stale historical token {tok!r} found in docs/jedc_response_to_reviewers.md"

    required_tex_tokens = [
        "4.52", "133.8", "109.7", "24.1", "98.3", "27.8", "13.1",
        "1.10", "0.573", "0.078", "116.6", "209.7", "106.0",
        "-0.473", "-0.031", "N=10",
        "mechanism_a12_signal_correlations.tex",
        "mechanism_sec42_routing.tex",
        "mechanism_sec42_arb.tex",
        "images/jedc_sec42_pnl_heatmap.pdf",
        "images/jedc_sec44_blocksize_ratio.pdf",
        "images/jedc_sec44_blocksize_dlvr.pdf",
    ]
    for tok in required_tex_tokens:
        assert tok in tex, f"Expected unified Feller N=10 token {tok!r} missing from paper/ABM_paper.tex"

    required_resp_tokens = [
        "4.5182", "133.81", "109.74", "24.08", "98.34%", "27.83%", "13.14%",
        "1.10", "0.573", "0.078", "116.6%", "209.65", "106.01", "22001–22010",
        "360 unique supplemental runs",
    ]
    for tok in required_resp_tokens:
        assert tok in resp, f"Expected Feller N=10 token {tok!r} missing from docs/jedc_response_to_reviewers.md"

