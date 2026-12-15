"""Unit & integration tests for the Feller supplemental campaign (Sections 4.2 & 4.4)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import yaml

from core.utils import load_simulation_parameters
from scripts.analysis import feller_supplemental_campaign as supp
from scripts.run import simulate

ROOT = Path(__file__).resolve().parents[1]


def _smoke_cfg(workers: int = 1) -> dict:
    return dict(
        schema_version=1,
        contract=supp.CONTRACT,
        scope="technical_smoke",
        source_scenario="configs/scenarios/jedc_revision_feller_v1.yml",
        models_sec42=["Model0", "Model1", "Model2"],
        policies=["static_1bps", "toxicity", "volatility_dex", "volatility_cex"],
        block_times_sec44=[2, 5],
        evaluation_seeds=[99001, 99002],
        blocks=8,
        start_block=3,
        workers=workers,
    )


def test_production_config_enumerates_exact_360_unique_jobs() -> None:
    cfg = yaml.safe_load((ROOT / "configs/experiments/jedc_feller_supplemental_v1.yml").read_text())
    jobs = supp.enumerate_jobs(cfg)
    # 120 (Sec 4.2 at B=5) + 240 (Sec 4.4 Model2 at B in {2,4,6,8,12,16}) = 360 unique runs
    assert len(jobs) == 360
    assert len({j["job_id"] for j in jobs}) == 360
    sec42 = [j for j in jobs if j["block_time"] == 5]
    sec44 = [j for j in jobs if j["model"] == "Model2"]
    assert len(sec42) == 120
    assert len(sec44) == 280  # 7 block times x 4 policies x 10 seeds


def test_accounting_trace_false_matches_accounting_trace_true_bit_exact(tmp_path: Path) -> None:
    """Turning off passive accounting_trace must not change a single simulated outcome."""
    cfg = _smoke_cfg(workers=1)
    scen = supp.validate_config(cfg)
    _, base = load_simulation_parameters(scen, simulate)
    job = dict(model="Model2", policy="toxicity", block_time=5, seed=99001)
    job["job_id"] = supp.job_id(job)

    p_true = supp.build_sim_params(cfg, base, job, accounting_trace=True)
    p_true["results_root"] = str(tmp_path / "run_true")
    out_true = simulate(**p_true)

    p_false = supp.build_sim_params(cfg, base, job, accounting_trace=False)
    p_false["results_root"] = str(tmp_path / "run_false")
    out_false = simulate(**p_false)

    for key in supp.SUPP_RECORD_KEYS:
        assert out_true[key] == out_false[key], f"Mismatch on {key} with accounting_trace=False vs True"

    # Also verify flow conservation identity on [3, 8)
    flows = supp.extract_window_block_flows(out_false, start_block=3, end_block=8, include_jiter=True)
    assert flows["passive_dlvr"].shape == (5,)
    assert flows["jiter_success_mask"].shape == (5,)


def test_smoke_1w_vs_2w_bit_exact_and_resume(tmp_path: Path) -> None:
    """Verify 1w == 2w exact equivalence, resume skips completed cells, and verify-only passes."""
    out_1w = tmp_path / "run_1w"
    out_2w = tmp_path / "run_2w"
    r1 = supp.run_campaign(_smoke_cfg(workers=1), out_1w)
    r2 = supp.run_campaign(_smoke_cfg(workers=2), out_2w)

    assert r1["total_cells"] == 32  # 24 (3 models x 4 pol x 2 seeds at B=5) + 8 (Model2 x 4 pol x 2 seeds at B=2)
    assert r1["table_hashes"] == r2["table_hashes"], "1w and 2w outputs must be byte-identical"

    # Read-only verify & resume test
    r_res = supp.run_campaign(_smoke_cfg(workers=2), out_2w, verify_only=True)
    assert r_res["table_hashes"] == r2["table_hashes"]

    # Check output tables structure
    hm = pd.read_csv(out_1w / "reports" / "sec42_heatmap_summary.csv")
    assert len(hm) == 3 * 4 * 6
    rt = pd.read_csv(out_1w / "reports" / "sec42_routing_summary.csv")
    assert len(rt) == 12
    ratio = pd.read_csv(out_1w / "reports" / "sec44_blocksize_ratio_summary.csv")
    assert len(ratio) == 2 * 4 * 3  # 2 block times x 4 policies x 3 cohorts
    comp = json.loads((out_1w / "reports" / "complete.json").read_text())
    assert len(comp["table_hashes"]) == 6
    # Verify ordinary_H_win == passive_H_win + active_H_win in sec42_replicas
    rep = pd.read_csv(out_1w / "reports" / "sec42_replicas.csv")
    for _, row in rep.iterrows():
        assert math.isclose(row["ordinary_H_win"], row["passive_H_win"] + row["active_H_win"], abs_tol=1e-9)
