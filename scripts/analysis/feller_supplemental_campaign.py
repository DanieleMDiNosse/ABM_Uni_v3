"""Resumable, SHA-256-verified Feller supplemental campaign for Sections 4.2 and 4.4.

Scientific claim:
Generates all Section 4.2 cross-scenario summaries (Model0/Model1/Model2 across
{static_1bps, toxicity, volatility_dex, volatility_cex} at B=5, N=10 seeds) and
all Section 4.4 Model2 block-time sweep distributions (B in {2,4,5,6,8,12,16},
N=10 seeds) under the exact same Feller-satisfying Heston specification
(2*kappa*theta/sigma_v^2 = 1.10, rho=0, mu=0, QE-M/128, indexed_v1, seeds
22001..22010, post-burn-in window [3000,13000)) as the main revision campaign.

Usage:
    python -m scripts.analysis.feller_supplemental_campaign \
        --config configs/experiments/jedc_feller_supplemental_v1.yml \
        --output <results_dir> [--verify-only]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from core.utils import load_simulation_parameters
from scripts.analysis import benchmark_fees as b
from scripts.analysis import revision_design as rd
from scripts.run import simulate

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = "feller_supplemental_v1"
EVALUATION_SEEDS = list(range(22001, 22011))
VALID_MODELS = ("Model0", "Model1", "Model2")
VALID_POLICIES = ("static_1bps", "toxicity", "volatility_dex", "volatility_cex")
MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "Model0": dict(passive_lp_share=1.0, p_jit=0.0, N_jit=0),
    "Model1": dict(passive_lp_share=0.5, p_jit=0.0, N_jit=0),
    "Model2": dict(passive_lp_share=0.5, p_jit=1.0, N_jit=3),
}

SUPP_RECORD_KEYS: List[str] = sorted(
    {
        "CEX_price",
        "fee_series",
        "fee_x_to_y_series",
        "fee_y_to_x_series",
        "lp_pnl_passive",
        "lp_pnl_active",
        "lp_pnl_total",
        "jiter_pnl_series",
        "jiter_flash_fee_paid_series",
        "jiter_activity_cum",
        "lp_fees0_earned_passive_series",
        "lp_fees1_earned_passive_series",
        "lp_fees0_earned_active_series",
        "lp_fees1_earned_active_series",
        "jiter_fees0_earned_series",
        "jiter_fees1_earned_series",
        "arb_pnl_cum",
        "noise_trader_pnl_cum",
        "smart_router_pnl_cum",
        "smart_router_dex_exec_count",
        "smart_router_cex_exec_count",
        "total_arb_swaps",
        "arb_no_op_in_band",
        "arb_swaps_rejected_profitability",
        "total_jit_trades_executed",
        "total_noise_trader_swaps",
        "total_smart_router_swaps",
    }
)


def _worker_init() -> None:
    for var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True, allow_nan=False)
            fh.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = list(rows[0].keys())
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".csv")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


# --------------------------------------------------------------------------- Design & parameters
def validate_config(cfg: Mapping[str, Any]) -> Path:
    required = {
        "schema_version",
        "contract",
        "scope",
        "source_scenario",
        "models_sec42",
        "policies",
        "block_times_sec44",
        "evaluation_seeds",
        "blocks",
        "start_block",
        "workers",
    }
    if not isinstance(cfg, dict) or set(cfg) != required:
        raise ValueError(f"Config keys mismatch: expected {sorted(required)}")
    if cfg["schema_version"] != 1 or cfg["contract"] != CONTRACT:
        raise ValueError("Unsupported schema_version or contract")
    if tuple(cfg["models_sec42"]) != VALID_MODELS:
        raise ValueError("models_sec42 must equal [Model0, Model1, Model2]")
    if tuple(cfg["policies"]) != VALID_POLICIES:
        raise ValueError(f"policies must equal {list(VALID_POLICIES)}")
    btimes = cfg["block_times_sec44"]
    if not isinstance(btimes, list) or not btimes or any(type(x) is not int or x < 1 for x in btimes):
        raise ValueError("block_times_sec44 must be positive integers")
    if 5 not in btimes or len(set(btimes)) != len(btimes):
        raise ValueError("block_times_sec44 must be unique integers containing 5")
    seeds = cfg["evaluation_seeds"]
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("evaluation_seeds must be non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate seeds in evaluation_seeds")
    if any(type(cfg[k]) is not int for k in ("blocks", "start_block", "workers")):
        raise ValueError("blocks, start_block, workers must be integers")
    if not (1 <= cfg["start_block"] < cfg["blocks"]) or not (1 <= cfg["workers"] <= 64):
        raise ValueError("Invalid blocks/start_block/workers")
    if cfg["scope"] == "long_13000_3000_supp_32w":
        if (cfg["blocks"], cfg["start_block"], cfg["workers"]) != (13000, 3000, 32):
            raise ValueError("Production scope requires T=13000, start=3000, workers=32")
        if seeds != EVALUATION_SEEDS:
            raise ValueError("Production scope requires evaluation_seeds 22001..22010")
    elif cfg["scope"] == "technical_smoke":
        if cfg["blocks"] > 40 or set(seeds) & set(EVALUATION_SEEDS):
            raise ValueError("technical_smoke requires blocks <= 40 and non-production seeds")
    else:
        raise ValueError(f"Unsupported scope: {cfg['scope']}")

    scen_path = (ROOT / cfg["source_scenario"]).resolve()
    if not scen_path.is_relative_to(ROOT.resolve()) or not scen_path.is_file():
        raise ValueError("source_scenario must be a valid relative path inside repo")
    _, base = load_simulation_parameters(scen_path, simulate)
    rd._check_base(base)
    return scen_path


def enumerate_jobs(cfg: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Build deterministic, deduplicated canonical job list for Section 4.2 and Section 4.4."""
    validate_config(cfg)
    raw_jobs: List[Dict[str, Any]] = []
    # Part A: Section 4.2 (B=5, Model0/Model1/Model2)
    for model in cfg["models_sec42"]:
        for pol in cfg["policies"]:
            for seed in cfg["evaluation_seeds"]:
                raw_jobs.append(dict(model=model, policy=pol, block_time=5, seed=seed))
    # Part B: Section 4.4 (Model2, all B in block_times_sec44; B=5 deduplicates with Part A)
    for bt in cfg["block_times_sec44"]:
        for pol in cfg["policies"]:
            for seed in cfg["evaluation_seeds"]:
                raw_jobs.append(dict(model="Model2", policy=pol, block_time=bt, seed=seed))

    by_id: Dict[str, Dict[str, Any]] = {}
    for job in raw_jobs:
        jid = job_id(job)
        by_id[jid] = job | {"job_id": jid}
    # Execute heavier (larger block_time) jobs first to minimize straggler tail on 32 workers
    return sorted(by_id.values(), key=lambda j: (-j["block_time"], j["model"], j["policy"], j["seed"]))


def job_id(job: Mapping[str, Any]) -> str:
    canonical = {k: job[k] for k in ("model", "policy", "block_time", "seed")}
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def build_sim_params(
    cfg: Mapping[str, Any],
    base: Mapping[str, Any],
    job: Mapping[str, Any],
    *,
    accounting_trace: bool = False,
) -> Dict[str, Any]:
    """Construct exact simulate() kwargs matching revision_design.parameters() bit-for-bit."""
    model = str(job["model"])
    pol = str(job["policy"])
    seed = int(job["seed"])
    bt = int(job["block_time"])
    mspec = MODEL_SPECS[model]

    if pol.startswith("static_"):
        fee_overrides = b.static_overrides(int(pol[7:-3]))
    else:
        fee_overrides = dict(fee_mode=pol)

    params = deepcopy(dict(base))
    params.update(
        config_name="jedc_revision_feller_v1",
        T=int(cfg["blocks"]),
        skip_step=int(cfg["start_block"]),
        block_time=bt,
        seed=seed,
        smart_trades_per_second=0.16,
        noise_trades_per_second=0.16,
        passive_lp_share=mspec["passive_lp_share"],
        p_jit=mspec["p_jit"],
        N_jit=mspec["N_jit"],
        liquidity_perc_jit=0.9,
        jit_flash_loan_fee=0.0001,
        flash_loan_fee=0.0001,
        external_impact_scale=1.0,
        noise_fee_kappa=0.0,
        rng_protocol="indexed_v1",
        rng_trace=False,
        accounting_trace=accounting_trace,
        light_mode=False,
        record_keys=list(SUPP_RECORD_KEYS),
        verbose=False,
        visualize=False,
        liquidity_for_gif=False,
    )
    params.update(fee_overrides)
    return params


# --------------------------------------------------------------------------- Per-block flows
def extract_window_block_flows(
    out: Mapping[str, Any],
    *,
    start_block: int,
    end_block: int,
    include_jiter: bool,
    eps: float = 1e-18,
) -> Dict[str, np.ndarray]:
    """Compute exact per-block fee flow, ΔH, ΔLVR, and R = ΔLVR/ΔFee over [start_block, end_block).

    At block t in [start_block, end_block) (10,000 blocks for [3000, 13000)):
      ΔFee_t   = (f0[t] - f0[t-1]) * m[t] + (f1[t] - f1[t-1])
      ΔH_t     = H[t] - H[t-1]
      ΔFlash_t = flash[t] - flash[t-1]  (for jiter; 0 for passive/active)
      ΔLVR_t   = ΔFee_t - (ΔH_t + ΔFlash_t)
      R_t      = ΔLVR_t / ΔFee_t  (NaN if ΔFee_t <= eps)
    """
    if start_block < 1 or end_block <= start_block:
        raise ValueError(f"Invalid window [{start_block}, {end_block})")
    m = np.asarray(out["CEX_price"], dtype=float)
    if len(m) != end_block:
        raise ValueError(f"Expected series length {end_block}, got {len(m)}")

    s0 = start_block - 1
    m_t = m[start_block:end_block]
    result: Dict[str, np.ndarray] = {}

    cohort_map: List[Tuple[str, str, str, str, Optional[str]]] = [
        ("passive", "lp_fees0_earned_passive_series", "lp_fees1_earned_passive_series", "lp_pnl_passive", None),
        ("active", "lp_fees0_earned_active_series", "lp_fees1_earned_active_series", "lp_pnl_active", None),
    ]
    if include_jiter:
        cohort_map.append(
            (
                "jiter",
                "jiter_fees0_earned_series",
                "jiter_fees1_earned_series",
                "jiter_pnl_series",
                "jiter_flash_fee_paid_series",
            )
        )

    for cname, k0, k1, kpnl, kflash in cohort_map:
        f0 = np.asarray(out[k0], dtype=float)
        f1 = np.asarray(out[k1], dtype=float)
        pnl = np.asarray(out[kpnl], dtype=float)
        df0 = np.diff(f0[s0:end_block])
        df1 = np.diff(f1[s0:end_block])
        dfee = df0 * m_t + df1
        dh = np.diff(pnl[s0:end_block])
        if kflash is not None:
            fl = np.asarray(out[kflash], dtype=float)
            dflash = np.diff(fl[s0:end_block])
        else:
            dflash = np.zeros_like(dh)
        dlvr = dfee - (dh + dflash)
        ratio = np.full_like(dlvr, np.nan, dtype=float)
        valid = np.isfinite(dlvr) & np.isfinite(dfee) & (dfee > eps)
        ratio[valid] = dlvr[valid] / dfee[valid]

        # Exact conservation check over [start_block, end_block)
        expected_dh = float(pnl[end_block - 1] - pnl[start_block - 1])
        expected_dflash = float(out[kflash][end_block - 1] - out[kflash][start_block - 1]) if kflash else 0.0
        reconstructed_dh = float(np.sum(dfee) - np.sum(dlvr) - expected_dflash)
        if not math.isclose(reconstructed_dh, expected_dh, abs_tol=1e-7, rel_tol=1e-9):
            raise ValueError(
                f"Flow conservation failed for {cname}: {reconstructed_dh} vs {expected_dh}"
            )

        result[f"{cname}_dfee"] = dfee
        result[f"{cname}_dlvr"] = dlvr
        result[f"{cname}_ratio"] = ratio

    if include_jiter:
        cum = np.asarray(out["jiter_activity_cum"], dtype=float)
        act_all = np.diff(np.concatenate(([0.0], cum)))
        result["jiter_success_mask"] = act_all[start_block:end_block] > 0.0

    return result


def summarize_single_run(
    job: Mapping[str, Any],
    out: Mapping[str, Any],
    flows: Mapping[str, np.ndarray],
    *,
    start_block: int,
    end_block: int,
) -> Dict[str, Any]:
    """Compute per-run post-burn-in and lifetime metrics for Sections 4.2 and 4.4."""
    def win_delta(key: str) -> float:
        arr = np.asarray(out[key], dtype=float)
        return float(arr[end_block - 1] - arr[start_block - 1])

    def life_final(key: str) -> float:
        arr = np.asarray(out[key], dtype=float)
        return float(arr[end_block - 1])

    fee_arr = np.asarray(out["fee_series"], dtype=float)
    f_xy = np.asarray(out["fee_x_to_y_series"], dtype=float)
    f_yx = np.asarray(out["fee_y_to_x_series"], dtype=float)
    if not (np.array_equal(fee_arr, f_xy) and np.array_equal(fee_arr, f_yx)):
        raise ValueError("Asymmetric fee series detected in symmetric benchmark run")

    sr_dex = np.asarray(out["smart_router_dex_exec_count"], dtype=int)
    sr_cex = np.asarray(out["smart_router_cex_exec_count"], dtype=int)
    dex_win = int(np.sum(sr_dex[start_block:end_block]))
    cex_win = int(np.sum(sr_cex[start_block:end_block]))
    dex_share_win = float(dex_win / (dex_win + cex_win)) if (dex_win + cex_win) > 0 else float("nan")

    pass_fee_win = float(np.sum(flows["passive_dfee"]))
    act_fee_win = float(np.sum(flows["active_dfee"]))
    tot_fee_win = pass_fee_win + act_fee_win

    # Per-seed medians for Section 4.4
    med_stats: Dict[str, Any] = {}
    for cname in ("passive", "active", "jiter"):
        if f"{cname}_dlvr" not in flows:
            continue
        dlvr = flows[f"{cname}_dlvr"]
        ratio = flows[f"{cname}_ratio"]
        if cname == "jiter":
            mask = flows["jiter_success_mask"]
            dlvr_use = dlvr[mask]
            ratio_use = ratio[mask]
        else:
            dlvr_use = dlvr
            ratio_use = ratio
        dlvr_fin = dlvr_use[np.isfinite(dlvr_use)]
        ratio_fin = ratio_use[np.isfinite(ratio_use)]
        med_stats[f"{cname}_n_dlvr"] = int(dlvr_fin.size)
        med_stats[f"{cname}_median_dlvr"] = float(np.median(dlvr_fin)) if dlvr_fin.size > 0 else None
        med_stats[f"{cname}_n_ratio"] = int(ratio_fin.size)
        med_stats[f"{cname}_median_ratio"] = float(np.median(ratio_fin)) if ratio_fin.size > 0 else None

    return dict(
        job_id=job["job_id"],
        model=job["model"],
        policy=job["policy"],
        block_time=int(job["block_time"]),
        seed=int(job["seed"]),
        start_block=start_block,
        end_block=end_block,
        # Post-burn-in hedged PnL increments [start_block, end_block)
        passive_H_win=win_delta("lp_pnl_passive"),
        active_H_win=win_delta("lp_pnl_active"),
        ordinary_H_win=win_delta("lp_pnl_total"),
        jit_H_win=win_delta("jiter_pnl_series"),
        arb_pnl_win=win_delta("arb_pnl_cum"),
        noise_pnl_win=win_delta("noise_trader_pnl_cum"),
        smart_pnl_win=win_delta("smart_router_pnl_cum"),
        # Lifetime PnLs [0, end_block)
        passive_H_life=life_final("lp_pnl_passive"),
        active_H_life=life_final("lp_pnl_active"),
        ordinary_H_life=life_final("lp_pnl_total"),
        jit_H_life=life_final("jiter_pnl_series"),
        arb_pnl_life=life_final("arb_pnl_cum"),
        noise_pnl_life=life_final("noise_trader_pnl_cum"),
        smart_pnl_life=life_final("smart_router_pnl_cum"),
        # Post-burn-in flow fees, routing, avg fee
        passive_fee_flow_win=pass_fee_win,
        active_fee_flow_win=act_fee_win,
        ordinary_fee_flow_win=tot_fee_win,
        smart_dex_execs_win=dex_win,
        smart_cex_execs_win=cex_win,
        smart_dex_share_win=dex_share_win,
        mean_fee_win=float(np.mean(fee_arr[start_block:end_block])),
        # Arbitrage counts (full run 0..T-1)
        arb_exec_total=int(out["total_arb_swaps"]),
        arb_no_op_total=int(out["arb_no_op_in_band"]),
        arb_rejected_total=int(out["arb_swaps_rejected_profitability"]),
        jit_trades_total=int(out["total_jit_trades_executed"]),
        **med_stats,
    )


# --------------------------------------------------------------------------- Execution & resume
def _cell_dir(output_dir: Path, jid: str) -> Path:
    return output_dir / "cells" / jid


def is_cell_complete(output_dir: Path, job: Mapping[str, Any]) -> bool:
    cdir = _cell_dir(output_dir, job["job_id"])
    comp_path = cdir / "complete.json"
    if not comp_path.exists():
        return False
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    if comp.get("job_id") != job["job_id"]:
        return False
    hashes = comp.get("hashes", {})
    if not isinstance(hashes, dict) or "summary.json" not in hashes:
        return False
    for fname, expected in hashes.items():
        fpath = cdir / fname
        if not fpath.exists() or sha256_file(fpath) != expected:
            return False
    return True


def _run_cell_worker(args: Tuple[str, Dict[str, Any], Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
    out_str, cfg, base, job = args
    output_dir = Path(out_str)
    if is_cell_complete(output_dir, job):
        return dict(job_id=job["job_id"], status="cached")

    cdir = _cell_dir(output_dir, job["job_id"])
    cdir.mkdir(parents=True, exist_ok=True)
    sim_tmp = Path(tempfile.mkdtemp(dir=str(cdir), prefix="sim_"))
    t0 = time.monotonic()
    try:
        params = build_sim_params(cfg, base, job, accounting_trace=False)
        params["results_root"] = str(sim_tmp)
        out = simulate(**params)
        include_jiter = job["model"] == "Model2"
        flows = extract_window_block_flows(
            out,
            start_block=int(cfg["start_block"]),
            end_block=int(cfg["blocks"]),
            include_jiter=include_jiter,
        )
        summary = summarize_single_run(
            job,
            out,
            flows,
            start_block=int(cfg["start_block"]),
            end_block=int(cfg["blocks"]),
        )
        elapsed = round(time.monotonic() - t0, 3)

        hashes: Dict[str, str] = {}
        sum_path = cdir / "summary.json"
        _atomic_write_json(sum_path, summary)
        hashes["summary.json"] = sha256_file(sum_path)

        if include_jiter:
            npz_tmp = cdir / ".tmp_block_flows.npz"
            np.savez_compressed(
                npz_tmp,
                passive_dlvr=flows["passive_dlvr"],
                passive_ratio=flows["passive_ratio"],
                active_dlvr=flows["active_dlvr"],
                active_ratio=flows["active_ratio"],
                jiter_dlvr=flows["jiter_dlvr"],
                jiter_ratio=flows["jiter_ratio"],
                jiter_success_mask=flows["jiter_success_mask"],
            )
            npz_path = cdir / "block_flows.npz"
            os.replace(npz_tmp, npz_path)
            hashes["block_flows.npz"] = sha256_file(npz_path)

        _atomic_write_json(
            cdir / "complete.json",
            dict(
                contract=CONTRACT,
                job_id=job["job_id"],
                job={k: job[k] for k in ("model", "policy", "block_time", "seed")},
                hashes=hashes,
            ),
        )
        return dict(job_id=job["job_id"], status="computed", elapsed=elapsed)
    finally:
        shutil.rmtree(sim_tmp, ignore_errors=True)


# --------------------------------------------------------------------------- Aggregation
def _stats_list(vals: Sequence[float]) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=float)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    mcse = sd / math.sqrt(arr.size) if arr.size > 1 else 0.0
    return mean, sd, mcse


def aggregate_results(
    cfg: Mapping[str, Any],
    output_dir: Path,
    *,
    main_archive: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify all cells and aggregate Section 4.2 and Section 4.4 publication tables."""
    jobs = enumerate_jobs(cfg)
    summaries: List[Dict[str, Any]] = []
    for job in jobs:
        if not is_cell_complete(output_dir, job):
            raise RuntimeError(f"Incomplete or corrupted cell: {job['job_id']} ({job})")
        cdir = _cell_dir(output_dir, job["job_id"])
        summaries.append(json.loads((cdir / "summary.json").read_text(encoding="utf-8")))

    rep_dir = output_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(summaries)

    # --- Section 4.2 (B=5, Model0/Model1/Model2) ---
    df42 = df[df["block_time"] == 5].sort_values(["model", "policy", "seed"]).reset_index(drop=True)
    df42.to_csv(rep_dir / "sec42_replicas.csv", index=False)

    # Cross-check against main Feller v2_32w campaign if archive provided
    crosscheck_max_err = None
    if main_archive is not None and main_archive.exists():
        crosscheck_max_err = _crosscheck_with_main_campaign(df42, main_archive)

    # Heatmap table (post-burn-in [3000,13000) hedged PnLs for all 6 cohorts)
    cohort_cols = [
        ("Passive LP", "passive_H_win"),
        ("Active LP", "active_H_win"),
        ("JIT", "jit_H_win"),
        ("Arbitrageur", "arb_pnl_win"),
        ("Noise Trader", "noise_pnl_win"),
        ("Smart Router", "smart_pnl_win"),
    ]
    inactive = {"Model0": {"Active LP", "JIT"}, "Model1": {"JIT"}, "Model2": set()}
    hm_rows: List[Dict[str, Any]] = []
    for model in cfg["models_sec42"]:
        for pol in cfg["policies"]:
            sub = df42[(df42.model == model) & (df42.policy == pol)]
            assert len(sub) == len(cfg["evaluation_seeds"])
            for clab, col in cohort_cols:
                if clab in inactive[model]:
                    hm_rows.append(
                        dict(model=model, policy=pol, cohort=clab, active=False, n=0, mean=None, SD=None, MCSE=None)
                    )
                else:
                    m, s, se = _stats_list(sub[col].to_numpy(dtype=float))
                    hm_rows.append(
                        dict(model=model, policy=pol, cohort=clab, active=True, n=len(sub), mean=m, SD=s, MCSE=se)
                    )
    _write_csv(rep_dir / "sec42_heatmap_summary.csv", hm_rows)

    # Table 3: routing & fee summary
    rt_rows: List[Dict[str, Any]] = []
    for model in cfg["models_sec42"]:
        for pol in cfg["policies"]:
            sub = df42[(df42.model == model) & (df42.policy == pol)]
            sh_m, sh_sd, sh_se = _stats_list(100.0 * sub["smart_dex_share_win"].to_numpy(dtype=float))
            pf_m, pf_sd, pf_se = _stats_list(sub["passive_fee_flow_win"].to_numpy(dtype=float))
            af_m, af_sd, af_se = _stats_list(sub["active_fee_flow_win"].to_numpy(dtype=float))
            tf_m, tf_sd, tf_se = _stats_list(sub["ordinary_fee_flow_win"].to_numpy(dtype=float))
            fe_m, fe_sd, fe_se = _stats_list(1e4 * sub["mean_fee_win"].to_numpy(dtype=float))
            rt_rows.append(
                dict(
                    model=model,
                    policy=pol,
                    n=len(sub),
                    dex_share_pct_mean=sh_m,
                    dex_share_pct_SD=sh_sd,
                    dex_share_pct_MCSE=sh_se,
                    passive_fees_mean=pf_m,
                    passive_fees_SD=pf_sd,
                    passive_fees_MCSE=pf_se,
                    active_fees_mean=af_m if model != "Model0" else None,
                    active_fees_SD=af_sd if model != "Model0" else None,
                    active_fees_MCSE=af_se if model != "Model0" else None,
                    total_fees_mean=tf_m,
                    total_fees_SD=tf_sd,
                    total_fees_MCSE=tf_se,
                    avg_fee_bps_mean=fe_m,
                    avg_fee_bps_SD=fe_sd,
                    avg_fee_bps_MCSE=fe_se,
                )
            )
    _write_csv(rep_dir / "sec42_routing_summary.csv", rt_rows)

    # Table 4: arbitrage counts
    arb_rows: List[Dict[str, Any]] = []
    for model in cfg["models_sec42"]:
        for pol in cfg["policies"]:
            sub = df42[(df42.model == model) & (df42.policy == pol)]
            for metric_label, col in (
                ("Arb Exec", "arb_exec_total"),
                ("No Arb", "arb_no_op_total"),
                ("Arb Rej", "arb_rejected_total"),
            ):
                m, s, se = _stats_list(sub[col].to_numpy(dtype=float))
                arb_rows.append(dict(model=model, policy=pol, outcome=metric_label, n=len(sub), mean=m, SD=s, MCSE=se))
    _write_csv(rep_dir / "sec42_arb_summary.csv", arb_rows)

    # --- Section 4.4 (Model2, all B in block_times_sec44) ---
    ratio_rows: List[Dict[str, Any]] = []
    dlvr_rows: List[Dict[str, Any]] = []
    for bt in sorted(cfg["block_times_sec44"]):
        for pol in cfg["policies"]:
            sub_jobs = [j for j in jobs if j["model"] == "Model2" and j["block_time"] == bt and j["policy"] == pol]
            assert len(sub_jobs) == len(cfg["evaluation_seeds"])
            pooled_r: Dict[str, List[np.ndarray]] = {c: [] for c in ("active", "passive", "jiter")}
            pooled_d: Dict[str, List[np.ndarray]] = {c: [] for c in ("active", "passive", "jiter")}
            seed_med_r: Dict[str, List[float]] = {c: [] for c in ("active", "passive", "jiter")}
            seed_med_d: Dict[str, List[float]] = {c: [] for c in ("active", "passive", "jiter")}

            for j in sorted(sub_jobs, key=lambda x: x["seed"]):
                data = np.load(_cell_dir(output_dir, j["job_id"]) / "block_flows.npz")
                jmask = data["jiter_success_mask"].astype(bool)
                for cname in ("active", "passive", "jiter"):
                    r_arr = data[f"{cname}_ratio"]
                    d_arr = data[f"{cname}_dlvr"]
                    if cname == "jiter":
                        r_arr = r_arr[jmask]
                        d_arr = d_arr[jmask]
                    r_fin = r_arr[np.isfinite(r_arr)]
                    d_fin = d_arr[np.isfinite(d_arr)]
                    if r_fin.size > 0:
                        pooled_r[cname].append(r_fin)
                        seed_med_r[cname].append(float(np.median(r_fin)))
                    if d_fin.size > 0:
                        pooled_d[cname].append(d_fin)
                        seed_med_d[cname].append(float(np.median(d_fin)))

            for cname in ("active", "passive", "jiter"):
                if pooled_r[cname]:
                    cat_r = np.concatenate(pooled_r[cname])
                    sm_m, sm_sd, sm_se = _stats_list(seed_med_r[cname])
                    ratio_rows.append(
                        dict(
                            block_time=bt,
                            policy=pol,
                            cohort=cname,
                            n_blocks=int(cat_r.size),
                            n_seeds_active=len(seed_med_r[cname]),
                            median_R=float(np.median(cat_r)),
                            p10=float(np.percentile(cat_r, 10)),
                            p25=float(np.percentile(cat_r, 25)),
                            p75=float(np.percentile(cat_r, 75)),
                            p90=float(np.percentile(cat_r, 90)),
                            seed_median_mean=sm_m,
                            seed_median_SD=sm_sd,
                            seed_median_MCSE=sm_se,
                        )
                    )
                else:
                    ratio_rows.append(
                        dict(
                            block_time=bt,
                            policy=pol,
                            cohort=cname,
                            n_blocks=0,
                            n_seeds_active=0,
                            median_R=None,
                            p10=None,
                            p25=None,
                            p75=None,
                            p90=None,
                            seed_median_mean=None,
                            seed_median_SD=None,
                            seed_median_MCSE=None,
                        )
                    )
                if pooled_d[cname]:
                    cat_d = np.concatenate(pooled_d[cname])
                    dm_m, dm_sd, dm_se = _stats_list(seed_med_d[cname])
                    dlvr_rows.append(
                        dict(
                            block_time=bt,
                            policy=pol,
                            cohort=cname,
                            n_blocks=int(cat_d.size),
                            n_seeds_active=len(seed_med_d[cname]),
                            median_dLVR=float(np.median(cat_d)),
                            p10=float(np.percentile(cat_d, 10)),
                            p25=float(np.percentile(cat_d, 25)),
                            p75=float(np.percentile(cat_d, 75)),
                            p90=float(np.percentile(cat_d, 90)),
                            seed_median_mean=dm_m,
                            seed_median_SD=dm_sd,
                            seed_median_MCSE=dm_se,
                        )
                    )
                else:
                    dlvr_rows.append(
                        dict(
                            block_time=bt,
                            policy=pol,
                            cohort=cname,
                            n_blocks=0,
                            n_seeds_active=0,
                            median_dLVR=None,
                            p10=None,
                            p25=None,
                            p75=None,
                            p90=None,
                            seed_median_mean=None,
                            seed_median_SD=None,
                            seed_median_MCSE=None,
                        )
                    )

    _write_csv(rep_dir / "sec44_blocksize_ratio_summary.csv", ratio_rows)
    _write_csv(rep_dir / "sec44_blocksize_dlvr_summary.csv", dlvr_rows)

    csv_names = [
        "sec42_replicas.csv",
        "sec42_heatmap_summary.csv",
        "sec42_routing_summary.csv",
        "sec42_arb_summary.csv",
        "sec44_blocksize_ratio_summary.csv",
        "sec44_blocksize_dlvr_summary.csv",
    ]
    receipt = dict(
        contract=CONTRACT,
        scope=cfg["scope"],
        total_cells=len(jobs),
        crosscheck=crosscheck_max_err,
        table_hashes={name: sha256_file(rep_dir / name) for name in csv_names},
    )
    _atomic_write_json(rep_dir / "complete.json", receipt)
    return receipt


def _crosscheck_with_main_campaign(df42: pd.DataFrame, main_archive: Path) -> Dict[str, Any]:
    """Assert agreement on all 90 overlapping cells against main Feller v2_32w archive.

    Identically defined quantities (ordinary_H_win == H_y, smart_dex_share_win == smart_dex_share,
    mean_fee_win == mean_fee) must agree to machine tolerance (abs_tol=1e-9, rel_tol=1e-10).
    ordinary_fee_flow_win values block fee increments at block-close CEX price m_t, whereas
    A05-E/A07 fee_flow_y values each swap at intra-block execution price (differing by tiny
    intra-block CEX impact, <= 1e-4 token-1 / 1e-6 relative).
    """
    a05 = pd.read_csv(main_archive / "reports" / "A05-E" / "replicas.csv")
    a05 = a05[(a05.estimator == "analysis_window") & (a05.cohort == "ordinary")]
    a07 = pd.read_csv(main_archive / "reports" / "A07" / "replicas.csv")
    a07 = a07[(a07.estimator == "analysis_window") & (a07.cohort == "ordinary") & (a07.jit == "on")]

    exact_max_err = 0.0
    fee_val_max_err = 0.0
    checked = 0
    for _, row in df42.iterrows():
        model, pol, seed = row["model"], row["policy"], int(row["seed"])
        if model in ("Model0", "Model1"):
            ref = a05[(a05.model == model) & (a05.policy == pol) & (a05.seed == seed)]
        elif model == "Model2" and pol == "toxicity":
            ref = a07[(a07.policy == "toxicity") & (a07.seed == seed)]
        else:
            continue
        assert len(ref) == 1, f"Expected 1 main-campaign row for {model}/{pol}/{seed}"
        r = ref.iloc[0]
        for s_col, m_col in (
            ("ordinary_H_win", "H_y"),
            ("smart_dex_share_win", "smart_dex_share"),
            ("mean_fee_win", "mean_fee"),
        ):
            err = abs(float(row[s_col]) - float(r[m_col]))
            exact_max_err = max(exact_max_err, err)
            if not math.isclose(float(row[s_col]), float(r[m_col]), abs_tol=1e-9, rel_tol=1e-10):
                raise ValueError(
                    f"Main-campaign exact mismatch {model}/{pol}/{seed} {s_col}: "
                    f"{row[s_col]} vs {r[m_col]} (err={err})"
                )
        fee_err = abs(float(row["ordinary_fee_flow_win"]) - float(r["fee_flow_y"]))
        fee_val_max_err = max(fee_val_max_err, fee_err)
        if not math.isclose(
            float(row["ordinary_fee_flow_win"]),
            float(r["fee_flow_y"]),
            abs_tol=1e-4,
            rel_tol=1e-6,
        ):
            raise ValueError(
                f"Main-campaign fee-flow valuation mismatch {model}/{pol}/{seed}: "
                f"{row['ordinary_fee_flow_win']} vs {r['fee_flow_y']} (err={fee_err})"
            )
        checked += 1
    if checked != 90:
        raise ValueError(f"Expected 90 overlapping cells to cross-check, got {checked}")
    return dict(
        checked_cells=checked,
        exact_max_err=exact_max_err,
        fee_valuation_max_err=fee_val_max_err,
    )


# --------------------------------------------------------------------------- CLI driver
def _worker_loop_main(output_dir: Path) -> None:
    """Persistent stdin/stdout JSON worker process (no POSIX /dev/shm semaphores)."""
    _worker_init()
    proto_out = sys.stdout
    sys.stdout = sys.stderr
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    cfg = manifest["config"]
    scen_path = validate_config(cfg)
    _, base = load_simulation_parameters(scen_path, simulate)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        job = json.loads(line)
        res = _run_cell_worker((str(output_dir), cfg, deepcopy(base), job))
        proto_out.write(json.dumps(res) + "\n")
        proto_out.flush()


def _run_subprocess_pool(
    output_dir: Path,
    pending: Sequence[Dict[str, Any]],
    *,
    workers: int,
    total_jobs: int,
    done_start: int,
    t_start: float,
) -> None:
    """Dispatch jobs across persistent subprocess workers via anonymous pipes (Slurm RemoveIPC-safe)."""
    job_q: queue.Queue[Dict[str, Any]] = queue.Queue()
    for job in pending:
        job_q.put(job)

    n_workers = min(int(workers), len(pending))
    worker_env = dict(os.environ)
    for var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        worker_env[var] = "1"

    lock = threading.Lock()
    stop_event = threading.Event()
    done_box = [done_start]

    def _thread_worker(worker_idx: int) -> None:
        cmd = [
            sys.executable,
            "-m",
            "scripts.analysis.feller_supplemental_campaign",
            "--worker-loop",
            "--output",
            str(output_dir),
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=worker_env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        failed = False
        try:
            while not stop_event.is_set():
                try:
                    job = job_q.get_nowait()
                except queue.Empty:
                    break
                proc.stdin.write(json.dumps(job) + "\n")
                proc.stdin.flush()
                resp = proc.stdout.readline()
                if not resp:
                    rc = proc.wait()
                    raise RuntimeError(
                        f"Worker {worker_idx} exited prematurely (rc={rc}) on job {job['job_id']}"
                    )
                res = json.loads(resp)
                with lock:
                    done_box[0] += 1
                    dc = done_box[0]
                    if dc <= 5 or dc % 10 == 0 or dc == total_jobs:
                        el = time.monotonic() - t_start
                        print(
                            f"[supplemental] {dc}/{total_jobs} complete "
                            f"(elapsed={el/60:.1f} min, last={res.get('elapsed', 0):.1f}s)",
                            flush=True,
                        )
        except Exception:
            failed = True
            stop_event.set()
            raise
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
            if failed:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            else:
                rc = proc.wait()
                if rc != 0:
                    raise RuntimeError(f"Worker {worker_idx} exited with code {rc}")

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_thread_worker, idx) for idx in range(n_workers)]
        for fut in futs:
            fut.result()


def run_campaign(
    cfg: Mapping[str, Any],
    output_dir: Path,
    *,
    verify_only: bool = False,
    main_archive: Optional[Path] = None,
) -> Dict[str, Any]:
    scen_path = validate_config(cfg)
    _, base = load_simulation_parameters(scen_path, simulate)
    jobs = enumerate_jobs(cfg)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(
        output_dir / "manifest.json",
        dict(contract=CONTRACT, config=dict(cfg), total_jobs=len(jobs)),
    )

    if not verify_only:
        pending = [j for j in jobs if not is_cell_complete(output_dir, j)]
        print(
            f"[supplemental] total={len(jobs)}, cached={len(jobs) - len(pending)}, "
            f"pending={len(pending)}, workers={cfg['workers']}",
            flush=True,
        )
        t_start = time.monotonic()
        done_count = len(jobs) - len(pending)
        if pending:
            if cfg["workers"] == 1:
                _worker_init()
                for j in pending:
                    res = _run_cell_worker((str(output_dir), dict(cfg), deepcopy(base), j))
                    done_count += 1
                    print(
                        f"[supplemental] {done_count}/{len(jobs)} done "
                        f"({res['status']}, {res.get('elapsed', 0):.1f}s)",
                        flush=True,
                    )
            else:
                _run_subprocess_pool(
                    output_dir,
                    pending,
                    workers=int(cfg["workers"]),
                    total_jobs=len(jobs),
                    done_start=done_count,
                    t_start=t_start,
                )

    receipt = aggregate_results(cfg, output_dir, main_archive=main_archive)
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--main-archive", type=Path, default=None)
    parser.add_argument("--worker-loop", action="store_true")
    args = parser.parse_args()
    if args.worker_loop:
        _worker_loop_main(args.output.resolve())
        return
    if args.config is None:
        parser.error("--config is required unless --worker-loop is specified")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_campaign(cfg, args.output, verify_only=args.verify_only, main_archive=args.main_archive)


if __name__ == "__main__":
    main()
