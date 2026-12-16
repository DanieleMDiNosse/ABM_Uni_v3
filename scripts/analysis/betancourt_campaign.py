"""Resumable, SHA-256-verified paper campaign for Baggiani-Herdegen-Sánchez-Betancourt dynamic fees.

Scientific claim
----------------
Evaluates the faithful stationary unbounded Betancourt directional dynamic fee
policy (``fee_mode="linear_asymmetric"``, non-negative input-deducted fees)
under the exact Feller-satisfying Heston benchmark used in the JEDC revision
(``2*kappa*theta/sigma_v^2 = 1.10``, ``rho = 0``, ``mu = 0``, ``QE-M/128``,
``indexed_v1``, ``accounting_trace = True``, ``block_time = 5``), strictly at
finite positive noise-demand fee elasticity ``noise_fee_kappa > 0``:

- ``moderate``: ``kappa = ln(2) / 9`` bps^-1 (noise demand halves at 10 bps)
- ``strong``:   ``kappa = ln(10) / 9`` bps^-1 (noise demand drops 10x at 10 bps)

Design (four analytical blocks on fresh disjoint seeds)
-------------------------------------------------------
- Stage 1 (Calibration, frozen before Stage 2):
  ``(Model1, moderate, jit=off)``, ``(Model1, strong, jit=off)``,
  ``(Model0, moderate, jit=off)`` x ``{linear_asymmetric, toxicity}``.
  Freezes:
  * ``matched_betancourt``: mean across calibration seeds of the post-burn-in
    volume-weighted effective fee ``sum(fee_flow_y) / sum(gross_input_value_y)``.
  * ``matched_toxicity``: mean across calibration seeds of the post-burn-in
    equal-duration time-mean fee (matching the A05 symmetric convention).
- Stage 2 (Evaluation, deduplicated by canonical SHA-256 ``job_id``):
  * Block A (``Model1``, ``jit=off``, ``moderate`` & ``strong``):
    ``linear_asymmetric``, ``matched_betancourt``, ``toxicity``,
    ``matched_toxicity``, ``static_{5,10,15,30}bps``, plus ``static_1bps`` once
    at ``moderate`` (exact 1 bps anchor invariance).
  * Block B (Directional A12 opening-gap diagnostics, ``Model1``, ``moderate``,
    ``jit=off``): 0 extra runs; computed from evaluation trajectories using the
    adverse-selection-side inherited fee ``f_toxic[t-1]``.
  * Block C (``Model2`` JIT counterfactual, ``Model1`` with ``jit=on``,
    ``moderate``): ``linear_asymmetric``, ``matched_betancourt``, ``toxicity``,
    ``matched_toxicity``.
  * Block D (``Model0`` all-passive LP counterfactual, ``jit=off``,
    ``moderate``): ``linear_asymmetric``, ``matched_betancourt``, ``toxicity``,
    ``matched_toxicity``, ``static_1bps``.

Usage
-----
    python -m scripts.analysis.betancourt_campaign \\
        --config configs/experiments/betancourt_campaign_pilot_v1.yml \\
        --output abm_results/scenarios/betancourt_campaign/pilot_200_40_v1 \\
        [--validate-only | --resume | --verify]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np
import yaml
from scipy.stats import pearsonr, spearmanr

from core import accounting
from core.accounting import ATOL, COHORTS, RTOL, TAKERS
from core.accounting_indexed import verify_accounting
from core.noise_demand import (
    VALID_NOISE_DEMAND_MODES,
    all_in_cex_noise_arrival_rates,
    directional_noise_arrival_rates,
)
from core.utils import load_simulation_parameters
from scripts.analysis import revision_design as rd
from scripts.run import SUPPORTED_RECORD_KEYS, simulate

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = "betancourt_campaign_v1"

SENSITIVITIES: Dict[str, float] = {
    "moderate": math.log(2.0) / 9.0,
    "strong": math.log(10.0) / 9.0,
}
SENSITIVITY_ORDER = ("moderate", "strong")
MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "Model0": {"passive_lp_share": 1.0},
    "Model1": {"passive_lp_share": 0.5},
}
STATIC_GRID_BPS = (5, 10, 15, 30)
DYNAMIC_POLICIES = ("linear_asymmetric", "toxicity")
MATCHED_POLICIES = ("matched_betancourt", "matched_toxicity")
CORE_FOUR_POLICIES = ("linear_asymmetric", "matched_betancourt", "toxicity", "matched_toxicity")
CALIBRATION_CELLS: Tuple[Tuple[str, str], ...] = (
    ("Model1", "moderate"),
    ("Model1", "strong"),
    ("Model0", "moderate"),
)

PRODUCTION_CALIBRATION_SEEDS = [41001, 41002]
PRODUCTION_EVALUATION_SEEDS = list(range(42001, 42011))
# Explicitly reject any overlap with historical Feller campaign seeds (21001..22010)
# so revision_campaign.seed_inventory() stays strictly disjoint.
HISTORICAL_FORBIDDEN_SEEDS = frozenset([21001, 21002, *range(22001, 22011)])

CONFIG_FIELDS = {
    "schema_version",
    "contract",
    "scope",
    "source_scenario",
    "noise_demand_mode",
    "sensitivities",
    "static_bps",
    "calibration_seeds",
    "evaluation_seeds",
    "blocks",
    "start_block",
    "workers",
}
JOB_FIELDS = ("split", "model", "sensitivity", "jit", "policy", "seed")
CELL_FILES = ("effective_config.json", "native.json", "ledger.json", "rng_receipt.json")
THREAD_VARIABLES = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

LN_TICK = math.log(1.0001)
BIN_EDGES_BPS = [0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 1000.0]
BIN_LABELS = ["[0,2)", "[2,5)", "[5,10)", "[10,20)", "[20,40)", "[40,+inf)"]
REPORT_FILES = (
    "replicas.csv",
    "summary.csv",
    "paired_contrasts.csv",
    "jit_erosion.csv",
    "a12_directional_signal.csv",
    "a12_directional_bins.csv",
    "temporal_quarters.csv",
    "campaign_summary.json",
)
REPORT_COHORTS = ("ordinary", "passive", "active", "jit", "all_lp")

BETANCOURT_RECORD_KEYS: List[str] = sorted(
    {
        "DEX_price",
        "CEX_price",
        "fee_series",
        "fee_x_to_y_series",
        "fee_y_to_x_series",
        "noise_arrival_rate_series",
        "noise_x_to_y_arrival_rate_series",
        "noise_y_to_x_arrival_rate_series",
        "lp_pnl_passive",
        "lp_pnl_active",
        "lp_pnl_total",
        "lp_fee_value_total_series",
        "jiter_pnl_series",
        "jiter_flash_fee_paid_series",
        "jiter_activity_cum",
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
if not set(BETANCOURT_RECORD_KEYS).issubset(SUPPORTED_RECORD_KEYS):
    raise RuntimeError(
        f"BETANCOURT_RECORD_KEYS contains unsupported keys: "
        f"{sorted(set(BETANCOURT_RECORD_KEYS) - SUPPORTED_RECORD_KEYS)}"
    )

SOURCE_FILES_TO_HASH = (
    "core/betancourt_fees.py",
    "core/noise_demand.py",
    "core/accounting.py",
    "core/accounting_indexed.py",
    "core/uniswapv3_pool.py",
    "core/agents.py",
    "core/utils.py",
    "core/heston.py",
    "core/randomness.py",
    "core/jit.py",
    "scripts/run.py",
    "scripts/analysis/betancourt_campaign.py",
)


# --------------------------------------------------------------------------- I/O & hashing helpers
def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(_plain(value), indent=2, sort_keys=True, allow_nan=False) + "\n"


def canonical_digest(value: Any) -> str:
    compact = json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json_strict(path: Path) -> Any:
    def reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r} in {path}")
            out[k] = v
        return out

    def reject_nonfinite(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant {token!r} in {path}")

    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=reject_duplicate_keys,
        parse_constant=reject_nonfinite,
    )


def _atomic_write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(canonical_json(payload))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _atomic_write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Optional[Sequence[str]] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(fieldnames) if fieldnames is not None else (list(rows[0].keys()) if rows else [])
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".csv")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            if cols:
                writer = csv.DictWriter(fh, fieldnames=cols)
                writer.writeheader()
                for row in rows:
                    clean = {}
                    for col in cols:
                        val = row.get(col)
                        if isinstance(val, float) and not math.isfinite(val):
                            clean[col] = ""
                        elif val is None:
                            clean[col] = ""
                        else:
                            clean[col] = val
                    writer.writerow(clean)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _inside(root: Path, relative: Path | str) -> Path:
    root_res = Path(root).resolve()
    target = (root_res / relative).resolve()
    if root_res != target and root_res not in target.parents:
        raise ValueError(f"Path escapes root: {relative}")
    return target


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


@contextmanager
def _single_thread_env():
    previous = {k: os.environ.get(k) for k in THREAD_VARIABLES}
    os.environ.update({k: "1" for k in THREAD_VARIABLES})
    try:
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _worker_init() -> None:
    for var in THREAD_VARIABLES:
        os.environ[var] = "1"


def _close(a: float, b: float, label: str, *, abs_tol: float = 1e-7, rel_tol: float = 1e-9) -> None:
    if not (math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, abs_tol=abs_tol, rel_tol=rel_tol)):
        raise ValueError(f"Reconciliation failed ({label}): {a!r} vs {b!r}")


# --------------------------------------------------------------------------- Config & design
def _valid_seed_list(seeds: Any, name: str, *, allow_empty: bool = False) -> List[int]:
    if not isinstance(seeds, list) or (not allow_empty and not seeds):
        raise ValueError(f"{name} must be a non-empty list of integers")
    if any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError(f"{name} entries must be non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{name} contains duplicate seeds")
    return list(seeds)


def validate_config(cfg: Mapping[str, Any]) -> Tuple[Path, Dict[str, Any]]:
    """Validate campaign YAML configuration fail-closed and return (scenario_path, base_params)."""
    if not isinstance(cfg, dict) or set(cfg) != CONFIG_FIELDS:
        raise ValueError(f"Config keys mismatch: expected {sorted(CONFIG_FIELDS)}")
    if type(cfg["schema_version"]) is not int or cfg["schema_version"] != 1:
        raise ValueError("schema_version must be integer 1")
    if cfg["contract"] != CONTRACT:
        raise ValueError(f"contract must equal {CONTRACT!r}")
    if not isinstance(cfg["noise_demand_mode"], str) or cfg["noise_demand_mode"] not in VALID_NOISE_DEMAND_MODES:
        raise ValueError(f"noise_demand_mode must be one of {VALID_NOISE_DEMAND_MODES}")
    if tuple(cfg["sensitivities"]) != SENSITIVITY_ORDER:
        raise ValueError(f"sensitivities must equal {list(SENSITIVITY_ORDER)}")
    if (
        not isinstance(cfg["static_bps"], list)
        or any(type(x) is not int for x in cfg["static_bps"])
        or tuple(cfg["static_bps"]) != STATIC_GRID_BPS
    ):
        raise ValueError(f"static_bps must equal {list(STATIC_GRID_BPS)}")

    scope = cfg["scope"]
    cal_seeds = _valid_seed_list(
        cfg["calibration_seeds"],
        "calibration_seeds",
        allow_empty=(scope == "fee_only_diagnostic_1000_200"),
    )
    eval_seeds = _valid_seed_list(cfg["evaluation_seeds"], "evaluation_seeds")
    if set(cal_seeds) & set(eval_seeds):
        raise ValueError("calibration_seeds and evaluation_seeds must be disjoint")
    all_seeds = set(cal_seeds) | set(eval_seeds)
    if all_seeds & HISTORICAL_FORBIDDEN_SEEDS:
        raise ValueError(
            f"Seeds overlap historical Feller campaign seeds: {sorted(all_seeds & HISTORICAL_FORBIDDEN_SEEDS)}"
        )

    for key in ("blocks", "start_block", "workers"):
        if type(cfg[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    blocks = cfg["blocks"]
    start_block = cfg["start_block"]
    workers = cfg["workers"]
    if not (1 <= start_block < blocks):
        raise ValueError("Require 1 <= start_block < blocks")
    if (blocks - start_block) < 4 or (blocks - start_block) % 4 != 0:
        raise ValueError("Post-burn-in window (blocks - start_block) must be >= 4 and divisible by 4")
    if not (1 <= workers <= 64):
        raise ValueError("workers must be in [1, 64]")

    prod_seeds = set(PRODUCTION_CALIBRATION_SEEDS) | set(PRODUCTION_EVALUATION_SEEDS)
    if scope in ("long_13000_3000_32w", "long_13000_3000_10w"):
        expected_w = 32 if scope == "long_13000_3000_32w" else 10
        if (blocks, start_block, workers) != (13000, 3000, expected_w):
            raise ValueError(
                f"Production scope {scope!r} requires blocks=13000, start_block=3000, workers={expected_w}"
            )
        if cal_seeds != PRODUCTION_CALIBRATION_SEEDS or eval_seeds != PRODUCTION_EVALUATION_SEEDS:
            raise ValueError(
                "Production scope requires calibration_seeds [41001, 41002] and evaluation_seeds 42001..42010"
            )
    elif scope == "fee_only_diagnostic_1000_200":
        if cfg["noise_demand_mode"] != "fee_only":
            raise ValueError("fee_only_diagnostic_1000_200 requires noise_demand_mode='fee_only'")
        if (blocks, start_block) != (1000, 200) or not (1 <= workers <= 32):
            raise ValueError("fee_only_diagnostic_1000_200 requires blocks=1000, start_block=200, workers in [1,32]")
        if cal_seeds != [] or eval_seeds != PRODUCTION_EVALUATION_SEEDS:
            raise ValueError(
                "fee_only_diagnostic_1000_200 requires calibration_seeds=[] and evaluation_seeds 42001..42010"
            )
    elif scope == "pilot_200_40_2w":
        if (blocks, start_block) != (200, 40) or workers not in (1, 2, 4):
            raise ValueError("Pilot scope requires blocks=200, start_block=40, workers in {1, 2, 4}")
        if all_seeds & prod_seeds:
            raise ValueError("Pilot seeds must be disjoint from production seeds")
    elif scope == "technical_smoke":
        if blocks > 40 or workers > 8 or (all_seeds & prod_seeds):
            raise ValueError("technical_smoke requires blocks <= 40, workers <= 8, and non-production seeds")
    else:
        raise ValueError(f"Unsupported scope: {scope!r}")

    rel = cfg["source_scenario"]
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
        raise ValueError("source_scenario must be a non-empty relative path inside repo")
    scen_path = _inside(ROOT, rel)
    if not scen_path.is_file():
        raise ValueError(f"source_scenario does not exist: {rel}")
    _, base = load_simulation_parameters(scen_path, simulate)
    rd._check_base(base)
    return scen_path, base


def _check_job(job: Mapping[str, Any]) -> None:
    if not isinstance(job, Mapping) or set(job) != set(JOB_FIELDS):
        raise ValueError(f"Job must have exact fields {JOB_FIELDS}")
    if job["split"] not in ("calibration", "evaluation"):
        raise ValueError(f"Invalid split: {job['split']!r}")
    if job["model"] not in MODEL_SPECS:
        raise ValueError(f"Invalid model: {job['model']!r}")
    if job["sensitivity"] not in SENSITIVITIES:
        raise ValueError(f"Invalid sensitivity: {job['sensitivity']!r}")
    if job["jit"] not in ("off", "on"):
        raise ValueError(f"Invalid jit flag: {job['jit']!r}")
    if job["model"] == "Model0" and job["jit"] == "on":
        raise ValueError("Model0 with jit=on is not part of this campaign")
    allowed_policies = (
        set(CORE_FOUR_POLICIES)
        | {"static_1bps"}
        | {f"static_{bp}bps" for bp in STATIC_GRID_BPS}
    )
    if job["policy"] not in allowed_policies:
        raise ValueError(f"Invalid policy: {job['policy']!r}")
    if type(job["seed"]) is not int or job["seed"] < 0:
        raise ValueError(f"Invalid seed: {job['seed']!r}")


def job_id(job: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 identity over the canonical job fields."""
    _check_job(job)
    canonical = {k: job[k] for k in JOB_FIELDS}
    return canonical_digest(canonical)


def _make_job(split: str, model: str, sensitivity: str, jit: str, policy: str, seed: int) -> Dict[str, Any]:
    job = dict(split=split, model=model, sensitivity=sensitivity, jit=jit, policy=policy, seed=int(seed))
    jid = job_id(job)
    return job | {"job_id": jid}


def enumerate_calibration_jobs(cfg: Mapping[str, Any]) -> List[Dict[str, Any]]:
    validate_config(cfg)
    if cfg["scope"] == "fee_only_diagnostic_1000_200":
        return []
    jobs: List[Dict[str, Any]] = []
    for model, sens in CALIBRATION_CELLS:
        for policy in DYNAMIC_POLICIES:
            for seed in cfg["calibration_seeds"]:
                jobs.append(_make_job("calibration", model, sens, "off", policy, seed))
    return sorted(jobs, key=lambda j: (j["model"], j["sensitivity"], j["policy"], j["seed"]))


def enumerate_evaluation_blocks(cfg: Mapping[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Return analytical block memberships (canonical jobs; Block B reuses Block A)."""
    validate_config(cfg)
    eval_seeds = cfg["evaluation_seeds"]
    if cfg["scope"] == "fee_only_diagnostic_1000_200":
        diag_jobs = [
            _make_job("evaluation", "Model1", sens, "off", pol, seed)
            for sens in cfg["sensitivities"]
            for pol in DYNAMIC_POLICIES
            for seed in eval_seeds
        ]
        return {"BlockA_FeeOnly_Diagnostic": diag_jobs}
    static_grid = [f"static_{bp}bps" for bp in cfg["static_bps"]]
    block_a_policies = list(CORE_FOUR_POLICIES) + static_grid

    blocks: Dict[str, List[Dict[str, Any]]] = {
        "BlockA_Model1_Elastic": [],
        "BlockB_A12_Directional": [],
        "BlockC_Model2_JIT": [],
        "BlockD_Model0_Passive": [],
    }
    for sens in cfg["sensitivities"]:
        for pol in block_a_policies:
            for seed in eval_seeds:
                blocks["BlockA_Model1_Elastic"].append(_make_job("evaluation", "Model1", sens, "off", pol, seed))
    # Exact 1 bps anchor (invariant to noise_fee_kappa) run once at moderate.
    for seed in eval_seeds:
        blocks["BlockA_Model1_Elastic"].append(
            _make_job("evaluation", "Model1", "moderate", "off", "static_1bps", seed)
        )

    # Block B: zero extra runs (subset of Block A at moderate).
    for pol in CORE_FOUR_POLICIES:
        for seed in eval_seeds:
            blocks["BlockB_A12_Directional"].append(_make_job("evaluation", "Model1", "moderate", "off", pol, seed))

    # Block C: Model2 (Model1 with JIT enabled) at moderate.
    for pol in CORE_FOUR_POLICIES:
        for seed in eval_seeds:
            blocks["BlockC_Model2_JIT"].append(_make_job("evaluation", "Model1", "moderate", "on", pol, seed))

    # Block D: Model0 (all-passive LPs, jit=off) at moderate.
    for pol in list(CORE_FOUR_POLICIES) + ["static_1bps"]:
        for seed in eval_seeds:
            blocks["BlockD_Model0_Passive"].append(_make_job("evaluation", "Model0", "moderate", "off", pol, seed))

    return blocks


def enumerate_evaluation_jobs(cfg: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Return deduplicated evaluation jobs in deterministic order (JIT-on first to cut stragglers)."""
    blocks = enumerate_evaluation_blocks(cfg)
    by_id: Dict[str, Dict[str, Any]] = {}
    for members in blocks.values():
        for job in members:
            by_id[job["job_id"]] = job
    return sorted(
        by_id.values(),
        key=lambda j: (0 if j["jit"] == "on" else 1, j["model"], j["sensitivity"], j["policy"], j["seed"]),
    )


def _cell_key(model: str, sensitivity: str) -> str:
    return f"{model}__{sensitivity}"


def build_sim_params(
    cfg: Mapping[str, Any],
    base: Mapping[str, Any],
    job: Mapping[str, Any],
    frozen: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Construct exact simulate() kwargs from Feller base scenario + job identity."""
    model = str(job["model"])
    sens = str(job["sensitivity"])
    jit_on = job["jit"] == "on"
    pol = str(job["policy"])
    seed = int(job["seed"])

    if pol in DYNAMIC_POLICIES:
        fee_overrides: Dict[str, Any] = {"fee_mode": pol}
    elif pol.startswith("static_") and pol.endswith("bps"):
        bp = int(pol[len("static_") : -len("bps")])
        fee = bp / 10000.0
        fee_overrides = {"fee_mode": "static", "f0": fee, "f_min": fee, "f_max": fee}
    elif pol in MATCHED_POLICIES:
        if frozen is None:
            raise ValueError(f"Matched policy {pol!r} requires frozen calibration benchmarks")
        ckey = _cell_key(model, sens)
        if ckey not in frozen["cells"]:
            raise ValueError(f"Missing frozen benchmark for cell {ckey!r}")
        fee = float(frozen["cells"][ckey][pol])
        if not (math.isfinite(fee) and 0.0 <= fee < 1.0):
            raise ValueError(f"Invalid frozen fee for {ckey}/{pol}: {fee!r}")
        fee_overrides = {"fee_mode": "static", "f0": fee, "f_min": fee, "f_max": fee}
    else:
        raise ValueError(f"Unsupported policy: {pol!r}")

    params = deepcopy(dict(base))
    params.update(
        config_name=CONTRACT,
        T=int(cfg["blocks"]),
        skip_step=int(cfg["start_block"]),
        block_time=5,
        seed=seed,
        smart_trades_per_second=0.16,
        noise_trades_per_second=0.16,
        passive_lp_share=MODEL_SPECS[model]["passive_lp_share"],
        p_jit=1.0 if jit_on else 0.0,
        N_jit=3 if jit_on else 0,
        liquidity_perc_jit=0.9,
        jit_flash_loan_fee=0.0001,
        flash_loan_fee=0.0001,
        external_impact_scale=1.0,
        noise_fee_kappa=SENSITIVITIES[sens],
        noise_demand_mode=str(cfg["noise_demand_mode"]),
        rng_protocol="indexed_v1",
        rng_trace=False,
        accounting_trace=True,
        light_mode=False,
        record_keys=list(BETANCOURT_RECORD_KEYS),
        verbose=False,
        visualize=False,
        liquidity_for_gif=False,
    )
    params.update(fee_overrides)
    return params


# --------------------------------------------------------------------------- Cell storage & audit
def _cell_root(output_dir: Path, jid: str) -> Path:
    return _inside(output_dir, Path("runs") / jid)


def _cell_identity_digest(job: Mapping[str, Any], params: Mapping[str, Any], start_block: int) -> str:
    clean_params = {k: v for k, v in params.items() if k != "results_root"}
    payload = {
        "contract": CONTRACT,
        "job": {k: job[k] for k in JOB_FIELDS},
        "params": clean_params,
        "start_block": int(start_block),
    }
    return canonical_digest(payload)


def verify_cell_evidence(
    attempt_dir: Path,
    params: Mapping[str, Any],
    job: Mapping[str, Any],
    start_block: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Fail-closed scientific audit of raw cell artifacts; read-only."""
    attempt_dir = Path(attempt_dir).resolve()
    eff_cfg = _load_json_strict(_inside(attempt_dir, "effective_config.json"))
    native = _load_json_strict(_inside(attempt_dir, "native.json"))
    ledger = _load_json_strict(_inside(attempt_dir, "ledger.json"))
    receipt = _load_json_strict(_inside(attempt_dir, "rng_receipt.json"))

    expected_cfg = {k: v for k, v in params.items() if k != "results_root"}
    recorded_cfg = {k: v for k, v in eff_cfg.items() if k != "results_root"}
    if canonical_json(recorded_cfg) != canonical_json(expected_cfg):
        raise ValueError(f"Effective config mismatch for job {job['job_id']}")

    n = int(params["T"])
    if set(native) != set(BETANCOURT_RECORD_KEYS):
        raise ValueError(f"Native keys mismatch for job {job['job_id']}")
    for key in BETANCOURT_RECORD_KEYS:
        val = native[key]
        if key.startswith("total_") or key in ("arb_no_op_in_band", "arb_swaps_rejected_profitability"):
            if type(val) is not int or val < 0:
                raise ValueError(f"Invalid integer counter {key!r} in job {job['job_id']}")
        else:
            if (
                not isinstance(val, list)
                or len(val) != n
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in val)
            ):
                raise ValueError(f"Invalid native series {key!r} in job {job['job_id']}")
    for key in ("smart_router_dex_exec_count", "smart_router_cex_exec_count"):
        if any(type(x) is not int or x < 0 for x in native[key]):
            raise ValueError(f"Invalid smart router count series {key!r}")
    if any(x <= 0.0 for key in ("DEX_price", "CEX_price") for x in native[key]):
        raise ValueError("Non-positive price recorded in native.json")

    # 1. Exact linear accounting conservation & token/segment/swap reconciliation.
    verify_accounting(ledger)
    if (
        ledger["seed"] != int(job["seed"])
        or ledger["completed_blocks"] != n
        or ledger["block_time"] != int(params["block_time"])
    ):
        raise ValueError(f"Ledger header identity mismatch for job {job['job_id']}")

    # 2. Native-vs-ledger snapshot identities across every block t in 0..T-1.
    snap = {(r["block"], r["cohort"]): r for r in ledger["snapshots"]}
    for t in range(n):
        _close(float(native["lp_pnl_active"][t]), float(snap[t, "active"]["H_y"]), "active H_y")
        _close(float(native["lp_pnl_passive"][t]), float(snap[t, "passive"]["H_y"]), "passive H_y")
        _close(
            float(native["lp_pnl_total"][t]),
            float(snap[t, "active"]["H_y"]) + float(snap[t, "passive"]["H_y"]),
            "ordinary H_y",
        )
        _close(float(native["jiter_pnl_series"][t]), float(snap[t, "jit"]["H_y"]), "jit H_y")
        _close(
            float(native["lp_fee_value_total_series"][t]),
            float(snap[t, "active"]["fee_mtm_y"]) + float(snap[t, "passive"]["fee_mtm_y"]),
            "ordinary fee_mtm_y",
        )
        _close(
            float(native["jiter_flash_fee_paid_series"][t]),
            float(snap[t, "jit"]["flash_cost_y"]),
            "jit flash_cost_y",
        )
        before_jit = float(snap[t - 1, "jit"]["wealth_y"])
        after_jit = float(snap[t, "jit"]["wealth_y"])
        if after_jit < before_jit and not math.isclose(after_jit, before_jit, abs_tol=1e-7, rel_tol=1e-9):
            raise ValueError(f"Non-atomic JIT wealth drop at block {t}: {before_jit} -> {after_jit}")

    jit_mints = sum(1 for r in ledger["activity"] if r["cohort"] == "jit" and r["kind"] == "mint")
    jit_burns = sum(1 for r in ledger["activity"] if r["cohort"] == "jit" and r["kind"] == "burn")
    if jit_mints != jit_burns or jit_burns != int(native["total_jit_trades_executed"]):
        raise ValueError("JIT mint/burn/native execution count mismatch")
    if job["jit"] == "off" and (jit_mints > 0 or ledger["financing"]):
        raise ValueError("Unexpected JIT activity when jit=off")

    # 3. Directional fee schedule & directional elastic noise-rate exact witness check.
    fee_mid = native["fee_series"]
    f_xy = native["fee_x_to_y_series"]
    f_yx = native["fee_y_to_x_series"]
    r_tot = native["noise_arrival_rate_series"]
    r_xy = native["noise_x_to_y_arrival_rate_series"]
    r_yx = native["noise_y_to_x_arrival_rate_series"]
    ref_rate = float(params["noise_trades_per_second"])
    kappa = float(params["noise_fee_kappa"])
    nd_mode = str(params["noise_demand_mode"])
    is_asymmetric = params["fee_mode"] == "linear_asymmetric"
    is_static = params["fee_mode"] == "static"
    static_f0 = float(params["f0"])
    dex_series = native["DEX_price"]
    cex_series = native["CEX_price"]
    initial_m = float(snap[-1, "passive"]["m"])

    for t in range(n):
        xy = float(f_xy[t])
        yx = float(f_yx[t])
        mid = float(fee_mid[t])
        if not (0.0 <= xy < 1.0 and 0.0 <= yx < 1.0):
            raise ValueError(f"Out-of-range directional fee at block {t}: ({xy}, {yx})")
        _close(mid, 0.5 * (xy + yx), "midpoint fee identity", abs_tol=1e-12, rel_tol=1e-12)
        if not is_asymmetric:
            _close(xy, yx, "symmetric directional fees", abs_tol=1e-12, rel_tol=1e-12)
        if is_static:
            _close(mid, static_f0, "static fee invariance", abs_tol=1e-12, rel_tol=1e-12)
        if nd_mode == "all_in_cex":
            p_open = initial_m if t == 0 else float(dex_series[t - 1])
            m_open = initial_m if t == 0 else float(cex_series[t - 1])
            exp_xy, exp_yx, exp_tot, _ = all_in_cex_noise_arrival_rates(
                ref_rate,
                xy,
                yx,
                kappa,
                dex_price=p_open,
                oracle_price=m_open,
            )
        else:
            exp_xy, exp_yx, exp_tot, _ = directional_noise_arrival_rates(ref_rate, xy, yx, kappa)
        _close(float(r_xy[t]), exp_xy, "noise X->Y arrival rate", abs_tol=1e-14, rel_tol=1e-12)
        _close(float(r_yx[t]), exp_yx, "noise Y->X arrival rate", abs_tol=1e-14, rel_tol=1e-12)
        _close(float(r_tot[t]), exp_tot, "noise total arrival rate", abs_tol=1e-14, rel_tol=1e-12)

    # 4. Every ledger swap charged the exact block-t directional fee rate, and swap counts match native.
    taker_swaps = defaultdict(int)
    for sw in ledger["swaps"]:
        b_idx = int(sw["block"])
        expected_fee = float(f_xy[b_idx]) if sw["token"] == "x" else float(f_yx[b_idx])
        _close(float(sw["fee_rate"]), expected_fee, f"swap fee_rate block {b_idx}", abs_tol=1e-12, rel_tol=1e-12)
        taker_swaps[sw["taker"]] += 1
    if taker_swaps["arb"] != int(native["total_arb_swaps"]):
        raise ValueError("Ledger arb swap count != native total_arb_swaps")
    if taker_swaps["noise"] != int(native["total_noise_trader_swaps"]):
        raise ValueError("Ledger noise swap count != native total_noise_trader_swaps")
    sr_dex_tot = sum(int(x) for x in native["smart_router_dex_exec_count"])
    sr_cex_tot = sum(int(x) for x in native["smart_router_cex_exec_count"])
    if taker_swaps["smart"] != sr_dex_tot:
        raise ValueError("Ledger smart swap count != sum(smart_router_dex_exec_count)")
    if sr_dex_tot + sr_cex_tot != int(native["total_smart_router_swaps"]):
        raise ValueError("Smart DEX+CEX exec sum != total_smart_router_swaps")

    # 5. RNG receipt provenance check.
    if receipt.get("protocol") != "indexed_v1":
        raise ValueError(f"Unexpected RNG protocol: {receipt.get('protocol')!r}")
    if int(receipt.get("seed", -1)) != int(job["seed"]) or int(receipt.get("completed_blocks", -1)) != n:
        raise ValueError("RNG receipt seed/horizon mismatch")
    nd_spec = receipt.get("effective_exogenous_spec", {}).get("noise_demand", {})
    if nd_mode == "all_in_cex":
        expected_nd_model = "exponential_committed_all_in_cex_1bps_v1"
    elif is_asymmetric:
        expected_nd_model = "exponential_committed_directional_fee_1bps_v1"
    else:
        expected_nd_model = "exponential_committed_fee_1bps_v1"
    if nd_spec.get("model") != expected_nd_model:
        raise ValueError(
            f"Unexpected RNG noise_demand model: {nd_spec.get('model')!r} (expected {expected_nd_model!r})"
        )
    _close(float(nd_spec["kappa"]), kappa, "RNG receipt kappa", abs_tol=1e-14, rel_tol=1e-12)
    if nd_spec.get("rate_is_endogenous") is not True:
        raise ValueError("Expected rate_is_endogenous=True for kappa > 0")

    return native, ledger, receipt


def is_cell_complete(
    output_dir: Path,
    job: Mapping[str, Any],
    params: Mapping[str, Any],
    start_block: int,
    *,
    deep_verify: bool = False,
) -> Optional[Path]:
    """Return verified attempt path if cell is complete and intact, else None (raises on corruption)."""
    croot = _cell_root(output_dir, job["job_id"])
    marker = croot / "complete.json"
    if not marker.exists():
        return None
    done = _load_json_strict(marker)
    expected_id = _cell_identity_digest(job, params, start_block)
    if (
        set(done) != {"contract", "job_id", "identity_sha256", "attempt", "hashes"}
        or done["contract"] != CONTRACT
        or done["job_id"] != job["job_id"]
        or done["identity_sha256"] != expected_id
    ):
        raise ValueError(f"Cell completion marker identity mismatch for {job['job_id']}")
    label = done["attempt"]
    if not isinstance(label, str) or not label.startswith("attempt-") or Path(label).name != label:
        raise ValueError(f"Unsafe attempt label {label!r} for {job['job_id']}")
    attempt_dir = _inside(croot, label)
    if set(done["hashes"]) != set(CELL_FILES):
        raise ValueError(f"Cell hash set mismatch for {job['job_id']}")
    for fname in CELL_FILES:
        fpath = _inside(attempt_dir, fname)
        if not fpath.is_file() or sha256_file(fpath) != done["hashes"][fname]:
            raise ValueError(f"Raw artifact hash mismatch for {job['job_id']}/{fname}")
    if deep_verify:
        verify_cell_evidence(attempt_dir, params, job, start_block)
    return attempt_dir


def _run_cell_worker(
    args: Tuple[str, Dict[str, Any], Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]
) -> Dict[str, Any]:
    out_str, cfg, base, job, frozen = args
    output_dir = Path(out_str)
    start_block = int(cfg["start_block"])
    params = build_sim_params(cfg, base, job, frozen)

    existing = is_cell_complete(output_dir, job, params, start_block, deep_verify=False)
    if existing is not None:
        return {"job_id": job["job_id"], "status": "cached", "elapsed": 0.0}

    croot = _cell_root(output_dir, job["job_id"])
    croot.mkdir(parents=True, exist_ok=True)
    attempt_dir = Path(tempfile.mkdtemp(prefix="attempt-", dir=str(croot)))
    sim_dir = attempt_dir / "simulation"
    sim_dir.mkdir(parents=True, exist_ok=True)
    effective_params = params | {"results_root": str(sim_dir)}

    t0 = time.monotonic()
    try:
        # Use linear-time indexed audit inside AccountingLedger.publish() (bit-identical semantics).
        with patch.object(accounting, "verify_accounting", verify_accounting):
            out = simulate(**effective_params)

        _atomic_write_json(attempt_dir / "effective_config.json", effective_params)
        native_payload = {k: _plain(out[k]) for k in BETANCOURT_RECORD_KEYS}
        _atomic_write_json(attempt_dir / "native.json", native_payload)
        shutil.copyfile(out["accounting"]["path"], attempt_dir / "ledger.json")

        receipt = _load_json_strict(Path(out["rng_protocol"]["receipt_path"]))
        receipt["receipt_path"] = str((attempt_dir / "rng_receipt.json").resolve())
        _atomic_write_json(attempt_dir / "rng_receipt.json", receipt)

        # Remove duplicated simulation scratch outputs now that canonical artifacts are copied.
        shutil.rmtree(sim_dir, ignore_errors=True)

        # Fail-closed audit BEFORE publishing complete.json.
        verify_cell_evidence(attempt_dir, effective_params, job, start_block)

        hashes = {fname: sha256_file(attempt_dir / fname) for fname in CELL_FILES}
        _atomic_write_json(
            croot / "complete.json",
            {
                "contract": CONTRACT,
                "job_id": job["job_id"],
                "identity_sha256": _cell_identity_digest(job, params, start_block),
                "attempt": attempt_dir.name,
                "hashes": hashes,
            },
        )
        return {"job_id": job["job_id"], "status": "computed", "elapsed": round(time.monotonic() - t0, 3)}
    except BaseException:
        shutil.rmtree(sim_dir, ignore_errors=True)
        raise


def _map_jobs(
    tasks: Sequence[Tuple[str, Dict[str, Any], Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]],
    workers: int,
    *,
    stage_label: str = "run",
) -> List[Dict[str, Any]]:
    total = len(tasks)
    if total == 0:
        return []
    t_stage = time.monotonic()

    def _log_done(done_count: int, job: Mapping[str, Any], res: Mapping[str, Any]) -> None:
        wall = round(time.monotonic() - t_stage, 1)
        print(
            f"[{stage_label} {done_count:3d}/{total}] {res['status']:8s} "
            f"{job['model']}/{job['sensitivity']}/jit={job['jit']}/{job['policy']}/seed={job['seed']} "
            f"({res['elapsed']}s, stage={wall}s)",
            file=sys.stderr,
            flush=True,
        )

    if workers == 1 or total <= 1:
        out: List[Dict[str, Any]] = []
        with _single_thread_env():
            for i, task in enumerate(tasks, start=1):
                res = _run_cell_worker(task)
                _log_done(i, task[3], res)
                out.append(res)
        return out

    results: Dict[int, Dict[str, Any]] = {}
    completed = 0
    with _single_thread_env(), ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_worker_init,
    ) as pool:
        pending: Dict[Any, int] = {}
        iterator = iter(enumerate(tasks))

        def submit_next() -> None:
            item = next(iterator, None)
            if item is not None:
                idx, task = item
                pending[pool.submit(_run_cell_worker, task)] = idx

        for _ in range(min(workers, total)):
            submit_next()
        try:
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    idx = pending.pop(fut)
                    res = fut.result()
                    results[idx] = res
                    completed += 1
                    _log_done(completed, tasks[idx][3], res)
                    submit_next()
        except BaseException:
            for fut in pending:
                fut.cancel()
            raise
    return [results[i] for i in range(total)]


# --------------------------------------------------------------------------- Calibration freeze
def compute_swap_window_metrics(
    ledger: Mapping[str, Any],
    start_block: int,
    end_block: int,
) -> Dict[str, Any]:
    """Compute exact directional and taker-stratified volume and volume-weighted fees over [a, z)."""
    vol_tot = 0.0
    fee_tot = 0.0
    vol_dir = {"x": 0.0, "y": 0.0}
    fee_dir = {"x": 0.0, "y": 0.0}
    vol_taker = {t: 0.0 for t in TAKERS}
    fee_taker = {t: 0.0 for t in TAKERS}
    swaps_taker_dir: Dict[Tuple[str, str], int] = defaultdict(int)

    for sw in ledger["swaps"]:
        b_idx = int(sw["block"])
        if not (start_block <= b_idx < end_block):
            continue
        tok = sw["token"]
        taker = sw["taker"]
        v_y = float(sw["gross_input"]) * float(sw["m"]) if tok == "x" else float(sw["gross_input"])
        f_y = v_y * float(sw["fee_rate"])
        vol_tot += v_y
        fee_tot += f_y
        vol_dir[tok] += v_y
        fee_dir[tok] += f_y
        vol_taker[taker] += v_y
        fee_taker[taker] += f_y
        swaps_taker_dir[taker, tok] += 1

    def vw(f_val: float, v_val: float) -> Optional[float]:
        return (f_val / v_val) if v_val > 0.0 else None

    return {
        "gross_volume_y_total": vol_tot,
        "gross_volume_y_x_to_y": vol_dir["x"],
        "gross_volume_y_y_to_x": vol_dir["y"],
        "swap_fee_flow_y_total": fee_tot,
        "effective_fee_vw": vw(fee_tot, vol_tot),
        "effective_fee_x_to_y_vw": vw(fee_dir["x"], vol_dir["x"]),
        "effective_fee_y_to_x_vw": vw(fee_dir["y"], vol_dir["y"]),
        "effective_fee_noise_vw": vw(fee_taker["noise"], vol_taker["noise"]),
        "effective_fee_smart_vw": vw(fee_taker["smart"], vol_taker["smart"]),
        "effective_fee_arb_vw": vw(fee_taker["arb"], vol_taker["arb"]),
        "noise_dex_swaps_x_to_y": swaps_taker_dir["noise", "x"],
        "noise_dex_swaps_y_to_x": swaps_taker_dir["noise", "y"],
        "noise_dex_swaps_total": swaps_taker_dir["noise", "x"] + swaps_taker_dir["noise", "y"],
        "smart_dex_swaps_x_to_y": swaps_taker_dir["smart", "x"],
        "smart_dex_swaps_y_to_x": swaps_taker_dir["smart", "y"],
        "smart_dex_swaps_total": swaps_taker_dir["smart", "x"] + swaps_taker_dir["smart", "y"],
        "arb_dex_swaps_x_to_y": swaps_taker_dir["arb", "x"],
        "arb_dex_swaps_y_to_x": swaps_taker_dir["arb", "y"],
        "arb_dex_swaps_total": swaps_taker_dir["arb", "x"] + swaps_taker_dir["arb", "y"],
    }


def compute_frozen_benchmarks(
    cfg: Mapping[str, Any],
    base: Mapping[str, Any],
    output_dir: Path,
) -> Dict[str, Any]:
    """Derive frozen matched constant controls from verified Stage 1 calibration runs."""
    start_block = int(cfg["start_block"])
    end_block = int(cfg["blocks"])
    cal_jobs = enumerate_calibration_jobs(cfg)
    if not cal_jobs:
        return {
            "contract": CONTRACT,
            "scope": cfg["scope"],
            "noise_demand_mode": str(cfg["noise_demand_mode"]),
            "start_block": start_block,
            "end_block_exclusive": end_block,
            "calibration_seeds": [],
            "cells": {},
        }

    per_cell: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        _cell_key(m, s): {p: [] for p in DYNAMIC_POLICIES} for m, s in CALIBRATION_CELLS
    }
    for job in cal_jobs:
        params = build_sim_params(cfg, base, job, None)
        attempt_dir = is_cell_complete(output_dir, job, params, start_block, deep_verify=False)
        if attempt_dir is None:
            raise RuntimeError(f"Missing calibration cell: {job['job_id']} ({job})")
        native = _load_json_strict(attempt_dir / "native.json")
        ledger = _load_json_strict(attempt_dir / "ledger.json")
        sw = compute_swap_window_metrics(ledger, start_block, end_block)
        eff_vw = sw["effective_fee_vw"]
        if eff_vw is None or not (math.isfinite(eff_vw) and 0.0 <= eff_vw < 1.0):
            raise ValueError(f"Calibration cell {job['job_id']} produced invalid volume-weighted fee: {eff_vw!r}")
        fee_mid = float(np.mean(np.asarray(native["fee_series"][start_block:end_block], dtype=float)))
        f_xy_mean = float(np.mean(np.asarray(native["fee_x_to_y_series"][start_block:end_block], dtype=float)))
        f_yx_mean = float(np.mean(np.asarray(native["fee_y_to_x_series"][start_block:end_block], dtype=float)))
        per_cell[_cell_key(job["model"], job["sensitivity"])][job["policy"]].append(
            {
                "seed": int(job["seed"]),
                "job_id": job["job_id"],
                "effective_fee_vw": eff_vw,
                "midpoint_time_mean": fee_mid,
                "x_to_y_time_mean": f_xy_mean,
                "y_to_x_time_mean": f_yx_mean,
                "gross_volume_y_total": sw["gross_volume_y_total"],
                "swap_fee_flow_y_total": sw["swap_fee_flow_y_total"],
            }
        )

    cells_out: Dict[str, Any] = {}
    for model, sens in CALIBRATION_CELLS:
        ckey = _cell_key(model, sens)
        la_runs = sorted(per_cell[ckey]["linear_asymmetric"], key=lambda r: r["seed"])
        tx_runs = sorted(per_cell[ckey]["toxicity"], key=lambda r: r["seed"])
        matched_betancourt = float(np.mean([r["effective_fee_vw"] for r in la_runs]))
        matched_betancourt_midpoint = float(np.mean([r["midpoint_time_mean"] for r in la_runs]))
        matched_toxicity = float(np.mean([r["midpoint_time_mean"] for r in tx_runs]))
        matched_toxicity_vw = float(np.mean([r["effective_fee_vw"] for r in tx_runs]))
        cells_out[ckey] = {
            "model": model,
            "sensitivity": sens,
            "kappa_bps_inv": SENSITIVITIES[sens],
            "matched_betancourt": matched_betancourt,
            "matched_betancourt_bps": 1e4 * matched_betancourt,
            "matched_betancourt_definition": (
                "mean across calibration seeds of post-burn-in volume-weighted effective fee "
                "sum(fee_flow_y)/sum(gross_input_value_y)"
            ),
            "matched_betancourt_midpoint_ref": matched_betancourt_midpoint,
            "matched_betancourt_midpoint_ref_bps": 1e4 * matched_betancourt_midpoint,
            "matched_toxicity": matched_toxicity,
            "matched_toxicity_bps": 1e4 * matched_toxicity,
            "matched_toxicity_definition": (
                "mean across calibration seeds of post-burn-in equal-duration time-mean fee_series"
            ),
            "matched_toxicity_vw_ref": matched_toxicity_vw,
            "matched_toxicity_vw_ref_bps": 1e4 * matched_toxicity_vw,
            "calibration_runs": {
                "linear_asymmetric": la_runs,
                "toxicity": tx_runs,
            },
        }

    return {
        "contract": CONTRACT,
        "scope": cfg["scope"],
        "noise_demand_mode": str(cfg["noise_demand_mode"]),
        "start_block": start_block,
        "end_block_exclusive": end_block,
        "calibration_seeds": list(cfg["calibration_seeds"]),
        "cells": cells_out,
    }


def freeze_or_verify_benchmarks(
    cfg: Mapping[str, Any],
    base: Mapping[str, Any],
    output_dir: Path,
    *,
    read_only: bool = False,
) -> Dict[str, Any]:
    computed = compute_frozen_benchmarks(cfg, base, output_dir)
    path = output_dir / "benchmarks_frozen.json"
    if path.exists():
        recorded = _load_json_strict(path)
        if canonical_json(recorded) != canonical_json(computed):
            raise ValueError("Frozen calibration benchmarks mismatch recomputed calibration evidence")
        return recorded
    if read_only:
        raise FileNotFoundError(f"Missing benchmarks_frozen.json in {output_dir}")
    _atomic_write_json(path, computed)
    return computed


# --------------------------------------------------------------------------- Metric extraction
def _window_cohort_rows(
    ledger: Mapping[str, Any],
    start_block: int,
    end_block: int,
) -> Dict[str, Dict[str, Any]]:
    """Linear O(T) endpoint window summary matching core.accounting.summarize_window."""
    by_snap = {(int(r["block"]), r["cohort"]): r for r in ledger["snapshots"]}
    transfer_by_cohort_taker: Dict[Tuple[str, str], float] = defaultdict(float)
    for tr in ledger["transfers"]:
        b_idx = int(tr["block"])
        if start_block <= b_idx < end_block:
            transfer_by_cohort_taker[tr["cohort"], tr["taker"]] += float(tr["fee_flow_y"])

    atomic: Dict[str, Dict[str, Any]] = {}
    for c in COHORTS:
        a = by_snap[start_block - 1, c]
        b = by_snap[end_block - 1, c]
        row: Dict[str, Any] = {
            "cohort": c,
            "agents": int(b["agents"]),
            "capital_initial_y": float(b["capital_initial_y"]),
            "H_y": float(b["H_y"]) - float(a["H_y"]),
            "unhedged_y": float(b["unhedged_y"]) - float(a["unhedged_y"]),
            "benchmark_pnl_y": float(b["benchmark_pnl_y"]) - float(a["benchmark_pnl_y"]),
            "fees0": float(b["fees0"]) - float(a["fees0"]),
            "fees1": float(b["fees1"]) - float(a["fees1"]),
            "fee_flow_y": float(b["fee_flow_y"]) - float(a["fee_flow_y"]),
            "fee_mtm_change_y": float(b["fee_mtm_y"]) - float(a["fee_mtm_y"]),
            "flash_cost_y": float(b["flash_cost_y"]) - float(a["flash_cost_y"]),
            "fee_from_noise_y": transfer_by_cohort_taker[c, "noise"],
            "fee_from_smart_y": transfer_by_cohort_taker[c, "smart"],
            "fee_from_arb_y": transfer_by_cohort_taker[c, "arb"],
        }
        row["lvr_flow_residual_y"] = row["fee_flow_y"] - row["H_y"] - row["flash_cost_y"]
        row["lvr_mtm_residual_y"] = row["fee_mtm_change_y"] - row["H_y"] - row["flash_cost_y"]
        row["conservation_err_y"] = abs(
            row["H_y"] - (row["fee_flow_y"] - row["lvr_flow_residual_y"] - row["flash_cost_y"])
        )
        _close(
            row["fee_flow_y"],
            row["fee_from_noise_y"] + row["fee_from_smart_y"] + row["fee_from_arb_y"],
            f"payer incidence sum ({c})",
            abs_tol=ATOL * 10.0,
            rel_tol=RTOL * 10.0,
        )
        atomic[c] = row

    sum_fields = (
        "agents",
        "capital_initial_y",
        "H_y",
        "unhedged_y",
        "benchmark_pnl_y",
        "fees0",
        "fees1",
        "fee_flow_y",
        "fee_mtm_change_y",
        "flash_cost_y",
        "fee_from_noise_y",
        "fee_from_smart_y",
        "fee_from_arb_y",
        "lvr_flow_residual_y",
        "lvr_mtm_residual_y",
    )
    out: Dict[str, Dict[str, Any]] = {}
    for c in ("passive", "active", "jit"):
        out[c] = atomic[c]
    for label, members in (("ordinary", ("active", "passive")), ("all_lp", COHORTS)):
        agg: Dict[str, Any] = {"cohort": label}
        for field in sum_fields:
            agg[field] = sum(atomic[m][field] for m in members)
        agg["conservation_err_y"] = abs(
            agg["H_y"] - (agg["fee_flow_y"] - agg["lvr_flow_residual_y"] - agg["flash_cost_y"])
        )
        out[label] = agg

    for row in out.values():
        cap = float(row["capital_initial_y"])
        row["hedged_return_on_initial_capital"] = (row["H_y"] / cap) if cap > 0.0 else None
    return out


def _extract_run_window_context(
    native: Mapping[str, Any],
    ledger: Mapping[str, Any],
    params: Mapping[str, Any],
    start_block: int,
    end_block: int,
) -> Dict[str, Any]:
    """Compute run-level directional fees, saturation, routing, and noise demand over [a, z)."""
    sw = compute_swap_window_metrics(ledger, start_block, end_block)
    block_time = int(params["block_time"])
    f_mid = np.asarray(native["fee_series"][start_block:end_block], dtype=float)
    f_xy = np.asarray(native["fee_x_to_y_series"][start_block:end_block], dtype=float)
    f_yx = np.asarray(native["fee_y_to_x_series"][start_block:end_block], dtype=float)
    spread = np.abs(f_xy - f_yx)

    f_min = float(params["f_min"])
    f_max = float(params["f_max"])
    at_min_xy = f_xy <= f_min + 1e-12
    at_min_yx = f_yx <= f_min + 1e-12
    at_max_xy = f_xy >= f_max - 1e-12
    at_max_yx = f_yx >= f_max - 1e-12

    # Analytical indicator of unconstrained Betancourt rebate regime (min(p*, m*) < 0 in small-trade limit).
    frac_rebate: Optional[float] = None
    if params["fee_mode"] == "linear_asymmetric" and start_block >= 1:
        p_open = np.asarray(native["DEX_price"][start_block - 1 : end_block - 1], dtype=float)
        m_open = np.asarray(native["CEX_price"][start_block - 1 : end_block - 1], dtype=float)
        alpha = 10000.0 * float(params["noise_fee_kappa"])
        inv_alpha = 1.0 / alpha
        ratio = m_open / p_open
        p_star_st = 1.0 + ratio * (inv_alpha - 1.0)
        m_star_st = ratio * (1.0 + inv_alpha) - 1.0
        frac_rebate = float(np.mean((p_star_st < 0.0) | (m_star_st < 0.0)))

    sr_dex = int(np.sum(np.asarray(native["smart_router_dex_exec_count"][start_block:end_block], dtype=int)))
    sr_cex = int(np.sum(np.asarray(native["smart_router_cex_exec_count"][start_block:end_block], dtype=int)))
    sr_share = (sr_dex / (sr_dex + sr_cex)) if (sr_dex + sr_cex) > 0 else None

    r_tot = np.asarray(native["noise_arrival_rate_series"][start_block:end_block], dtype=float)
    r_xy = np.asarray(native["noise_x_to_y_arrival_rate_series"][start_block:end_block], dtype=float)
    r_yx = np.asarray(native["noise_y_to_x_arrival_rate_series"][start_block:end_block], dtype=float)
    dex_arr = np.asarray(native["DEX_price"][start_block:end_block], dtype=float)
    cex_arr = np.asarray(native["CEX_price"][start_block:end_block], dtype=float)
    abs_gap_bps = np.abs(np.log(dex_arr) - np.log(cex_arr)) * 1e4

    def cum_delta(key: str) -> float:
        arr = np.asarray(native[key], dtype=float)
        base_val = float(arr[start_block - 1]) if start_block > 0 else 0.0
        return float(arr[end_block - 1]) - base_val

    def to_bps(x: Optional[float]) -> Optional[float]:
        return (1e4 * x) if x is not None else None

    return {
        "mean_fee_midpoint_bps": float(1e4 * np.mean(f_mid)),
        "mean_fee_x_to_y_bps": float(1e4 * np.mean(f_xy)),
        "mean_fee_y_to_x_bps": float(1e4 * np.mean(f_yx)),
        "mean_abs_fee_spread_bps": float(1e4 * np.mean(spread)),
        "max_abs_fee_spread_bps": float(1e4 * np.max(spread)),
        "mean_abs_gap_bps": float(np.mean(abs_gap_bps)),
        "max_abs_gap_bps": float(np.max(abs_gap_bps)),
        "end_abs_gap_bps": float(abs_gap_bps[-1]),
        "effective_fee_vw_bps": to_bps(sw["effective_fee_vw"]),
        "effective_fee_x_to_y_vw_bps": to_bps(sw["effective_fee_x_to_y_vw"]),
        "effective_fee_y_to_x_vw_bps": to_bps(sw["effective_fee_y_to_x_vw"]),
        "effective_fee_noise_vw_bps": to_bps(sw["effective_fee_noise_vw"]),
        "effective_fee_smart_vw_bps": to_bps(sw["effective_fee_smart_vw"]),
        "effective_fee_arb_vw_bps": to_bps(sw["effective_fee_arb_vw"]),
        "gross_volume_y_total": sw["gross_volume_y_total"],
        "gross_volume_y_x_to_y": sw["gross_volume_y_x_to_y"],
        "gross_volume_y_y_to_x": sw["gross_volume_y_y_to_x"],
        "smart_dex_execs": sr_dex,
        "smart_cex_execs": sr_cex,
        "smart_dex_share": sr_share,
        "expected_noise_arrivals_total": float(np.sum(r_tot) * block_time),
        "expected_noise_arrivals_x_to_y": float(np.sum(r_xy) * block_time),
        "expected_noise_arrivals_y_to_x": float(np.sum(r_yx) * block_time),
        "noise_dex_swaps_total": sw["noise_dex_swaps_total"],
        "noise_dex_swaps_x_to_y": sw["noise_dex_swaps_x_to_y"],
        "noise_dex_swaps_y_to_x": sw["noise_dex_swaps_y_to_x"],
        "arb_dex_swaps_total": sw["arb_dex_swaps_total"],
        "arb_dex_swaps_x_to_y": sw["arb_dex_swaps_x_to_y"],
        "arb_dex_swaps_y_to_x": sw["arb_dex_swaps_y_to_x"],
        "arb_pnl_win": cum_delta("arb_pnl_cum"),
        "noise_pnl_win": cum_delta("noise_trader_pnl_cum"),
        "smart_pnl_win": cum_delta("smart_router_pnl_cum"),
        "arb_no_op_total": int(native["arb_no_op_in_band"]),
        "arb_rejected_total": int(native["arb_swaps_rejected_profitability"]),
        "jit_trades_total": int(native["total_jit_trades_executed"]),
        "frac_any_side_at_f_min": float(np.mean(at_min_xy | at_min_yx)),
        "frac_both_sides_at_f_min": float(np.mean(at_min_xy & at_min_yx)),
        "frac_any_side_at_f_max": float(np.mean(at_max_xy | at_max_yx)),
        "frac_implied_rebate_regime": frac_rebate,
    }


def extract_directional_a12_blocks(
    native: Mapping[str, Any],
    ledger: Mapping[str, Any],
    start_block: int,
    end_block: int,
) -> List[Dict[str, Any]]:
    """Directional A12 opening-gap signal vs block ordinary-LP flow LVR residual.

    At block t in [start_block, end_block):
      P_open = DEX_price[t-1], m_open = CEX_price[t-1]
      z_t = ln(P_open) - ln(m_open), g_t = |z_t|
      If P_open > m_open (pool ETH overpriced -> arbitrageur sells X_to_Y):
        f_toxic_prev = fee_x_to_y[t-1], f_toxic_applied = fee_x_to_y[t]
        f_discount_applied = fee_y_to_x[t]
      If P_open < m_open (pool ETH underpriced -> arbitrageur buys Y_to_X):
        f_toxic_prev = fee_y_to_x[t-1], f_toxic_applied = fee_y_to_x[t]
        f_discount_applied = fee_x_to_y[t]
      B_t_dir = max(0, g_t + ln(1 - f_toxic_prev))
    Reduces identically to symmetric A12 when fee_x_to_y == fee_y_to_x.
    """
    n_blocks = int(ledger["completed_blocks"])
    if not (1 <= start_block < end_block <= n_blocks):
        raise ValueError(f"Invalid directional A12 window [{start_block}, {end_block}) for n={n_blocks}")

    dex = native["DEX_price"]
    cex = native["CEX_price"]
    f_xy = native["fee_x_to_y_series"]
    f_yx = native["fee_y_to_x_series"]
    f_mid = native["fee_series"]

    ord_H = np.zeros(n_blocks + 1, dtype=float)
    ord_F = np.zeros(n_blocks + 1, dtype=float)
    ord_C = np.zeros(n_blocks + 1, dtype=float)
    for snap in ledger["snapshots"]:
        if snap["cohort"] in ("active", "passive"):
            idx = int(snap["block"]) + 1
            ord_H[idx] += float(snap["H_y"])
            ord_F[idx] += float(snap["fee_flow_y"])
            ord_C[idx] += float(snap["flash_cost_y"])

    rows: List[Dict[str, Any]] = []
    for t in range(start_block, end_block):
        p_open = float(dex[t - 1])
        m_open = float(cex[t - 1])
        z_t = math.log(p_open) - math.log(m_open)
        g_t = abs(z_t)
        if z_t > 0.0:
            f_tox_prev = float(f_xy[t - 1])
            f_tox_curr = float(f_xy[t])
            f_disc_curr = float(f_yx[t])
        elif z_t < 0.0:
            f_tox_prev = float(f_yx[t - 1])
            f_tox_curr = float(f_yx[t])
            f_disc_curr = float(f_xy[t])
        else:
            f_tox_prev = float(f_mid[t - 1])
            f_tox_curr = float(f_mid[t])
            f_disc_curr = float(f_mid[t])

        b_prev_log = -math.log1p(-f_tox_prev)
        B_dir = max(0.0, g_t - b_prev_log)
        dH = float(ord_H[t + 1] - ord_H[t])
        dF = float(ord_F[t + 1] - ord_F[t])
        dC = float(ord_C[t + 1] - ord_C[t])
        lvr_res = dF - dH - dC
        rows.append(
            {
                "block": t,
                "raw_gap_log": g_t,
                "raw_gap_bps": 1e4 * g_t,
                "excess_gap_dir_log": B_dir,
                "excess_gap_dir_bps": 1e4 * B_dir,
                "f_toxic_prev": f_tox_prev,
                "f_toxic_applied": f_tox_curr,
                "f_discount_applied": f_disc_curr,
                "f_midpoint_applied": float(f_mid[t]),
                "dH_ordinary_y": dH,
                "dFee_ordinary_y": dF,
                "lvr_flow_residual_y": lvr_res,
            }
        )

    window_lvr = (
        (ord_F[end_block] - ord_F[start_block])
        - (ord_H[end_block] - ord_H[start_block])
        - (ord_C[end_block] - ord_C[start_block])
    )
    _close(sum(r["lvr_flow_residual_y"] for r in rows), float(window_lvr), "directional A12 LVR sum")
    return rows


def _corr_pair(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    n = int(xa.size)
    if n < 2 or float(np.ptp(xa)) == 0.0 or float(np.ptp(ya)) == 0.0:
        return {"status": "constant_series_undefined", "pearson_r": None, "spearman_rho": None}
    pr = float(pearsonr(xa, ya).statistic)
    sr = float(spearmanr(xa, ya).statistic)
    if not (math.isfinite(pr) and math.isfinite(sr)):
        return {"status": "constant_series_undefined", "pearson_r": None, "spearman_rho": None}
    return {"status": "ok", "pearson_r": pr, "spearman_rho": sr}


def _directional_binned_profile(block_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    total = len(block_rows)
    out: List[Dict[str, Any]] = []
    for idx in range(len(BIN_EDGES_BPS) - 1):
        lo, hi = BIN_EDGES_BPS[idx], BIN_EDGES_BPS[idx + 1]
        if idx == len(BIN_EDGES_BPS) - 2:
            sub = [r for r in block_rows if r["raw_gap_bps"] >= lo]
        else:
            sub = [r for r in block_rows if lo <= r["raw_gap_bps"] < hi]
        cnt = len(sub)
        sum_lvr = sum(r["lvr_flow_residual_y"] for r in sub)
        sum_fee = sum(r["dFee_ordinary_y"] for r in sub)
        sum_dh = sum(r["dH_ordinary_y"] for r in sub)
        out.append(
            {
                "bin_index": idx,
                "bin_label": BIN_LABELS[idx],
                "bin_lo_bps": lo,
                "bin_hi_bps": hi,
                "block_count": cnt,
                "block_share": (cnt / total) if total > 0 else None,
                "mean_raw_gap_bps": statistics.mean(r["raw_gap_bps"] for r in sub) if cnt > 0 else None,
                "mean_excess_gap_dir_bps": statistics.mean(r["excess_gap_dir_bps"] for r in sub) if cnt > 0 else None,
                "mean_f_toxic_applied_bps": (
                    statistics.mean(1e4 * r["f_toxic_applied"] for r in sub) if cnt > 0 else None
                ),
                "mean_f_discount_applied_bps": (
                    statistics.mean(1e4 * r["f_discount_applied"] for r in sub) if cnt > 0 else None
                ),
                "mean_f_midpoint_applied_bps": (
                    statistics.mean(1e4 * r["f_midpoint_applied"] for r in sub) if cnt > 0 else None
                ),
                "mean_lvr_flow_y": statistics.mean(r["lvr_flow_residual_y"] for r in sub) if cnt > 0 else None,
                "mean_fee_flow_y": statistics.mean(r["dFee_ordinary_y"] for r in sub) if cnt > 0 else None,
                "mean_dH_ordinary_y": statistics.mean(r["dH_ordinary_y"] for r in sub) if cnt > 0 else None,
                "sum_lvr_flow_y": sum_lvr,
                "sum_fee_flow_y": sum_fee,
                "sum_dH_ordinary_y": sum_dh,
                "fee_coverage_ratio": (sum_fee / sum_lvr) if sum_lvr > 0.0 else None,
            }
        )
    return out


# --------------------------------------------------------------------------- Aggregation & reports
def _sample_stats(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return {"n": 0, "mean": None, "SD": None, "MCSE": None}
    mean = float(np.mean(clean))
    if n < 2:
        return {"n": n, "mean": mean, "SD": None, "MCSE": None}
    sd = float(np.std(clean, ddof=1))
    return {"n": n, "mean": mean, "SD": sd, "MCSE": sd / math.sqrt(n)}


def build_reports(
    cfg: Mapping[str, Any],
    base: Mapping[str, Any],
    output_dir: Path,
    frozen: Mapping[str, Any],
) -> Dict[str, Any]:
    """Read all verified cells and write publication-ready CSV/JSON reports atomically."""
    start_block = int(cfg["start_block"])
    end_block = int(cfg["blocks"])
    cal_jobs = enumerate_calibration_jobs(cfg)
    eval_jobs = enumerate_evaluation_jobs(cfg)
    all_jobs = cal_jobs + eval_jobs
    blocks_map = enumerate_evaluation_blocks(cfg)
    job_to_blocks: Dict[str, List[str]] = defaultdict(list)
    for bname, members in blocks_map.items():
        for j in members:
            job_to_blocks[j["job_id"]].append(bname)

    replica_rows: List[Dict[str, Any]] = []
    a12_signal_rows: List[Dict[str, Any]] = []
    a12_bin_rows: List[Dict[str, Any]] = []
    quarter_rows: List[Dict[str, Any]] = []
    step_q = (end_block - start_block) // 4
    quarters = [(start_block + i * step_q, start_block + (i + 1) * step_q) for i in range(4)]

    for job in all_jobs:
        params = build_sim_params(cfg, base, job, frozen if job["split"] == "evaluation" else None)
        attempt_dir = is_cell_complete(output_dir, job, params, start_block, deep_verify=False)
        if attempt_dir is None:
            raise RuntimeError(f"Incomplete cell during report aggregation: {job['job_id']}")
        native = _load_json_strict(attempt_dir / "native.json")
        ledger = _load_json_strict(attempt_dir / "ledger.json")
        b_tags = "|".join(sorted(job_to_blocks.get(job["job_id"], [])))

        for est_name, a, z in (("analysis_window", start_block, end_block), ("lifetime_final", 0, end_block)):
            cohorts = _window_cohort_rows(ledger, a, z)
            ctx = _extract_run_window_context(native, ledger, params, a, z)
            for cname in REPORT_COHORTS:
                row = (
                    {
                        "split": job["split"],
                        "blocks_membership": b_tags,
                        "job_id": job["job_id"],
                        "model": job["model"],
                        "sensitivity": job["sensitivity"],
                        "kappa_bps_inv": SENSITIVITIES[job["sensitivity"]],
                        "jit": job["jit"],
                        "policy": job["policy"],
                        "seed": int(job["seed"]),
                        "estimator": est_name,
                        "start_block": a,
                        "end_block_exclusive": z,
                    }
                    | cohorts[cname]
                    | ctx
                )
                replica_rows.append(row)

        if job["split"] == "evaluation":
            # Directional A12 opening-gap signal and 6-bin conditional profile.
            b_rows = extract_directional_a12_blocks(native, ledger, start_block, end_block)
            g_vals = [r["raw_gap_log"] for r in b_rows]
            B_vals = [r["excess_gap_dir_log"] for r in b_rows]
            y_vals = [r["lvr_flow_residual_y"] for r in b_rows]
            f_vals = [r["dFee_ordinary_y"] for r in b_rows]
            c_raw = _corr_pair(g_vals, y_vals)
            c_exc = _corr_pair(B_vals, y_vals)
            c_fee = _corr_pair(g_vals, f_vals)
            hi_rows = [r for r in b_rows if r["raw_gap_bps"] >= 10.0]
            hi_lvr = sum(r["lvr_flow_residual_y"] for r in hi_rows)
            hi_fee = sum(r["dFee_ordinary_y"] for r in hi_rows)
            a12_signal_rows.append(
                {
                    "blocks_membership": b_tags,
                    "model": job["model"],
                    "sensitivity": job["sensitivity"],
                    "jit": job["jit"],
                    "policy": job["policy"],
                    "seed": int(job["seed"]),
                    "blocks_evaluated": len(b_rows),
                    "positive_excess_gap_dir_share": (
                        sum(1 for r in b_rows if r["excess_gap_dir_log"] > 0.0) / len(b_rows)
                    ),
                    "high_gap_ge10bps_share": len(hi_rows) / len(b_rows),
                    "high_gap_ge10bps_fee_coverage": (hi_fee / hi_lvr) if hi_lvr > 0.0 else None,
                    "mean_raw_gap_bps": statistics.mean(r["raw_gap_bps"] for r in b_rows),
                    "mean_excess_gap_dir_bps": statistics.mean(r["excess_gap_dir_bps"] for r in b_rows),
                    "mean_f_toxic_applied_bps": statistics.mean(1e4 * r["f_toxic_applied"] for r in b_rows),
                    "mean_f_discount_applied_bps": statistics.mean(1e4 * r["f_discount_applied"] for r in b_rows),
                    "raw_gap_status": c_raw["status"],
                    "pearson_raw_gap_lvr": c_raw["pearson_r"],
                    "spearman_raw_gap_lvr": c_raw["spearman_rho"],
                    "excess_gap_dir_status": c_exc["status"],
                    "pearson_excess_gap_dir_lvr": c_exc["pearson_r"],
                    "spearman_excess_gap_dir_lvr": c_exc["spearman_rho"],
                    "pearson_raw_gap_fee": c_fee["pearson_r"],
                    "spearman_raw_gap_fee": c_fee["spearman_rho"],
                }
            )
            for bprof in _directional_binned_profile(b_rows):
                a12_bin_rows.append(
                    {
                        "blocks_membership": b_tags,
                        "model": job["model"],
                        "sensitivity": job["sensitivity"],
                        "jit": job["jit"],
                        "policy": job["policy"],
                        "seed": int(job["seed"]),
                    }
                    | bprof
                )

            # Temporal quarter stationarity diagnostic on ordinary LPs.
            q_metrics = []
            for q_idx, (qa, qz) in enumerate(quarters, start=1):
                q_ord = _window_cohort_rows(ledger, qa, qz)["ordinary"]
                q_ctx = _extract_run_window_context(native, ledger, params, qa, qz)
                q_row = {
                    "model": job["model"],
                    "sensitivity": job["sensitivity"],
                    "jit": job["jit"],
                    "policy": job["policy"],
                    "seed": int(job["seed"]),
                    "quarter": f"Q{q_idx}",
                    "start_block": qa,
                    "end_block_exclusive": qz,
                    "H_y": q_ord["H_y"],
                    "fee_flow_y": q_ord["fee_flow_y"],
                    "lvr_flow_residual_y": q_ord["lvr_flow_residual_y"],
                    "effective_fee_vw_bps": q_ctx["effective_fee_vw_bps"],
                    "mean_fee_midpoint_bps": q_ctx["mean_fee_midpoint_bps"],
                    "smart_dex_share": q_ctx["smart_dex_share"],
                    "expected_noise_arrivals_total": q_ctx["expected_noise_arrivals_total"],
                }
                q_metrics.append(q_row)
                quarter_rows.append(q_row)
            quarter_rows.append(
                {
                    "model": job["model"],
                    "sensitivity": job["sensitivity"],
                    "jit": job["jit"],
                    "policy": job["policy"],
                    "seed": int(job["seed"]),
                    "quarter": "Q4_minus_Q1",
                    "start_block": start_block,
                    "end_block_exclusive": end_block,
                    "H_y": q_metrics[3]["H_y"] - q_metrics[0]["H_y"],
                    "fee_flow_y": q_metrics[3]["fee_flow_y"] - q_metrics[0]["fee_flow_y"],
                    "lvr_flow_residual_y": q_metrics[3]["lvr_flow_residual_y"] - q_metrics[0]["lvr_flow_residual_y"],
                    "effective_fee_vw_bps": (
                        q_metrics[3]["effective_fee_vw_bps"] - q_metrics[0]["effective_fee_vw_bps"]
                        if q_metrics[3]["effective_fee_vw_bps"] is not None
                        and q_metrics[0]["effective_fee_vw_bps"] is not None
                        else None
                    ),
                    "mean_fee_midpoint_bps": (
                        q_metrics[3]["mean_fee_midpoint_bps"] - q_metrics[0]["mean_fee_midpoint_bps"]
                    ),
                    "smart_dex_share": (
                        q_metrics[3]["smart_dex_share"] - q_metrics[0]["smart_dex_share"]
                        if q_metrics[3]["smart_dex_share"] is not None
                        and q_metrics[0]["smart_dex_share"] is not None
                        else None
                    ),
                    "expected_noise_arrivals_total": (
                        q_metrics[3]["expected_noise_arrivals_total"] - q_metrics[0]["expected_noise_arrivals_total"]
                    ),
                }
            )

    # Cross-seed summary table (evaluation split, analysis_window).
    eval_win = [r for r in replica_rows if r["split"] == "evaluation" and r["estimator"] == "analysis_window"]
    summary_metrics = (
        "H_y",
        "fee_flow_y",
        "lvr_flow_residual_y",
        "flash_cost_y",
        "fee_from_noise_y",
        "fee_from_smart_y",
        "fee_from_arb_y",
        "mean_fee_midpoint_bps",
        "effective_fee_vw_bps",
        "effective_fee_noise_vw_bps",
        "effective_fee_smart_vw_bps",
        "effective_fee_arb_vw_bps",
        "mean_abs_fee_spread_bps",
        "mean_abs_gap_bps",
        "max_abs_gap_bps",
        "end_abs_gap_bps",
        "smart_dex_share",
        "expected_noise_arrivals_total",
        "noise_dex_swaps_total",
        "arb_dex_swaps_total",
        "arb_pnl_win",
        "noise_pnl_win",
        "smart_pnl_win",
        "frac_any_side_at_f_min",
        "frac_implied_rebate_regime",
    )
    grouped: Dict[Tuple[str, str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in eval_win:
        grouped[row["model"], row["sensitivity"], row["jit"], row["policy"], row["cohort"]].append(row)

    summary_rows: List[Dict[str, Any]] = []
    for key in sorted(grouped):
        model, sens, jit_flag, pol, cohort = key
        sub = sorted(grouped[key], key=lambda r: r["seed"])
        out_row: Dict[str, Any] = {
            "model": model,
            "sensitivity": sens,
            "jit": jit_flag,
            "policy": pol,
            "cohort": cohort,
            "n_seeds": len(sub),
        }
        for metric in summary_metrics:
            st = _sample_stats([r[metric] for r in sub])
            out_row[f"{metric}_mean"] = st["mean"]
            out_row[f"{metric}_SD"] = st["SD"]
            out_row[f"{metric}_MCSE"] = st["MCSE"]
        summary_rows.append(out_row)

    # Within-seed paired policy contrasts (evaluation split, analysis_window).
    contrast_pairs = (
        ("linear_asymmetric", "matched_betancourt"),
        ("linear_asymmetric", "toxicity"),
        ("linear_asymmetric", "matched_toxicity"),
        ("toxicity", "matched_toxicity"),
        ("linear_asymmetric", "static_1bps"),
        ("linear_asymmetric", "static_5bps"),
        ("linear_asymmetric", "static_15bps"),
    )
    contrast_metrics = (
        "H_y",
        "fee_flow_y",
        "lvr_flow_residual_y",
        "fee_from_noise_y",
        "fee_from_smart_y",
        "fee_from_arb_y",
        "smart_dex_share",
        "expected_noise_arrivals_total",
        "noise_dex_swaps_total",
        "effective_fee_vw_bps",
        "effective_fee_arb_vw_bps",
        "effective_fee_noise_vw_bps",
        "mean_abs_gap_bps",
        "max_abs_gap_bps",
    )
    by_seed_index = {
        (r["model"], r["sensitivity"], r["jit"], r["policy"], r["cohort"], int(r["seed"])): r for r in eval_win
    }
    eval_seeds = [int(s) for s in cfg["evaluation_seeds"]]
    cells_present = sorted({(r["model"], r["sensitivity"], r["jit"]) for r in eval_win})

    paired_rows: List[Dict[str, Any]] = []
    for model, sens, jit_flag in cells_present:
        for cohort in ("ordinary", "passive", "active"):
            if model == "Model0" and cohort == "active":
                continue
            for pol_a, pol_b in contrast_pairs:
                if not all((model, sens, jit_flag, p, cohort, eval_seeds[0]) in by_seed_index for p in (pol_a, pol_b)):
                    continue
                for metric in contrast_metrics:
                    diffs: List[float] = []
                    for s in eval_seeds:
                        va = by_seed_index[model, sens, jit_flag, pol_a, cohort, s][metric]
                        vb = by_seed_index[model, sens, jit_flag, pol_b, cohort, s][metric]
                        if va is not None and vb is not None:
                            diffs.append(float(va) - float(vb))
                    st = _sample_stats(diffs)
                    paired_rows.append(
                        {
                            "model": model,
                            "sensitivity": sens,
                            "jit": jit_flag,
                            "cohort": cohort,
                            "policy_a": pol_a,
                            "policy_b": pol_b,
                            "metric": metric,
                            "n": st["n"],
                            "mean_diff": st["mean"],
                            "SD_diff": st["SD"],
                            "MCSE_diff": st["MCSE"],
                            "min_diff": min(diffs) if diffs else None,
                            "max_diff": max(diffs) if diffs else None,
                            "pos_count": sum(1 for d in diffs if d > 0.0),
                            "neg_count": sum(1 for d in diffs if d < 0.0),
                        }
                    )

    # Block C: JIT counterfactual (Model1 moderate jit=on vs jit=off) and advantage erosion.
    jit_fieldnames = [
        "contrast_kind",
        "policy_or_pair",
        "cohort",
        "metric",
        "n",
        "mean",
        "SD",
        "MCSE",
        "pos_count",
        "neg_count",
    ]
    jit_rows: List[Dict[str, Any]] = []
    if any(r["jit"] == "on" for r in eval_win):
        for pol in CORE_FOUR_POLICIES:
            for cohort in ("ordinary", "passive", "active", "jit"):
                for metric in ("H_y", "fee_flow_y", "lvr_flow_residual_y", "flash_cost_y", "smart_dex_share"):
                    diffs = []
                    for s in eval_seeds:
                        v_on = by_seed_index["Model1", "moderate", "on", pol, cohort, s][metric]
                        v_off = by_seed_index["Model1", "moderate", "off", pol, cohort, s][metric]
                        if v_on is not None and v_off is not None:
                            diffs.append(float(v_on) - float(v_off))
                    st = _sample_stats(diffs)
                    jit_rows.append(
                        {
                            "contrast_kind": "jit_on_minus_off",
                            "policy_or_pair": pol,
                            "cohort": cohort,
                            "metric": metric,
                            "n": st["n"],
                            "mean": st["mean"],
                            "SD": st["SD"],
                            "MCSE": st["MCSE"],
                            "pos_count": sum(1 for d in diffs if d > 0.0),
                            "neg_count": sum(1 for d in diffs if d < 0.0),
                        }
                    )

        for dyn, ref in (
            ("linear_asymmetric", "matched_betancourt"),
            ("toxicity", "matched_toxicity"),
            ("linear_asymmetric", "toxicity"),
        ):
            for metric in ("H_y", "fee_flow_y", "lvr_flow_residual_y"):
                g_off_list, g_on_list, erosion_list = [], [], []
                for s in eval_seeds:
                    g_off = (
                        float(by_seed_index["Model1", "moderate", "off", dyn, "ordinary", s][metric])
                        - float(by_seed_index["Model1", "moderate", "off", ref, "ordinary", s][metric])
                    )
                    g_on = (
                        float(by_seed_index["Model1", "moderate", "on", dyn, "ordinary", s][metric])
                        - float(by_seed_index["Model1", "moderate", "on", ref, "ordinary", s][metric])
                    )
                    g_off_list.append(g_off)
                    g_on_list.append(g_on)
                    erosion_list.append(g_off - g_on)
                for label, vals in (
                    ("advantage_jit_off", g_off_list),
                    ("advantage_jit_on", g_on_list),
                    ("erosion_off_minus_on", erosion_list),
                ):
                    st = _sample_stats(vals)
                    jit_rows.append(
                        {
                            "contrast_kind": label,
                            "policy_or_pair": f"{dyn}_minus_{ref}",
                            "cohort": "ordinary",
                            "metric": metric,
                            "n": st["n"],
                            "mean": st["mean"],
                            "SD": st["SD"],
                            "MCSE": st["MCSE"],
                            "pos_count": sum(1 for d in vals if d > 0.0),
                            "neg_count": sum(1 for d in vals if d < 0.0),
                        }
                    )

    # Write all reports atomically.
    rep_dir = output_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_csv(rep_dir / "replicas.csv", replica_rows)
    _atomic_write_csv(rep_dir / "summary.csv", summary_rows)
    _atomic_write_csv(rep_dir / "paired_contrasts.csv", paired_rows)
    _atomic_write_csv(rep_dir / "jit_erosion.csv", jit_rows, fieldnames=jit_fieldnames)
    _atomic_write_csv(rep_dir / "a12_directional_signal.csv", a12_signal_rows)
    _atomic_write_csv(rep_dir / "a12_directional_bins.csv", a12_bin_rows)
    _atomic_write_csv(rep_dir / "temporal_quarters.csv", quarter_rows)

    max_cons_err = max(float(r["conservation_err_y"]) for r in replica_rows)
    campaign_summary = {
        "contract": CONTRACT,
        "scope": cfg["scope"],
        "noise_demand_mode": str(cfg["noise_demand_mode"]),
        "blocks": end_block,
        "start_block": start_block,
        "calibration_runs": len(cal_jobs),
        "evaluation_runs": len(eval_jobs),
        "total_unique_runs": len(all_jobs),
        "max_conservation_err_y": max_cons_err,
        "frozen_benchmarks_bps": {
            ckey: {
                "matched_betancourt_bps": round(v["matched_betancourt_bps"], 6),
                "matched_betancourt_midpoint_ref_bps": round(v["matched_betancourt_midpoint_ref_bps"], 6),
                "matched_toxicity_bps": round(v["matched_toxicity_bps"], 6),
                "matched_toxicity_vw_ref_bps": round(v["matched_toxicity_vw_ref_bps"], 6),
            }
            for ckey, v in frozen["cells"].items()
        },
        "key_model1_ordinary_H_y": {
            f"{r['sensitivity']}__{r['jit']}__{r['policy']}": {
                "n": r["n_seeds"],
                "H_y_mean": r["H_y_mean"],
                "H_y_MCSE": r["H_y_MCSE"],
                "fee_flow_y_mean": r["fee_flow_y_mean"],
                "lvr_flow_residual_y_mean": r["lvr_flow_residual_y_mean"],
                "effective_fee_vw_bps_mean": r["effective_fee_vw_bps_mean"],
                "smart_dex_share_mean": r["smart_dex_share_mean"],
                "frac_any_side_at_f_min_mean": r["frac_any_side_at_f_min_mean"],
            }
            for r in summary_rows
            if r["model"] == "Model1" and r["cohort"] == "ordinary"
        },
    }
    _atomic_write_json(rep_dir / "campaign_summary.json", campaign_summary)

    report_hashes = {name: sha256_file(rep_dir / name) for name in REPORT_FILES}
    receipt = {
        "contract": CONTRACT,
        "scope": cfg["scope"],
        "total_unique_runs": len(all_jobs),
        "benchmarks_frozen_sha256": sha256_file(output_dir / "benchmarks_frozen.json"),
        "report_hashes": report_hashes,
    }
    _atomic_write_json(rep_dir / "complete.json", receipt)
    return receipt


# --------------------------------------------------------------------------- Manifest & CLI orchestration
def _build_manifest(cfg: Mapping[str, Any], base: Mapping[str, Any], scen_path: Path) -> Dict[str, Any]:
    cal_jobs = enumerate_calibration_jobs(cfg)
    eval_jobs = enumerate_evaluation_jobs(cfg)
    src_hashes = {rel: sha256_file(_inside(ROOT, rel)) for rel in SOURCE_FILES_TO_HASH}
    src_hashes[cfg["source_scenario"]] = sha256_file(scen_path)
    return {
        "contract": CONTRACT,
        "schema_version": 1,
        "scope": cfg["scope"],
        "git_head": _git_head(),
        "python": sys.version,
        "config": dict(cfg),
        "config_sha256": canonical_digest(cfg),
        "base_parameters_sha256": canonical_digest(base),
        "source_hashes": src_hashes,
        "job_counts": {
            "calibration": len(cal_jobs),
            "evaluation": len(eval_jobs),
            "total": len(cal_jobs) + len(eval_jobs),
        },
    }


def verify_campaign(cfg: Mapping[str, Any], base: Mapping[str, Any], output_dir: Path) -> Dict[str, Any]:
    """Read-only full offline audit of manifest, cells, frozen benchmarks, and reports."""
    output_dir = Path(output_dir).resolve()
    manifest = _load_json_strict(output_dir / "manifest.json")
    if manifest.get("contract") != CONTRACT or manifest.get("config_sha256") != canonical_digest(cfg):
        raise ValueError("Manifest contract or config digest mismatch")

    start_block = int(cfg["start_block"])
    cal_jobs = enumerate_calibration_jobs(cfg)
    for job in cal_jobs:
        params = build_sim_params(cfg, base, job, None)
        if is_cell_complete(output_dir, job, params, start_block, deep_verify=True) is None:
            raise FileNotFoundError(f"Missing calibration cell {job['job_id']}")

    frozen = freeze_or_verify_benchmarks(cfg, base, output_dir, read_only=True)

    eval_jobs = enumerate_evaluation_jobs(cfg)
    for job in eval_jobs:
        params = build_sim_params(cfg, base, job, frozen)
        if is_cell_complete(output_dir, job, params, start_block, deep_verify=True) is None:
            raise FileNotFoundError(f"Missing evaluation cell {job['job_id']}")

    rep_dir = output_dir / "reports"
    receipt = _load_json_strict(rep_dir / "complete.json")
    if receipt.get("contract") != CONTRACT or receipt.get("scope") != cfg["scope"]:
        raise ValueError("Report completion receipt contract/scope mismatch")
    if receipt.get("benchmarks_frozen_sha256") != sha256_file(output_dir / "benchmarks_frozen.json"):
        raise ValueError("Report completion receipt benchmarks hash mismatch")
    if set(receipt.get("report_hashes", {})) != set(REPORT_FILES):
        raise ValueError("Report file set mismatch")
    for fname, expected in receipt["report_hashes"].items():
        if sha256_file(rep_dir / fname) != expected:
            raise ValueError(f"Report artifact hash mismatch: {fname}")

    return {
        "verified": True,
        "contract": CONTRACT,
        "scope": cfg["scope"],
        "calibration_cells_verified": len(cal_jobs),
        "evaluation_cells_verified": len(eval_jobs),
        "reports_verified": len(REPORT_FILES),
    }


def run_campaign(
    cfg: Mapping[str, Any],
    output_dir: Path,
    *,
    validate_only: bool = False,
    resume: bool = False,
    verify_only: bool = False,
) -> Dict[str, Any]:
    scen_path, base = validate_config(cfg)
    cal_jobs = enumerate_calibration_jobs(cfg)
    eval_jobs = enumerate_evaluation_jobs(cfg)

    if validate_only:
        return {
            "validated": True,
            "contract": CONTRACT,
            "scope": cfg["scope"],
            "noise_demand_mode": str(cfg["noise_demand_mode"]),
            "calibration_jobs": len(cal_jobs),
            "evaluation_jobs": len(eval_jobs),
            "total_unique_jobs": len(cal_jobs) + len(eval_jobs),
            "workers": int(cfg["workers"]),
            "blocks": int(cfg["blocks"]),
            "start_block": int(cfg["start_block"]),
        }

    output_dir = Path(output_dir).resolve()
    if verify_only:
        return verify_campaign(cfg, base, output_dir)

    if output_dir.exists():
        if not resume:
            raise FileExistsError(
                f"Output directory already exists (use --resume or choose a fresh directory): {output_dir}"
            )
        existing_manifest = _load_json_strict(output_dir / "manifest.json")
        if existing_manifest.get("config_sha256") != canonical_digest(cfg):
            raise ValueError("Cannot --resume into an output directory initialized with a different config")
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = _build_manifest(cfg, base, scen_path)
        _atomic_write_json(output_dir / "manifest.json", manifest)

    t0 = time.monotonic()
    workers = int(cfg["workers"])
    cal_tasks = [(str(output_dir), dict(cfg), base, job, None) for job in cal_jobs]
    cal_res = _map_jobs(cal_tasks, workers, stage_label="cal")

    frozen = freeze_or_verify_benchmarks(cfg, base, output_dir, read_only=False)

    eval_tasks = [(str(output_dir), dict(cfg), base, job, frozen) for job in eval_jobs]
    eval_res = _map_jobs(eval_tasks, workers, stage_label="eval")

    report_receipt = build_reports(cfg, base, output_dir, frozen)
    verify_res = verify_campaign(cfg, base, output_dir)
    elapsed = round(time.monotonic() - t0, 3)

    return {
        "completed": True,
        "elapsed_seconds": elapsed,
        "calibration_computed": sum(1 for r in cal_res if r["status"] == "computed"),
        "calibration_cached": sum(1 for r in cal_res if r["status"] == "cached"),
        "evaluation_computed": sum(1 for r in eval_res if r["status"] == "computed"),
        "evaluation_cached": sum(1 for r in eval_res if r["status"] == "cached"),
        "verification": verify_res,
        "reports": report_receipt,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Resumable, SHA-256-verified campaign for Betancourt directional dynamic fees."
    )
    parser.add_argument("--config", required=True, help="Path to betancourt_campaign_v1 YAML config.")
    parser.add_argument("--output", required=True, help="Target output directory (never silently overwritten).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true", help="Validate config & print job counts; zero writes.")
    mode.add_argument("--resume", action="store_true", help="Resume an existing compatible output directory.")
    mode.add_argument("--verify", action="store_true", help="Read-only SHA-256 & accounting audit of completed output.")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    summary = run_campaign(
        cfg,
        Path(args.output),
        validate_only=args.validate_only,
        resume=args.resume,
        verify_only=args.verify,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
