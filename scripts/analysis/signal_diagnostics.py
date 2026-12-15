"""A12 opening price-gap signal vs block flow LVR diagnostics and band visibility.

Computes Pearson and Spearman correlations and binned conditional profiles of:
- X_raw: opening absolute log-gap g_t = |ln(DEX_close[t-1]) - ln(CEX_close[t-1])|
- X_excess: opening excess log-gap B_t = max(0, g_t - (-ln(1 - f[t-1])))
- Y: block-t ordinary-LP flow LVR residual (dFee_flow_y - dH_y - dFlash_cost_y)
across all four fee schedules (matched_toxicity [static 5.5722 bps],
volatility_dex, volatility_cex, toxicity) on fresh seeds 1701-1703 (T=1500,
window [300,1500)), and reconciles against the retained T=13000 ([3000,13000))
long trajectories from A08 (0.5) and A09 (1.0).
Also generates high-visibility no-arbitrage band diagnostics (R1.11).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import shutil
import statistics
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.stats import pearsonr, spearmanr

from core.accounting import write_replica_csv
from core.accounting_indexed import verify_accounting
from scripts.analysis import benchmark_fees as b
from scripts.analysis import close_fee_benchmarks as w
from scripts.analysis import demand_mix as d
from scripts.analysis import lp_composition as a
from scripts.analysis import parallel_fee_benchmarks as parallel

ROOT = b.ROOT
POLICIES = ['matched_toxicity', 'volatility_dex', 'volatility_cex', 'toxicity']
SEEDS = [1701, 1702, 1703]
SCOPE = 'pilot_1500_300_v1'
MATCHED = a.MATCHED
NATIVE = d.NATIVE + ['DEX_price', 'CEX_price']
CONTRACT = 'A12_opening_gap_lvr_diagnostics_v1'
DESIGN_FILE = 'configs/experiments/jedc_A12_signal_diagnostics_v1.yml'
LN_TICK = math.log(1.0001)
BIN_EDGES_BPS = [0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 1000.0]
BIN_LABELS = ['[0,2)', '[2,5)', '[5,10)', '[10,20)', '[20,40)', '[40,+inf)']


def validate_design(c: Mapping[str, Any]) -> None:
    fields = {'schema_version', 'scope', 'model', 'policies', 'seeds',
              'blocks', 'start_block', 'workers', 'baseline'}
    if (not isinstance(c, dict) or set(c) != fields or type(c['schema_version']) is not int
            or c['schema_version'] != 1 or c['model'] != 'Model1'
            or c['policies'] != POLICIES or c['seeds'] != SEEDS
            or any(type(s) is not int for s in c['seeds']) or c['baseline'] != a.j.BASELINE):
        raise ValueError('Require exact A12 4-policy Model1 matrix, fresh seeds and frozen baseline')
    if type(c['workers']) is not int or c['workers'] not in [1, 2, 4, 6]:
        raise ValueError('Require 1, 2, 4 or 6 workers')
    if type(c['blocks']) is not int or type(c['start_block']) is not int:
        raise ValueError('Require integer horizon/start')
    if c['scope'] == SCOPE:
        if (c['blocks'], c['start_block']) != (1500, 300):
            raise ValueError('A12 pilot scope requires T1500/start300')
    elif c['scope'] == 'technical_smoke':
        if not 2 <= c['blocks'] <= 8 or not 1 <= c['start_block'] < c['blocks']:
            raise ValueError('Technical smoke requires T2..8 and start_block >= 1')
    else:
        raise ValueError('Unapproved A12 scope')


def plan(c: Mapping[str, Any]) -> List[Dict[str, Any]]:
    validate_design(c)
    return [dict(model='Model1', passive_share=0.5, policy=p, seed=s)
            for p in POLICIES for s in c['seeds']]


def check_fresh_seeds(seeds: Sequence[int], root: Path = ROOT) -> Dict[str, str]:
    root = Path(root)

    def declared(obj: Any) -> set[int]:
        values: set[int] = set()
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key == 'seed' or key == 'seeds' or key.endswith('_seeds'):
                    values.update(x for x in (value if isinstance(value, list) else [value]) if type(x) is int)
                else:
                    values.update(declared(value))
        elif isinstance(obj, list):
            for value in obj:
                values.update(declared(value))
        return values

    hashes: Dict[str, str] = {}
    paths = (set(root.glob('configs/**/*.yml')) | set(root.glob('configs/**/*.yaml'))
             | set(root.glob('abm_results/**/manifest.json')))
    for path in sorted(paths):
        rel = str(path.relative_to(root))
        if (rel == DESIGN_FILE or 'source_snapshot' in path.parts or 'historical' in path.parts
                or 'jedc_revision_A12_signal' in path.parts):
            continue
        obj = yaml.safe_load(path.read_text())
        if isinstance(obj, dict) and obj.get('contract') == CONTRACT:
            continue
        if set(seeds) & declared(obj):
            raise ValueError('A12 seed overlap: ' + rel)
        hashes[rel] = w.sha(path)
    return hashes


def inputs(c: Mapping[str, Any]):
    validate_design(c)
    control = yaml.safe_load((ROOT / a.DESIGN_FILE).read_text())
    return a.inputs(control)


def parameters(c: Mapping[str, Any], base: Mapping[str, Any], frozen: Mapping[str, Any], job: Mapping[str, Any]) -> Dict[str, Any]:
    if job not in plan(c):
        raise ValueError('Unknown A12 job')
    if job['policy'] == 'matched_toxicity':
        override = dict(fee_mode='static', f0=MATCHED, f_min=MATCHED, f_max=MATCHED)
    elif job['policy'] in ('volatility_dex', 'volatility_cex', 'toxicity'):
        override = dict(fee_mode=job['policy'])
    else:
        raise ValueError('Unsupported A12 policy: ' + str(job['policy']))
    return b._run_params(base, c, 'Model1', job['seed'], override) | dict(
        passive_lp_share=0.5, external_impact_scale=1.0, noise_fee_kappa=0.0,
        smart_trades_per_second=0.16, noise_trades_per_second=0.16,
        config_name='jedc_revision_A12_signal', record_keys=NATIVE)


def extract_block_signal_and_lvr(
    native: Mapping[str, Any],
    ledger: Mapping[str, Any],
    start_block: int,
    end_block: int,
) -> List[Dict[str, Any]]:
    """Extract block-open gap signals and block ordinary-LP flow LVR residuals.

    At block t >= 1:
    - P_open[t] = DEX_price[t-1]
    - m_open[t] = CEX_price[t-1]
    - f_prev[t] = fee_series[t-1]
    - raw_gap_log[t] = |ln(P_open[t]) - ln(m_open[t])|
    - inherited_band_log[t] = -ln(1 - f_prev[t])
    - excess_gap_log[t] = max(0.0, raw_gap_log[t] - inherited_band_log[t])
    - lvr_flow_residual_y[t] = dFee_flow_y[t] - dH_y[t] - dFlash_cost_y[t] (ordinary = active + passive)
    """
    if start_block < 1 or end_block <= start_block or end_block > int(ledger['completed_blocks']):
        raise ValueError(f'Invalid block window [{start_block}, {end_block}) for completed={ledger["completed_blocks"]}')
    dex = [float(x) for x in native['DEX_price']]
    cex = [float(x) for x in native['CEX_price']]
    fee = [float(x) for x in native['fee_series']]
    n_blocks = int(ledger['completed_blocks'])
    if len(dex) != n_blocks or len(cex) != n_blocks or len(fee) != n_blocks:
        raise ValueError('Native price/fee series length mismatch')

    ord_H = np.zeros(n_blocks + 1, dtype=float)
    ord_F = np.zeros(n_blocks + 1, dtype=float)
    ord_C = np.zeros(n_blocks + 1, dtype=float)
    seen = defaultdict(set)
    for snap in ledger['snapshots']:
        cohort = snap['cohort']
        block = int(snap['block'])
        if cohort in ('active', 'passive') and -1 <= block < n_blocks:
            seen[block].add(cohort)
            idx = block + 1
            ord_H[idx] += float(snap['H_y'])
            ord_F[idx] += float(snap['fee_flow_y'])
            ord_C[idx] += float(snap['flash_cost_y'])
    for block in range(start_block - 1, end_block):
        if seen[block] != {'active', 'passive'}:
            raise ValueError(f'Missing ordinary snapshots at block {block}')

    rows: List[Dict[str, Any]] = []
    for t in range(start_block, end_block):
        p_open = dex[t - 1]
        m_open = cex[t - 1]
        f_prev = fee[t - 1]
        f_curr = fee[t]
        if p_open <= 0.0 or m_open <= 0.0 or not (0.0 <= f_prev < 1.0) or not (0.0 <= f_curr < 1.0):
            raise ValueError(f'Invalid price/fee state at block {t}')
        g_log = abs(math.log(p_open) - math.log(m_open))
        b_prev_log = -math.log1p(-f_prev)
        B_log = max(0.0, g_log - b_prev_log)
        dH = float(ord_H[t + 1] - ord_H[t])
        dF = float(ord_F[t + 1] - ord_F[t])
        dC = float(ord_C[t + 1] - ord_C[t])
        lvr_res = dF - dH - dC
        rows.append({
            'block': t,
            'p_open': p_open,
            'm_open': m_open,
            'f_prev': f_prev,
            'f_applied': f_curr,
            'raw_gap_log': g_log,
            'raw_gap_bps': 1e4 * g_log,
            'raw_gap_ticks': g_log / LN_TICK,
            'inherited_band_log': b_prev_log,
            'inherited_band_bps': 1e4 * b_prev_log,
            'excess_gap_log': B_log,
            'excess_gap_bps': 1e4 * B_log,
            'excess_gap_ticks': B_log / LN_TICK,
            'dH_ordinary_y': dH,
            'dFee_ordinary_y': dF,
            'lvr_flow_residual_y': lvr_res,
        })
    window_lvr = (ord_F[end_block] - ord_F[start_block]) - (ord_H[end_block] - ord_H[start_block]) - (ord_C[end_block] - ord_C[start_block])
    if not math.isclose(sum(r['lvr_flow_residual_y'] for r in rows), float(window_lvr), abs_tol=1e-7, rel_tol=1e-9):
        raise ValueError('Block flow LVR sum does not match window endpoint LVR residual')
    return rows


def compute_correlation_pair(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    """Compute Pearson and Spearman correlations without dropping zeros/negatives or adding epsilon."""
    if len(x) != len(y):
        raise ValueError('Series length mismatch')
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError('Non-finite values in correlation inputs')
    n = int(x_arr.size)
    if n < 2 or float(np.max(x_arr) - np.min(x_arr)) == 0.0 or float(np.max(y_arr) - np.min(y_arr)) == 0.0:
        return dict(n=n, status='constant_series_undefined', pearson_r=None, spearman_rho=None)
    pr = float(pearsonr(x_arr, y_arr).statistic)
    sr = float(spearmanr(x_arr, y_arr).statistic)
    if not (math.isfinite(pr) and math.isfinite(sr)):
        return dict(n=n, status='constant_series_undefined', pearson_r=None, spearman_rho=None)
    return dict(n=n, status='ok', pearson_r=pr, spearman_rho=sr)


def compute_binned_profile(block_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Compute binned conditional averages of flow LVR, fee flow and dH across opening gap bins."""
    out: List[Dict[str, Any]] = []
    total = len(block_rows)
    for idx in range(len(BIN_EDGES_BPS) - 1):
        lo, hi = BIN_EDGES_BPS[idx], BIN_EDGES_BPS[idx + 1]
        if idx == len(BIN_EDGES_BPS) - 2:
            subset = [r for r in block_rows if r['raw_gap_bps'] >= lo]
        else:
            subset = [r for r in block_rows if lo <= r['raw_gap_bps'] < hi]
        cnt = len(subset)
        out.append({
            'bin_index': idx,
            'bin_label': BIN_LABELS[idx],
            'bin_lo_bps': lo,
            'bin_hi_bps': hi,
            'block_count': cnt,
            'block_share': cnt / total if total > 0 else None,
            'mean_raw_gap_bps': statistics.mean(r['raw_gap_bps'] for r in subset) if cnt > 0 else None,
            'mean_excess_gap_bps': statistics.mean(r['excess_gap_bps'] for r in subset) if cnt > 0 else None,
            'mean_f_applied_bps': statistics.mean(1e4 * r['f_applied'] for r in subset) if cnt > 0 else None,
            'mean_lvr_flow_y': statistics.mean(r['lvr_flow_residual_y'] for r in subset) if cnt > 0 else None,
            'mean_fee_flow_y': statistics.mean(r['dFee_ordinary_y'] for r in subset) if cnt > 0 else None,
            'mean_dH_ordinary_y': statistics.mean(r['dH_ordinary_y'] for r in subset) if cnt > 0 else None,
            'sum_lvr_flow_y': sum(r['lvr_flow_residual_y'] for r in subset),
            'sum_fee_flow_y': sum(r['dFee_ordinary_y'] for r in subset),
            'sum_dH_ordinary_y': sum(r['dH_ordinary_y'] for r in subset),
        })
    return out


def _home(root: Path, job: Mapping[str, Any]) -> Path:
    return b._inside(root, Path('runs') / job['policy'] / f"seed{job['seed']}")


def _job(args):
    root, c, base, frozen, count, job, execute = args
    home = _home(Path(root), job)
    params = parameters(c, base, frozen, job) | dict(results_root=str(home / 'simulation'))
    if execute:
        home.mkdir(parents=True)
        native, draws, funnel = d.observe(params)
        b._write(home / 'effective_config.json', params)
        b._write(home / 'native.json', {k: native[k].tolist() if hasattr(native[k], 'tolist') else native[k] for k in NATIVE})
        shutil.copyfile(native['accounting']['path'], home / 'ledger.json')
        shutil.copyfile(native['rng_protocol']['receipt_path'], home / 'rng_receipt.json')
        b._write(home / 'draws.json', draws)
        b._write(home / 'funnel.json', funnel)
        b._write(home / 'complete.json', dict(hashes={name: w.sha(home / name) for name in d.FILES}))
    rows, funnel, receipt, initial = a._read(home, params, c, count, job)
    native = json.loads((home / 'native.json').read_text())
    ledger = json.loads((home / 'ledger.json').read_text())
    block_rows = extract_block_signal_and_lvr(native, ledger, c['start_block'], c['blocks'])
    g_vals = [r['raw_gap_log'] for r in block_rows]
    B_vals = [r['excess_gap_log'] for r in block_rows]
    y_vals = [r['lvr_flow_residual_y'] for r in block_rows]
    f_vals = [r['dFee_ordinary_y'] for r in block_rows]
    corr_raw = compute_correlation_pair(g_vals, y_vals)
    corr_exc = compute_correlation_pair(B_vals, y_vals)
    corr_fee = compute_correlation_pair(g_vals, f_vals)
    corr_row = {
        'dataset': c['scope'],
        'policy': job['policy'],
        'seed': job['seed'],
        'start_block': c['start_block'],
        'end_block': c['blocks'],
        'blocks_evaluated': len(block_rows),
        'zero_raw_gap_blocks': sum(1 for r in block_rows if r['raw_gap_log'] == 0.0),
        'positive_excess_gap_blocks': sum(1 for r in block_rows if r['excess_gap_log'] > 0.0),
        'negative_lvr_blocks': sum(1 for r in block_rows if r['lvr_flow_residual_y'] < 0.0),
        'mean_raw_gap_bps': statistics.mean(r['raw_gap_bps'] for r in block_rows),
        'mean_excess_gap_bps': statistics.mean(r['excess_gap_bps'] for r in block_rows),
        'mean_applied_fee_bps': statistics.mean(1e4 * r['f_applied'] for r in block_rows),
        'window_fee_flow_y': sum(r['dFee_ordinary_y'] for r in block_rows),
        'window_lvr_flow_y': sum(r['lvr_flow_residual_y'] for r in block_rows),
        'window_H_ordinary_y': sum(r['dH_ordinary_y'] for r in block_rows),
        'raw_gap_status': corr_raw['status'],
        'pearson_raw_gap_lvr': corr_raw['pearson_r'],
        'spearman_raw_gap_lvr': corr_raw['spearman_rho'],
        'excess_gap_status': corr_exc['status'],
        'pearson_excess_gap_lvr': corr_exc['pearson_r'],
        'spearman_excess_gap_lvr': corr_exc['spearman_rho'],
        'pearson_raw_gap_fee': corr_fee['pearson_r'],
        'spearman_raw_gap_fee': corr_fee['spearman_rho'],
    }
    bins = [dict(dataset=c['scope'], policy=job['policy'], seed=job['seed'], **b_row)
            for b_row in compute_binned_profile(block_rows)]
    return rows, funnel, receipt, initial, corr_row, bins


def summarize_correlations(corr_rows: Sequence[Mapping[str, Any]], dataset_label: str, policies: Sequence[str], seeds: Sequence[int]) -> List[Dict[str, Any]]:
    summary: List[Dict[str, Any]] = []
    metrics = [
        'pearson_raw_gap_lvr', 'spearman_raw_gap_lvr',
        'pearson_excess_gap_lvr', 'spearman_excess_gap_lvr',
        'pearson_raw_gap_fee', 'spearman_raw_gap_fee',
        'mean_raw_gap_bps', 'mean_excess_gap_bps', 'mean_applied_fee_bps',
        'positive_excess_gap_blocks', 'negative_lvr_blocks',
        'window_fee_flow_y', 'window_lvr_flow_y', 'window_H_ordinary_y',
    ]
    index = {(r['policy'], int(r['seed'])): r for r in corr_rows}
    for pol in policies:
        for m in metrics:
            vals = [index[pol, s][m] for s in seeds]
            stat = b._stats(vals)
            summary.append({
                'dataset': dataset_label,
                'policy': pol,
                'metric': m,
                'n': stat['n'],
                'available': stat['available'],
                'status': stat['status'],
                'ddof': 1,
                'mean': stat['mean'],
                'SD': stat['SD'],
                'MCSE': stat['SD'] / math.sqrt(stat['n']) if stat['SD'] is not None else None,
            })
    return summary


def analyze_retained_long_a08_a09() -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Read-only extraction of A12 signal-vs-LVR metrics on certified T=13000 runs from A08(0.5) and A09(1.0)."""
    sources = [
        ('A08_long_q0.5', ROOT / 'abm_results/scenarios/jedc_revision_A08_lp_composition/long_13000_3000_10workers_v1/runs/0.5', [1501, 1502, 1503]),
        ('A09_long_impact1.0', ROOT / 'abm_results/scenarios/jedc_revision_A09_impact/long_13000_3000_10workers_v1/runs/1.0', [1601, 1602, 1603]),
    ]
    corr_rows: List[Dict[str, Any]] = []
    bin_rows: List[Dict[str, Any]] = []
    for ds_label, base_dir, seeds in sources:
        for pol in ['matched_toxicity', 'toxicity']:
            for s in seeds:
                home = base_dir / pol / f'seed{s}'
                native = json.loads((home / 'native.json').read_text())
                ledger = json.loads((home / 'ledger.json').read_text())
                block_rows = extract_block_signal_and_lvr(native, ledger, 3000, 13000)
                g_vals = [r['raw_gap_log'] for r in block_rows]
                B_vals = [r['excess_gap_log'] for r in block_rows]
                y_vals = [r['lvr_flow_residual_y'] for r in block_rows]
                f_vals = [r['dFee_ordinary_y'] for r in block_rows]
                c_raw = compute_correlation_pair(g_vals, y_vals)
                c_exc = compute_correlation_pair(B_vals, y_vals)
                c_fee = compute_correlation_pair(g_vals, f_vals)
                corr_rows.append({
                    'dataset': ds_label,
                    'policy': pol,
                    'seed': s,
                    'start_block': 3000,
                    'end_block': 13000,
                    'blocks_evaluated': len(block_rows),
                    'zero_raw_gap_blocks': sum(1 for r in block_rows if r['raw_gap_log'] == 0.0),
                    'positive_excess_gap_blocks': sum(1 for r in block_rows if r['excess_gap_log'] > 0.0),
                    'negative_lvr_blocks': sum(1 for r in block_rows if r['lvr_flow_residual_y'] < 0.0),
                    'mean_raw_gap_bps': statistics.mean(r['raw_gap_bps'] for r in block_rows),
                    'mean_excess_gap_bps': statistics.mean(r['excess_gap_bps'] for r in block_rows),
                    'mean_applied_fee_bps': statistics.mean(1e4 * r['f_applied'] for r in block_rows),
                    'window_fee_flow_y': sum(r['dFee_ordinary_y'] for r in block_rows),
                    'window_lvr_flow_y': sum(r['lvr_flow_residual_y'] for r in block_rows),
                    'window_H_ordinary_y': sum(r['dH_ordinary_y'] for r in block_rows),
                    'raw_gap_status': c_raw['status'],
                    'pearson_raw_gap_lvr': c_raw['pearson_r'],
                    'spearman_raw_gap_lvr': c_raw['spearman_rho'],
                    'excess_gap_status': c_exc['status'],
                    'pearson_excess_gap_lvr': c_exc['pearson_r'],
                    'spearman_excess_gap_lvr': c_exc['spearman_rho'],
                    'pearson_raw_gap_fee': c_fee['pearson_r'],
                    'spearman_raw_gap_fee': c_fee['spearman_rho'],
                })
                for b_row in compute_binned_profile(block_rows):
                    bin_rows.append(dict(dataset=ds_label, policy=pol, seed=s, **b_row))
    summary = (
        summarize_correlations([r for r in corr_rows if r['dataset'] == 'A08_long_q0.5'], 'A08_long_q0.5', ['matched_toxicity', 'toxicity'], [1501, 1502, 1503])
        + summarize_correlations([r for r in corr_rows if r['dataset'] == 'A09_long_impact1.0'], 'A09_long_impact1.0', ['matched_toxicity', 'toxicity'], [1601, 1602, 1603])
        + summarize_correlations(corr_rows, 'pooled_long_6seeds', ['matched_toxicity', 'toxicity'], [1501, 1502, 1503, 1601, 1602, 1603])
    )
    return corr_rows, summary, bin_rows


def plot_signal_lvr_diagnostics(
    corr_summary: Sequence[Mapping[str, Any]],
    bin_rows: Sequence[Mapping[str, Any]],
    output_stem: Path,
) -> None:
    """Render 4-panel binned conditional LVR residual vs opening price-gap across the 4 fee policies."""
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.8), sharex=True, sharey=False)
    axes_flat = axes.flatten()
    titles = {
        'matched_toxicity': '(a) Constant fee (5.57 bps mean-matched control)',
        'volatility_dex': '(b) DEX-volatility fee schedule',
        'volatility_cex': '(c) CEX-volatility fee schedule',
        'toxicity': '(d) Price-gap ("toxicity") fee schedule',
    }
    lvr_bar_color = '#d97706'
    fee_bar_color = '#64748b'
    stat_lookup = {(r['policy'], r['metric']): r for r in corr_summary}

    for ax, pol in zip(axes_flat, POLICIES):
        x_pos = np.arange(len(BIN_LABELS))
        means_lvr, sds_lvr, means_fee, counts = [], [], [], []
        for b_idx in range(len(BIN_LABELS)):
            seed_sub = [r for r in bin_rows if r['policy'] == pol and int(r['bin_index']) == b_idx]
            vals_lvr = [r['mean_lvr_flow_y'] for r in seed_sub if r['mean_lvr_flow_y'] is not None]
            vals_fee = [r['mean_fee_flow_y'] for r in seed_sub if r['mean_fee_flow_y'] is not None]
            tot_cnt = sum(int(r['block_count']) for r in seed_sub)
            counts.append(tot_cnt)
            means_lvr.append(statistics.mean(vals_lvr) if vals_lvr else 0.0)
            sds_lvr.append(statistics.stdev(vals_lvr) if len(vals_lvr) > 1 else 0.0)
            means_fee.append(statistics.mean(vals_fee) if vals_fee else 0.0)

        ax.bar(x_pos - 0.17, means_lvr, width=0.34, yerr=sds_lvr, capsize=3.5,
               color=lvr_bar_color, alpha=0.88, label='Mean block flow LVR residual ($Y_t$)')
        ax.bar(x_pos + 0.17, means_fee, width=0.34,
               color=fee_bar_color, alpha=0.78, label='Mean block fee flow ($\\Delta\\mathrm{Fee}_t$)')
        ax.axhline(0.0, color='#334155', linewidth=1.0, linestyle='--')

        y_top_max = max(
            [max(m_val, 0.0) + (sds_lvr[i] if i < len(sds_lvr) else 0.0) for i, m_val in enumerate(means_lvr)]
            + [max(f_val, 0.0) for f_val in means_fee]
            + [0.1]
        )
        y_bot_min = min([min(m_val, 0.0) - (sds_lvr[i] if i < len(sds_lvr) else 0.0) for i, m_val in enumerate(means_lvr)] + [-0.02])
        ax.set_ylim(y_bot_min - 0.05 * y_top_max, y_top_max * 1.48)

        for xi, (m_val, cnt) in enumerate(zip(means_lvr, counts)):
            y_offset = max(m_val, 0.0) + (sds_lvr[xi] if xi < len(sds_lvr) else 0.0)
            ax.text(xi - 0.17, y_offset + 0.02 * y_top_max,
                    f'n={cnt}', ha='center', va='bottom', fontsize=10.5, color='#1e293b')

        pr = stat_lookup[pol, 'pearson_raw_gap_lvr']
        sr = stat_lookup[pol, 'spearman_raw_gap_lvr']
        pe = stat_lookup[pol, 'pearson_excess_gap_lvr']
        se = stat_lookup[pol, 'spearman_excess_gap_lvr']
        info_text = (
            f"Raw gap $g_t$: $r={pr['mean']:.3f}\\pm{pr['SD']:.3f}$, $\\rho={sr['mean']:.3f}\\pm{sr['SD']:.3f}$\n"
            f"Excess gap $B_t$: $r={pe['mean']:.3f}\\pm{pe['SD']:.3f}$, $\\rho={se['mean']:.3f}\\pm{se['SD']:.3f}$"
        )
        ax.text(0.03, 0.96, info_text, transform=ax.transAxes, va='top', ha='left', fontsize=10.8,
                bbox=dict(boxstyle='round,pad=0.32', facecolor='#f8fafc', edgecolor='#cbd5e1', alpha=0.94))
        ax.set_title(titles[pol], fontsize=13.5, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(BIN_LABELS, fontsize=11.5)
        ax.tick_params(axis='y', labelsize=11.5)
        ax.set_ylabel('Token1 per block (mean $\\pm$ SD)', fontsize=12)
        ax.grid(True, axis='y', color='#cbd5e1', alpha=0.5, linewidth=0.7)

    axes_flat[2].set_xlabel('Opening log-price gap $g_t = |\\ln(P_t^{\\mathrm{open}}/m_t^{\\mathrm{open}})|$ (bps)', fontsize=12)
    axes_flat[3].set_xlabel('Opening log-price gap $g_t = |\\ln(P_t^{\\mathrm{open}}/m_t^{\\mathrm{open}})|$ (bps)', fontsize=12)
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, fontsize=12.5, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0.0, 0.055, 1.0, 0.99))
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix('.pdf'), bbox_inches='tight')
    fig.savefig(output_stem.with_suffix('.png'), dpi=220, bbox_inches='tight')
    plt.close(fig)


def plot_band_visibility_from_retained_zoom(zoom_csv: Path, output_stem: Path) -> None:
    """Render high-visibility 2x2 figure from retained microstructure_price_zoom_values.csv (R1.11)."""
    with zoom_csv.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))

    by_mode: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    for r in rows:
        by_mode[r['fee_mode']].append({
            'block': int(r['block']),
            'cex_price': float(r['cex_price']),
            'dex_price': float(r['dex_price']),
            'band_low': float(r['band_low']),
            'band_high': float(r['band_high']),
            'fee': float(r['fee']),
        })

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8), sharex=True)
    panel_titles = {
        ('static', 0): '(a) Static fee (1 bp fee + 1 bp flash): prices & band',
        ('toxicity', 0): '(b) Price-gap ("toxicity") fee: prices & widened band',
        ('static', 1): '(c) Static fee: log deviation vs. $\\pm 2.0$ bps band',
        ('toxicity', 1): '(d) Price-gap fee: log deviation vs. dynamic band',
    }

    for col, mode in enumerate(['static', 'toxicity']):
        data = sorted(by_mode[mode], key=lambda x: x['block'])
        blocks = np.array([d['block'] for d in data], dtype=int)
        cex = np.array([d['cex_price'] for d in data], dtype=float)
        dex = np.array([d['dex_price'] for d in data], dtype=float)
        lo = np.array([d['band_low'] for d in data], dtype=float)
        hi = np.array([d['band_high'] for d in data], dtype=float)
        center = np.sqrt(lo * hi)

        # Top row: Price series + high-contrast band with explicit borders
        ax_top = axes[0, col]
        ax_top.fill_between(blocks, lo, hi, color='#fde68a', alpha=0.72,
                            label='No-arbitrage target band $[m_{t-1}r_t/a,\\, m_{t-1}a/r_t]$')
        ax_top.plot(blocks, lo, color='#b45309', linewidth=1.35, linestyle='-', label='Band boundaries ($\\mathrm{band}_{\\mathrm{low}}, \\mathrm{band}_{\\mathrm{high}}$)')
        ax_top.plot(blocks, hi, color='#b45309', linewidth=1.35, linestyle='-')
        ax_top.plot(blocks, cex, color='#6d28d9', linestyle='--', linewidth=1.7, label='End-of-block CEX price $m_t$')
        ax_top.plot(blocks, dex, color='#047857', linewidth=1.9, label='End-of-block DEX price $P_t$')
        ax_top.set_title(panel_titles[mode, 0], fontsize=13, fontweight='bold')
        ax_top.set_ylabel('Price (token1 / token0)', fontsize=12)
        ax_top.tick_params(axis='both', labelsize=11.5)
        ax_top.grid(True, color='#cbd5e1', alpha=0.45, linewidth=0.7)

        # Add magnifying inset on static panel (blocks 5222..5230) in the clean upper-left region
        if mode == 'static':
            ins = ax_top.inset_axes([0.06, 0.50, 0.45, 0.40])
            mask = (blocks >= 5222) & (blocks <= 5230)
            ins.fill_between(blocks[mask], lo[mask], hi[mask], color='#fde68a', alpha=0.85)
            ins.plot(blocks[mask], lo[mask], color='#b45309', linewidth=1.25)
            ins.plot(blocks[mask], hi[mask], color='#b45309', linewidth=1.25)
            ins.plot(blocks[mask], cex[mask], color='#6d28d9', linestyle='--', linewidth=1.4)
            ins.plot(blocks[mask], dex[mask], color='#047857', linewidth=1.6)
            ins.set_title('Zoom blocks 5222–5230 ($\\pm 2$ bps)', fontsize=10, fontweight='bold')
            ins.tick_params(axis='both', labelsize=9.5)
            ins.grid(True, color='#cbd5e1', alpha=0.4, linewidth=0.5)

        # Bottom row: Signed log deviation in bps relative to lagged snapshot center m_{t-1}
        ax_bot = axes[1, col]
        half_band_bps = 1e4 * np.log(hi / center)
        dex_dev_bps = 1e4 * np.log(dex / center)
        cex_dev_bps = 1e4 * np.log(cex / center)
        ax_bot.fill_between(blocks, -half_band_bps, half_band_bps, color='#fde68a', alpha=0.72,
                            label='No-arbitrage band $\\pm \\ln(a/r_t)$ (bps)')
        ax_bot.plot(blocks, -half_band_bps, color='#b45309', linewidth=1.4)
        ax_bot.plot(blocks, half_band_bps, color='#b45309', linewidth=1.4)
        ax_bot.plot(blocks, cex_dev_bps, color='#6d28d9', linestyle='--', linewidth=1.5, label='CEX intra-block innovation $\\ln(m_t/m_{t-1})$')
        ax_bot.plot(blocks, dex_dev_bps, color='#047857', linewidth=1.8, label='DEX deviation $\\ln(P_t/m_{t-1})$')
        ax_bot.axhline(0.0, color='#475569', linewidth=0.9, linestyle=':')
        ax_bot.set_title(panel_titles[mode, 1], fontsize=13, fontweight='bold')
        ax_bot.set_xlabel('Block $t$', fontsize=12.5)
        ax_bot.set_ylabel('Log deviation from $m_{t-1}$ (bps)', fontsize=12)
        ax_bot.tick_params(axis='both', labelsize=11.5)
        ax_bot.grid(True, color='#cbd5e1', alpha=0.45, linewidth=0.7)

    handles_top, labels_top = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles_top, labels_top, loc='lower center', ncol=2, frameon=False, fontsize=11.8, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0.0, 0.065, 1.0, 0.99))
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix('.pdf'), bbox_inches='tight')
    fig.savefig(output_stem.with_suffix('.png'), dpi=220, bbox_inches='tight')
    plt.close(fig)


def run_all(config_path: Path, output_dir: Path, paper_image_dir: Path) -> Dict[str, Any]:
    c = yaml.safe_load(config_path.read_text())
    validate_design(c)
    root = output_dir.resolve()
    if root.exists():
        raise FileExistsError(f'Refusing to overwrite {root}')
    scans = check_fresh_seeds(c['seeds'])
    frozen, base, count, historical = inputs(c)
    root.mkdir(parents=True)

    args = [(str(root), c, base, frozen, count, job, True) for job in plan(c)]
    if c['workers'] == 1:
        results = [_job(arg) for arg in args]
    else:
        with ProcessPoolExecutor(max_workers=c['workers'], mp_context=multiprocessing.get_context('spawn'), initializer=parallel._worker_init) as pool:
            results = list(pool.map(_job, args))

    rows, funnels, initial, corr_rows, bin_rows = [], [], [], [], []
    receipts = defaultdict(list)
    for job, (new_rows, funnel, receipt, conditions, corr_row, bins) in zip(plan(c), results):
        rows.extend(new_rows)
        funnels.extend(funnel)
        initial.append(conditions)
        corr_rows.append(corr_row)
        bin_rows.extend(bins)
        receipts[job['seed']].append(receipt)

    for group in receipts.values():
        for other in group[1:]:
            for domain in b.SHARED:
                if group[0]['domains'].get(domain) != other['domains'].get(domain):
                    raise ValueError('Primitive RNG mismatch across A12 policies: ' + domain)

    corr_summary = summarize_correlations(corr_rows, c['scope'], POLICIES, c['seeds'])
    long_corr, long_summary, long_bins = analyze_retained_long_a08_a09()

    tables = [
        ('replicas.csv', rows),
        ('arrival_funnel.csv', funnels),
        ('initial_conditions.csv', initial),
        ('per_seed_correlations.csv', corr_rows),
        ('summary_correlations.csv', corr_summary),
        ('binned_profiles.csv', bin_rows),
        ('long_a08_a09_per_seed_correlations.csv', long_corr),
        ('long_a08_a09_summary_correlations.csv', long_summary),
        ('long_a08_a09_binned_profiles.csv', long_bins),
    ]
    for name, table_rows in tables:
        write_replica_csv(root / name, table_rows)

    fig_dir = root / 'figures'
    plot_signal_lvr_diagnostics(corr_summary, bin_rows, fig_dir / 'jedc_a12_signal_lvr_diagnostics')
    plot_band_visibility_from_retained_zoom(
        ROOT / 'paper/tables/microstructure_price_zoom_values.csv',
        fig_dir / 'jedc_a12_microstructure_band_visibility',
    )

    if paper_image_dir is not None:
        for stem in ['jedc_a12_signal_lvr_diagnostics', 'jedc_a12_microstructure_band_visibility']:
            for ext in ['.pdf', '.png']:
                shutil.copy2(fig_dir / f'{stem}{ext}', paper_image_dir / f'{stem}{ext}')

    manifest = {
        'contract': CONTRACT,
        'scope': c['scope'],
        'design': c,
        'runs': len(args),
        'accounting_verified': True,
        'primitive_rng_coupled_across_4_policies': True,
        'SD_ddof': 1,
        'seed_scan_hashes_count': len(scans),
        'git_head': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        'tables': {name: {'rows': len(t_rows), 'sha256': w.sha(root / name)} for name, t_rows in tables},
        'figures': {
            f.name: w.sha(f) for f in sorted(fig_dir.glob('*')) if f.is_file()
        },
    }
    b._write(root / 'manifest.json', manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / DESIGN_FILE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--paper-images', type=Path, default=ROOT / 'paper/images')
    args = parser.parse_args()
    res = run_all(args.config, args.output, args.paper_images)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
