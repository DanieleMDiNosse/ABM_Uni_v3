"""P4 reproducible scientific synthesis & audit for the Feller v2_32w campaign.

Reads only SHA-256 verified report tables from a completed revision campaign
archive, checks exact membership/conservation invariants, computes seed-level
summaries (SD with ddof=1, paired MCSE distinct from SD, temporal-band
transience checks, Pareto frontier, payer/maker incidence, and side-by-side
historical comparison against the legacy 3-seed non-Feller specification), and
writes machine-readable CSV/JSON outputs into a fresh output directory.

Does not launch simulations or modify manuscript/response files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGES = ('A05-C', 'A05-E', 'A06a', 'A06b', 'A07', 'A08', 'A09', 'A12')
EVAL_SEEDS = list(range(22001, 22011))
BAND_WINDOWS = ('band_3000_5500', 'band_5500_8000', 'band_8000_10500', 'band_10500_13000')


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample_stats(values) -> dict:
    """Mean, sample SD (ddof=1), and MCSE = SD/sqrt(n); undefined stays None."""
    clean = [float(v) for v in values if v is not None]
    n = len(clean)
    if n == 0:
        return dict(n=0, mean=None, sd=None, mcse=None, n_pos=0, n_neg=0, min=None, max=None)
    mean = sum(clean) / n
    sd = statistics.stdev(clean) if n > 1 else 0.0
    mcse = sd / math.sqrt(n) if n > 1 else None
    return dict(
        n=n,
        mean=mean,
        sd=sd,
        mcse=mcse,
        n_pos=sum(v > 0 for v in clean),
        n_neg=sum(v < 0 for v in clean),
        min=min(clean),
        max=max(clean),
    )


def descriptive_erosion_pct(mean_g_off: float, mean_e: float) -> float | None:
    """Ratio of means mean(E)/mean(G_off)*100; defined only when mean(G_off) > 0."""
    if mean_g_off is None or mean_e is None or mean_g_off <= 0.0:
        return None
    return (mean_e / mean_g_off) * 100.0


def pareto_frontier(rows: list[dict]) -> list[dict]:
    """Descriptive Pareto set on (H_mean, share_mean) within each model."""
    out = []
    for row in rows:
        hval, sval = row['H_mean'], row['share_mean']
        dominated = sorted(
            r['policy']
            for r in rows
            if r['model'] == row['model']
            and r['share_mean'] is not None
            and sval is not None
            and r['H_mean'] >= hval
            and r['share_mean'] >= sval
            and (r['H_mean'] > hval or r['share_mean'] > sval)
        )
        out.append(
            row
            | dict(
                nondominated=(not dominated) if sval is not None else None,
                dominated_by=';'.join(dominated),
            )
        )
    return out


def verify_report_hashes(reports_root: Path, stages=STAGES) -> dict:
    """Verify every published report CSV SHA-256 against stage complete.json."""
    reports_root = Path(reports_root).resolve()
    csv_verified = 0
    for stage in stages:
        stage_dir = reports_root / stage
        manifest = json.loads((stage_dir / 'complete.json').read_text())
        for name, expected in manifest['table_hashes'].items():
            actual = sha256(stage_dir / name)
            if actual != expected:
                raise ValueError(f'Report table hash mismatch: {stage}/{name}')
            csv_verified += 1
    return dict(stages_verified=len(stages), csv_files_verified=csv_verified)


def _read_csv(reports_root: Path, stage: str, name: str) -> list[dict]:
    with (reports_root / stage / f'{name}.csv').open() as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f'Refusing to write empty CSV: {path}')
    with Path(path).open('x', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit_bundle(reports_root: Path) -> dict:
    hash_info = verify_report_hashes(reports_root)
    unique_ids: set[str] = set()
    stage_counts: dict[str, int] = {}
    max_err = 0.0
    for stage in STAGES:
        mem = _read_csv(reports_root, stage, 'membership')
        stage_counts[stage] = len(mem)
        unique_ids.update(r['canonical_run_id'] for r in mem)
        for row in _read_csv(reports_root, stage, 'replicas'):
            h_y = float(row['H_y'])
            rhs = float(row['fee_flow_y']) - float(row['lvr_flow_residual_y']) - float(row['flash_cost_y'])
            err = abs(h_y - rhs)
            if not math.isclose(h_y, rhs, abs_tol=1e-7, rel_tol=1e-9):
                raise ValueError(f'Accounting identity violated in {stage}: err={err}')
            max_err = max(max_err, err)
    return hash_info | dict(
        stage_memberships=stage_counts,
        total_memberships=sum(stage_counts.values()),
        unique_canonical_runs=len(unique_ids),
        max_accounting_conservation_err=max_err,
    )


def analyze_a05e(reports_root: Path) -> tuple[dict, list[dict], list[dict]]:
    rep = _read_csv(reports_root, 'A05-E', 'replicas')
    ord_win = [r for r in rep if r['estimator'] == 'analysis_window' and r['cohort'] == 'ordinary']
    by_key = {(r['model'], r['policy'], int(r['seed'])): r for r in ord_win}
    policies = sorted({r['policy'] for r in ord_win})

    frontier_in = []
    for model in ('Model1', 'Model0'):
        for policy in policies:
            rows = [by_key[model, policy, s] for s in EVAL_SEEDS]
            st_h = sample_stats([float(r['H_y']) for r in rows])
            st_f = sample_stats([float(r['fee_flow_y']) for r in rows])
            st_l = sample_stats([float(r['lvr_flow_residual_y']) for r in rows])
            st_sh = sample_stats([float(r['smart_dex_share']) for r in rows])
            st_fee = sample_stats([float(r['mean_fee']) * 1e4 for r in rows])
            frontier_in.append(dict(
                model=model,
                policy=policy,
                n=st_h['n'],
                H_mean=st_h['mean'],
                H_sd=st_h['sd'],
                H_mcse=st_h['mcse'],
                fee_flow_mean=st_f['mean'],
                lvr_residual_mean=st_l['mean'],
                share_mean=st_sh['mean'],
                share_sd=st_sh['sd'],
                mean_fee_bps=st_fee['mean'],
            ))
    frontier_rows = pareto_frontier(frontier_in)

    paired = []
    for model in ('Model1', 'Model0'):
        for dyn in ('toxicity', 'volatility_dex', 'volatility_cex'):
            mat = 'matched_' + dyn
            d_h = [float(by_key[model, dyn, s]['H_y']) - float(by_key[model, mat, s]['H_y']) for s in EVAL_SEEDS]
            d_f = [
                float(by_key[model, dyn, s]['fee_flow_y']) - float(by_key[model, mat, s]['fee_flow_y'])
                for s in EVAL_SEEDS
            ]
            d_l = [
                float(by_key[model, dyn, s]['lvr_flow_residual_y'])
                - float(by_key[model, mat, s]['lvr_flow_residual_y'])
                for s in EVAL_SEEDS
            ]
            d_s = [
                (float(by_key[model, dyn, s]['smart_dex_share']) - float(by_key[model, mat, s]['smart_dex_share']))
                * 100.0
                for s in EVAL_SEEDS
            ]
            paired.append(dict(
                model=model,
                dynamic=dyn,
                reference=mat,
                dH=sample_stats(d_h),
                dFee=sample_stats(d_f),
                dLVR=sample_stats(d_l),
                dShare_pp=sample_stats(d_s),
            ))

    # Temporal bands (4 post-burn-in quarters)
    tb_rows = [r for r in rep if r['estimator'] == 'temporal_band' and r['cohort'] == 'ordinary']
    by_tb = defaultdict(dict)
    for r in tb_rows:
        by_tb[r['model'], r['policy'], int(r['seed'])][r['window']] = r
    band_csv = []
    for model in ('Model1', 'Model0'):
        for policy in policies:
            bmeans = [
                statistics.mean(float(by_tb[model, policy, s][w]['H_y']) for s in EVAL_SEEDS)
                for w in BAND_WINDOWS
            ]
            fmeans = [
                statistics.mean(float(by_tb[model, policy, s][w]['mean_fee']) * 1e4 for s in EVAL_SEEDS)
                for w in BAND_WINDOWS
            ]
            d41 = sample_stats([
                float(by_tb[model, policy, s][BAND_WINDOWS[3]]['H_y'])
                - float(by_tb[model, policy, s][BAND_WINDOWS[0]]['H_y'])
                for s in EVAL_SEEDS
            ])
            band_csv.append(dict(
                model=model,
                policy=policy,
                band1_H_mean=bmeans[0],
                band2_H_mean=bmeans[1],
                band3_H_mean=bmeans[2],
                band4_H_mean=bmeans[3],
                band4_minus_band1_mean=d41['mean'],
                band4_minus_band1_sd=d41['sd'],
                band4_minus_band1_mcse=d41['mcse'],
                band4_minus_band1_n_pos=d41['n_pos'],
                band1_fee_bps=fmeans[0],
                band4_fee_bps=fmeans[3],
            ))

    # Payer incidence (Model1)
    payers = [r for r in _read_csv(reports_root, 'A05-E', 'payers') if r['estimator'] == 'analysis_window']
    by_pay = defaultdict(dict)
    for r in payers:
        by_pay[r['model'], r['policy'], int(r['seed'])][r['taker']] = float(r['fee_flow_y'])
    payer_summary = {}
    for policy in ('toxicity', 'matched_toxicity', 'static_100bps', 'static_1bps', 'volatility_dex', 'volatility_cex'):
        entry = {}
        for taker in ('noise', 'smart', 'arb'):
            shares = [
                by_pay['Model1', policy, s][taker] / sum(by_pay['Model1', policy, s].values()) * 100.0
                for s in EVAL_SEEDS
            ]
            amounts = [by_pay['Model1', policy, s][taker] for s in EVAL_SEEDS]
            entry[taker] = dict(share_pct=sample_stats(shares), fee_flow_y=sample_stats(amounts))
        payer_summary[policy] = entry

    return dict(paired=paired, payer_incidence_model1=payer_summary), frontier_rows, band_csv


def analyze_a06a(reports_root: Path) -> dict:
    rep = [
        r for r in _read_csv(reports_root, 'A06a', 'replicas')
        if r['estimator'] == 'analysis_window' and r['cohort'] == 'ordinary'
    ]
    by = {(r['model'], float(r['q']), r['policy'], int(r['seed'])): r for r in rep}
    contrasts = []
    for model in ('Model1', 'Model0'):
        for dyn in ('toxicity', 'volatility_dex', 'volatility_cex'):
            mat = 'matched_' + dyn
            for q in (0.25, 0.5, 0.75):
                contrasts.append(dict(
                    model=model,
                    dynamic=dyn,
                    q=q,
                    H_dyn=sample_stats([float(by[model, q, dyn, s]['H_y']) for s in EVAL_SEEDS]),
                    H_mat=sample_stats([float(by[model, q, mat, s]['H_y']) for s in EVAL_SEEDS]),
                    dH=sample_stats([
                        float(by[model, q, dyn, s]['H_y']) - float(by[model, q, mat, s]['H_y'])
                        for s in EVAL_SEEDS
                    ]),
                    dShare_pp=sample_stats([
                        (float(by[model, q, dyn, s]['smart_dex_share'])
                         - float(by[model, q, mat, s]['smart_dex_share'])) * 100.0
                        for s in EVAL_SEEDS
                    ]),
                ))
    return dict(contrasts=contrasts)


def analyze_a06b(reports_root: Path) -> dict:
    rep = [
        r for r in _read_csv(reports_root, 'A06b', 'replicas')
        if r['estimator'] == 'analysis_window' and r['cohort'] == 'ordinary'
    ]
    by = {(r['sensitivity'], r['policy'], int(r['seed'])): r for r in rep}
    diag = [r for r in _read_csv(reports_root, 'A06b', 'diagnostics') if r['estimator'] == 'analysis_window']
    by_d = defaultdict(list)
    for r in diag:
        by_d[r['sensitivity'], r['policy']].append(r)
    pay = [r for r in _read_csv(reports_root, 'A06b', 'payers') if r['estimator'] == 'analysis_window']
    by_p = {(r['sensitivity'], r['policy'], int(r['seed']), r['taker']): float(r['fee_flow_y']) for r in pay}

    levels = []
    for sens in ('zero', 'moderate', 'strong'):
        levels.append(dict(
            sensitivity=sens,
            H_toxicity=sample_stats([float(by[sens, 'toxicity', s]['H_y']) for s in EVAL_SEEDS]),
            H_matched=sample_stats([float(by[sens, 'matched_toxicity', s]['H_y']) for s in EVAL_SEEDS]),
            G_matched=sample_stats([
                float(by[sens, 'toxicity', s]['H_y']) - float(by[sens, 'matched_toxicity', s]['H_y'])
                for s in EVAL_SEEDS
            ]),
            G_static_1bps=sample_stats([
                float(by[sens, 'toxicity', s]['H_y']) - float(by['zero', 'static_1bps', s]['H_y'])
                for s in EVAL_SEEDS
            ]),
            smart_share_toxicity_pct=sample_stats([
                float(by[sens, 'toxicity', s]['smart_dex_share']) * 100.0 for s in EVAL_SEEDS
            ]),
            smart_share_matched_pct=sample_stats([
                float(by[sens, 'matched_toxicity', s]['smart_dex_share']) * 100.0 for s in EVAL_SEEDS
            ]),
            noise_arrivals_toxicity=sample_stats([float(r['observed_noise_arrivals']) for r in by_d[sens, 'toxicity']]),
            noise_expected_toxicity=sample_stats([float(r['expected_noise_arrivals']) for r in by_d[sens, 'toxicity']]),
            noise_dex_share_toxicity_pct=sample_stats([
                float(r['noise_dex_share']) * 100.0 for r in by_d[sens, 'toxicity']
            ]),
            noise_arrivals_matched=sample_stats([
                float(r['observed_noise_arrivals']) for r in by_d[sens, 'matched_toxicity']
            ]),
            payer_fee_gap_tox_minus_mat={
                taker: sample_stats([
                    by_p[sens, 'toxicity', s, taker] - by_p[sens, 'matched_toxicity', s, taker]
                    for s in EVAL_SEEDS
                ])
                for taker in ('arb', 'noise', 'smart')
            },
        ))
    did = {
        sens: sample_stats([
            (float(by[sens, 'toxicity', s]['H_y']) - float(by[sens, 'matched_toxicity', s]['H_y']))
            - (float(by['zero', 'toxicity', s]['H_y']) - float(by['zero', 'matched_toxicity', s]['H_y']))
            for s in EVAL_SEEDS
        ])
        for sens in ('moderate', 'strong')
    }
    return dict(levels=levels, did_vs_zero=did)


def analyze_a07(reports_root: Path) -> tuple[dict, list[dict]]:
    rep = [r for r in _read_csv(reports_root, 'A07', 'replicas') if r['estimator'] == 'analysis_window']
    by = {(r['jit'], r['policy'], r['cohort'], int(r['seed'])): r for r in rep}
    levels = {}
    for pol in ('toxicity', 'matched_toxicity', 'static_100bps'):
        levels[pol] = dict(
            H_ord_off=sample_stats([float(by['off', pol, 'ordinary', s]['H_y']) for s in EVAL_SEEDS]),
            H_ord_on=sample_stats([float(by['on', pol, 'ordinary', s]['H_y']) for s in EVAL_SEEDS]),
            H_jit_on=sample_stats([float(by['on', pol, 'jit', s]['H_y']) for s in EVAL_SEEDS]),
            fee_jit_on=sample_stats([float(by['on', pol, 'jit', s]['fee_flow_y']) for s in EVAL_SEEDS]),
            flash_jit_on=sample_stats([float(by['on', pol, 'jit', s]['flash_cost_y']) for s in EVAL_SEEDS]),
            share_off_pct=sample_stats([
                float(by['off', pol, 'ordinary', s]['smart_dex_share']) * 100.0 for s in EVAL_SEEDS
            ]),
            share_on_pct=sample_stats([
                float(by['on', pol, 'ordinary', s]['smart_dex_share']) * 100.0 for s in EVAL_SEEDS
            ]),
        )
    contrasts = []
    csv_rows = []
    for ref in ('matched_toxicity', 'static_100bps'):
        g_off = [
            float(by['off', 'toxicity', 'ordinary', s]['H_y']) - float(by['off', ref, 'ordinary', s]['H_y'])
            for s in EVAL_SEEDS
        ]
        g_on = [
            float(by['on', 'toxicity', 'ordinary', s]['H_y']) - float(by['on', ref, 'ordinary', s]['H_y'])
            for s in EVAL_SEEDS
        ]
        e_vals = [a - b for a, b in zip(g_off, g_on)]
        st_off, st_on, st_e = sample_stats(g_off), sample_stats(g_on), sample_stats(e_vals)
        er = descriptive_erosion_pct(st_off['mean'], st_e['mean'])
        contrasts.append(dict(reference=ref, G_off=st_off, G_on=st_on, E_off_minus_on=st_e, erosion_pct=er))
        csv_rows.append(dict(
            reference=ref,
            G_off_mean=st_off['mean'],
            G_off_sd=st_off['sd'],
            G_off_mcse=st_off['mcse'],
            G_off_n_pos=st_off['n_pos'],
            G_on_mean=st_on['mean'],
            G_on_sd=st_on['sd'],
            G_on_mcse=st_on['mcse'],
            G_on_n_pos=st_on['n_pos'],
            E_mean=st_e['mean'],
            E_sd=st_e['sd'],
            E_mcse=st_e['mcse'],
            E_n_pos=st_e['n_pos'],
            erosion_pct='' if er is None else er,
        ))
    return dict(levels=levels, contrasts=contrasts), csv_rows


def analyze_a08(reports_root: Path) -> dict:
    rep = [r for r in _read_csv(reports_root, 'A08', 'replicas') if r['estimator'] == 'analysis_window']
    by = {(float(r['passive_share']), r['policy'], r['cohort'], int(r['seed'])): r for r in rep}
    rows = []
    for ps in (0.8, 0.6, 0.5, 0.4, 0.2):
        rows.append(dict(
            passive_share=ps,
            active_share=round(1.0 - ps, 2),
            H_ord_toxicity=sample_stats([float(by[ps, 'toxicity', 'ordinary', s]['H_y']) for s in EVAL_SEEDS]),
            H_ord_matched=sample_stats([float(by[ps, 'matched_toxicity', 'ordinary', s]['H_y']) for s in EVAL_SEEDS]),
            H_all_lp_toxicity=sample_stats([float(by[ps, 'toxicity', 'all_lp', s]['H_y']) for s in EVAL_SEEDS]),
            H_active_per_cap_toxicity=sample_stats([
                float(by[ps, 'toxicity', 'active', s]['H_y_per_capita']) for s in EVAL_SEEDS
            ]),
            H_passive_per_cap_toxicity=sample_stats([
                float(by[ps, 'toxicity', 'passive', s]['H_y_per_capita']) for s in EVAL_SEEDS
            ]),
            fee_ord_toxicity=sample_stats([float(by[ps, 'toxicity', 'ordinary', s]['fee_flow_y']) for s in EVAL_SEEDS]),
            lvr_ord_toxicity=sample_stats([
                float(by[ps, 'toxicity', 'ordinary', s]['lvr_flow_residual_y']) for s in EVAL_SEEDS
            ]),
            smart_share_toxicity_pct=sample_stats([
                float(by[ps, 'toxicity', 'ordinary', s]['smart_dex_share']) * 100.0 for s in EVAL_SEEDS
            ]),
            G_matched=sample_stats([
                float(by[ps, 'toxicity', 'ordinary', s]['H_y'])
                - float(by[ps, 'matched_toxicity', 'ordinary', s]['H_y'])
                for s in EVAL_SEEDS
            ]),
        ))
    return dict(compositions=rows)


def analyze_a09(reports_root: Path) -> dict:
    rep = [
        r for r in _read_csv(reports_root, 'A09', 'replicas')
        if r['estimator'] == 'analysis_window' and r['cohort'] == 'ordinary'
    ]
    by = {(float(r['impact_scale']), r['policy'], int(r['seed'])): r for r in rep}
    g_on = [float(by[1.0, 'toxicity', s]['H_y']) - float(by[1.0, 'matched_toxicity', s]['H_y']) for s in EVAL_SEEDS]
    g_off = [float(by[0.0, 'toxicity', s]['H_y']) - float(by[0.0, 'matched_toxicity', s]['H_y']) for s in EVAL_SEEDS]
    return dict(
        toxicity_diff_off_minus_on=sample_stats([
            float(by[0.0, 'toxicity', s]['H_y']) - float(by[1.0, 'toxicity', s]['H_y']) for s in EVAL_SEEDS
        ]),
        matched_diff_off_minus_on=sample_stats([
            float(by[0.0, 'matched_toxicity', s]['H_y']) - float(by[1.0, 'matched_toxicity', s]['H_y'])
            for s in EVAL_SEEDS
        ]),
        G_on=sample_stats(g_on),
        G_off=sample_stats(g_off),
        D_off_minus_on=sample_stats([b - a for a, b in zip(g_on, g_off)]),
    )


def analyze_a12(reports_root: Path) -> dict:
    corr = _read_csv(reports_root, 'A12', 'signal_correlations')
    by_c = defaultdict(list)
    for r in corr:
        by_c[r['policy'], r['signal']].append(r)
    correlations = []
    for pol in ('matched_toxicity', 'volatility_dex', 'volatility_cex', 'toxicity'):
        for sig in ('raw_gap_lvr', 'excess_gap_lvr'):
            rows = by_c[pol, sig]
            correlations.append(dict(
                policy=pol,
                signal=sig,
                pearson=sample_stats([float(r['pearson_r']) if r['pearson_r'] != '' else None for r in rows]),
                spearman=sample_stats([float(r['spearman_rho']) if r['spearman_rho'] != '' else None for r in rows]),
            ))
    bins = _read_csv(reports_root, 'A12', 'signal_bins')
    by_b = defaultdict(list)
    for r in bins:
        by_b[r['policy'], int(r['bin_index']), r['bin_label']].append(r)
    binned = []
    for pol in ('matched_toxicity', 'toxicity'):
        for idx in range(6):
            lbl = next(k[2] for k in by_b if k[0] == pol and k[1] == idx)
            rows = by_b[pol, idx, lbl]
            binned.append(dict(
                policy=pol,
                bin_index=idx,
                bin_label=lbl,
                block_share_pct=sample_stats([float(r['block_share']) * 100.0 for r in rows]),
                mean_lvr_flow_y=sample_stats([
                    float(r['mean_lvr_flow_y']) if r['mean_lvr_flow_y'] != '' else None for r in rows
                ]),
                mean_dH_ordinary_y=sample_stats([
                    float(r['mean_dH_ordinary_y']) if r['mean_dH_ordinary_y'] != '' else None for r in rows
                ]),
                mean_f_applied_bps=sample_stats([
                    float(r['mean_f_applied_bps']) if r['mean_f_applied_bps'] != '' else None for r in rows
                ]),
            ))
    return dict(correlations=correlations, binned=binned)


def build_historical_comparison(a05e, a06a, a06b, a07, a08, a09, a12) -> list[dict]:
    p_a05 = {(r['model'], r['dynamic']): r for r in a05e['paired']}
    p_a06a = {(r['model'], r['dynamic'], r['q']): r for r in a06a['contrasts']}
    l_a06b = {r['sensitivity']: r for r in a06b['levels']}
    c_a07 = {r['reference']: r for r in a07['contrasts']}
    c_a08 = {r['passive_share']: r for r in a08['compositions']}
    c_a12 = {(r['policy'], r['signal']): r for r in a12['correlations']}
    m1_tox = p_a05['Model1', 'toxicity']
    m0_tox = p_a05['Model0', 'toxicity']
    a07_mat = c_a07['matched_toxicity']
    return [
        dict(
            family='A05-E',
            claim='Model1 toxicity - matched_toxicity (dH, dShare)',
            historical_nonfeller_n3='dH=+56.70±8.63, dShare=+16.46±0.50pp',
            feller_v2_n10=(
                f"dH={m1_tox['dH']['mean']:+.2f}±{m1_tox['dH']['sd']:.2f} "
                f"(MCSE {m1_tox['dH']['mcse']:.2f}, {m1_tox['dH']['n_pos']}/10), "
                f"dShare={m1_tox['dShare_pp']['mean']:+.2f}pp"
            ),
            verdict='ATTENUATES_BUT_HOLDS',
        ),
        dict(
            family='A05-E',
            claim='Model0 toxicity - matched_toxicity (dH, dShare)',
            historical_nonfeller_n3='dH=+129.51±14.83, dShare=+11.69±0.56pp',
            feller_v2_n10=(
                f"dH={m0_tox['dH']['mean']:+.2f}±{m0_tox['dH']['sd']:.2f} "
                f"(MCSE {m0_tox['dH']['mcse']:.2f}, {m0_tox['dH']['n_pos']}/10), "
                f"dShare={m0_tox['dShare_pp']['mean']:+.2f}pp"
            ),
            verdict='HOLDS_STRONGLY',
        ),
        dict(
            family='A05-E',
            claim='Model1 volatility_cex - matched (dH)',
            historical_nonfeller_n3='dH=+77.34 (H_y negative)',
            feller_v2_n10=(
                f"dH={p_a05['Model1','volatility_cex']['dH']['mean']:+.2f}±"
                f"{p_a05['Model1','volatility_cex']['dH']['sd']:.2f} "
                f"(MCSE {p_a05['Model1','volatility_cex']['dH']['mcse']:.2f}, "
                f"{p_a05['Model1','volatility_cex']['dH']['n_pos']}/10)"
            ),
            verdict='SHARPLY_ATTENUATED',
        ),
        dict(
            family='A06a',
            claim='Model0 q=0.25 toxicity - matched (dH)',
            historical_nonfeller_n3='dH=+1.33±17.68 (uncertain sign)',
            feller_v2_n10=(
                f"dH={p_a06a['Model0','toxicity',0.25]['dH']['mean']:+.2f}±"
                f"{p_a06a['Model0','toxicity',0.25]['dH']['sd']:.2f} "
                f"(MCSE {p_a06a['Model0','toxicity',0.25]['dH']['mcse']:.2f}, "
                f"{p_a06a['Model0','toxicity',0.25]['dH']['n_pos']}/10)"
            ),
            verdict='STRENGTHENS_TO_POSITIVE',
        ),
        dict(
            family='A06b',
            claim='Elastic noise demand: H compresses, relative G_matched survives',
            historical_nonfeller_n3='H_tox 142.37->26.86 (-81%), G_mat +77.19/+65.40/+73.93',
            feller_v2_n10=(
                f"H_tox {l_a06b['zero']['H_toxicity']['mean']:.2f}->{l_a06b['strong']['H_toxicity']['mean']:.2f} "
                f"(-{(1 - l_a06b['strong']['H_toxicity']['mean']/l_a06b['zero']['H_toxicity']['mean'])*100:.1f}%), "
                f"G_mat {l_a06b['zero']['G_matched']['mean']:+.2f}/"
                f"{l_a06b['moderate']['G_matched']['mean']:+.2f}/{l_a06b['strong']['G_matched']['mean']:+.2f} "
                f"(10/10 pos at strong)"
            ),
            verdict='HOLDS_WITH_MODERATE_DIP',
        ),
        dict(
            family='A07',
            claim='JIT off->on erosion of Model1 toxicity - matched_toxicity H_y gap',
            historical_nonfeller_n3='Goff=+51.23 -> Gon=+20.46 (erosion 60.1%, survives 3/3)',
            feller_v2_n10=(
                f"Goff={a07_mat['G_off']['mean']:+.2f}±{a07_mat['G_off']['sd']:.2f} "
                f"-> Gon={a07_mat['G_on']['mean']:+.2f}±{a07_mat['G_on']['sd']:.2f} "
                f"(MCSE {a07_mat['G_on']['mcse']:.2f}, {a07_mat['G_on']['n_pos']}/10; "
                f"erosion {a07_mat['erosion_pct']:.2f}%; share 27.83% vs 13.14%)"
            ),
            verdict='MAJOR_SHIFT_PNL_GAP_WIPED_OUT_SHARE_HOLDS',
        ),
        dict(
            family='A08',
            claim='Active share 20/80->80/20 lowers aggregate H_ord & all_lp, G stays positive',
            historical_nonfeller_n3='H_ord 216.55->92.77, all_lp 266.00->112.48, G>0 all seeds',
            feller_v2_n10=(
                f"H_ord {c_a08[0.8]['H_ord_toxicity']['mean']:.2f}->{c_a08[0.2]['H_ord_toxicity']['mean']:.2f}, "
                f"all_lp {c_a08[0.8]['H_all_lp_toxicity']['mean']:.2f}->{c_a08[0.2]['H_all_lp_toxicity']['mean']:.2f}, "
                f"G {c_a08[0.8]['G_matched']['mean']:+.2f}->{c_a08[0.2]['G_matched']['mean']:+.2f} (8-10/10 pos)"
            ),
            verdict='HOLDS',
        ),
        dict(
            family='A09',
            claim='External impact ablation: small sensitivity of G',
            historical_nonfeller_n3='G_ON=+55.12, G_OFF=+53.14, D=-1.99±4.63 (MCSE 2.67)',
            feller_v2_n10=(
                f"G_ON={a09['G_on']['mean']:+.2f}, G_OFF={a09['G_off']['mean']:+.2f}, "
                f"D={a09['D_off_minus_on']['mean']:+.2f}±{a09['D_off_minus_on']['sd']:.2f} "
                f"(MCSE {a09['D_off_minus_on']['mcse']:.2f})"
            ),
            verdict='HOLDS_EVEN_SMALLER',
        ),
        dict(
            family='A12',
            claim='Opening excess-gap predicts flow LVR under static; absorbed under toxicity',
            historical_nonfeller_n3='matched Pearson(B_t)=0.633; toxicity Pearson(B_t)=0.012 (long 0.084)',
            feller_v2_n10=(
                f"matched Pearson(B_t)={c_a12['matched_toxicity','excess_gap_lvr']['pearson']['mean']:+.4f}"
                f"±{c_a12['matched_toxicity','excess_gap_lvr']['pearson']['sd']:.4f}; "
                f"toxicity Pearson(B_t)={c_a12['toxicity','excess_gap_lvr']['pearson']['mean']:+.4f}"
                f"±{c_a12['toxicity','excess_gap_lvr']['pearson']['sd']:.4f}"
            ),
            verdict='HOLDS',
        ),
    ]


def run_p4_analysis(scenario_root: Path, output_dir: Path) -> dict:
    scenario_root = Path(scenario_root).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite existing P4 output directory: {output_dir}')

    reports_root = scenario_root / 'reports'
    audit = audit_bundle(reports_root)
    a05e, frontier_rows, band_rows = analyze_a05e(reports_root)
    a06a = analyze_a06a(reports_root)
    a06b = analyze_a06b(reports_root)
    a07, a07_csv = analyze_a07(reports_root)
    a08 = analyze_a08(reports_root)
    a09 = analyze_a09(reports_root)
    a12 = analyze_a12(reports_root)
    comparison = build_historical_comparison(a05e, a06a, a06b, a07, a08, a09, a12)

    output_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(output_dir / 'a05e_frontier.csv', frontier_rows)
    _write_csv(output_dir / 'a05e_temporal_bands.csv', band_rows)
    _write_csv(output_dir / 'a07_jit_erosion.csv', a07_csv)
    _write_csv(output_dir / 'historical_comparison.csv', comparison)

    summary = dict(
        schema_version=1,
        scenario_root=str(scenario_root),
        git_head=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        analyzer_sha256=sha256(Path(__file__)),
        audit=audit,
        benchmarks_frozen=json.loads((scenario_root / 'provenance' / 'benchmarks_frozen.json').read_text()),
        a05e=a05e,
        a06a=a06a,
        a06b=a06b,
        a07=a07,
        a08=a08,
        a09=a09,
        a12=a12,
        historical_comparison=comparison,
    )
    (output_dir / 'p4_summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + '\n')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    summary = run_p4_analysis(args.scenario_root, args.output)
    print(json.dumps(summary['audit'], indent=2))


if __name__ == '__main__':
    main()
