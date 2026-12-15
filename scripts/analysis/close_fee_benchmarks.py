"""Read-only A05 closure: certified endpoints and PnL–DEX-share diagnostics.

No simulation, refitting, scalar economic ranking or full accounting replay.
The input is an already fully verified bundle plus its explicit parent readback.
Hashes provide integrity, not authentication against coordinated rewriting.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.accounting import ATOL, COHORTS, RTOL, write_replica_csv
from scripts.analysis import benchmark_fees as b
from scripts.analysis import parallel_fee_benchmarks as p
from scripts.analysis import plot_fee_benchmarks as plots
from scripts.analysis import screen_horizons as h

ARTIFACTS = {'manifest.json', 'parallel_execution.json', 'verification.json', 'parallel_verification.json',
             'benchmarks_frozen.json', 'evaluation_plan.json', 'replicas.csv', 'summary.csv', 'paired.csv'}
POLICIES = ['static_1bps', 'static_100bps', 'volatility_dex', 'volatility_cex', 'toxicity']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def bands(start, end):
    if type(start) is not int or type(end) is not int or start < 0 or end <= start or (end-start) % 4:
        raise ValueError('Require four equal positive post-burn-in bands')
    step = (end-start)//4
    return [(a, a+step) for a in range(start, end, step)]


def _close(a, z):
    if not math.isclose(a, z, rel_tol=RTOL, abs_tol=ATOL):
        raise ValueError(f'Endpoint/partition reconciliation failed: {a} != {z}')


def certified_inputs(bundle, proof):
    """Check the exact retained graph, without replaying quadratic ledger checks."""
    root = Path(bundle).resolve()
    record = json.loads(Path(proof).read_text())
    if set(record['artifact_hashes']) != ARTIFACTS:
        raise ValueError('Incomplete certified artifact graph')
    for rel, expected in record['artifact_hashes'].items():
        if not isinstance(expected, str) or not re.fullmatch('[0-9a-f]{64}', expected) or sha(root/rel) != expected:
            raise ValueError('Certified artifact hash mismatch')
    manifest = json.loads((root/'manifest.json').read_text())
    design = manifest['design']
    b.validate_design(design)
    b._check_manifest(root, manifest, design)
    if any(sha(b.ROOT/k) != v for k, v in manifest['source_hashes'].items()):
        raise ValueError('Current scientific producer changed')
    envelope = json.loads((root/'parallel_execution.json').read_text())
    p._envelope(root, design, envelope['workers'], current=True)
    frozen = json.loads((root/'benchmarks_frozen.json').read_text())
    expected = {f'runs/{split}/{model}/{policy}/seed{seed}/complete.json'
                for split in ['calibration', 'evaluation'] for model in design['models']
                for policy in b._policies(design, frozen if split == 'evaluation' else None, model)
                for seed in design[split+'_seeds']}
    found = {str(f.relative_to(root)) for f in root.glob('runs/*/*/*/seed*/complete.json')}
    if set(record['completion_marker_hashes']) != expected or found != expected:
        raise ValueError('Incomplete/extra certified run matrix')
    verification = json.loads((root/'verification.json').read_text())
    parallel = json.loads((root/'parallel_verification.json').read_text())
    if (verification['runs_verified'] != len(expected) or verification['native_fee_conservation'] is not True
            or parallel != verification | dict(workers=envelope['workers'], parallel_provenance_verified=True)):
        raise ValueError('Completion certificate mismatch')
    homes = {}
    for rel in sorted(expected):
        marker = b._inside(root, rel)
        if sha(marker) != record['completion_marker_hashes'][rel]:
            raise ValueError('Completion marker hash mismatch')
        done = json.loads(marker.read_text())
        attempt = done['attempt']
        if (not isinstance(attempt, str) or Path(attempt).name != attempt or attempt in ['.', '..']
                or set(done['hashes']) != {f'{attempt}/{name}' for name in p.FILES}):
            raise ValueError('Invalid required raw artifact set')
        for path, expected_sha in done['hashes'].items():
            if sha(b._inside(marker.parent, path)) != expected_sha:
                raise ValueError('Certified raw evidence changed')
        _, split, model, policy, label, _ = Path(rel).parts
        homes[split, model, policy, int(label[4:])] = b._inside(marker.parent, attempt)
    return design, frozen, homes


def window_rows(data, native, intervals, model, policy, seed):
    """Endpoint differences for HASH-VERIFIED data; token1 values, physical seconds.

    Production calls this only after certified_inputs. Equivalence with the full
    accounting summarize_window API is tested on a real tiny simulation.
    Initial capital is never reset at burn-in or at temporal-band boundaries.
    """
    total = data['completed_blocks']
    if data['seed'] != seed or any(not 0 <= a < z <= total for a, z in intervals):
        raise ValueError('Window/seed outside certified trajectory')
    needed = {block for a, z in intervals for block in [a-1, z-1]}
    selected = [r for r in data['snapshots'] if r['block'] in needed]
    by = {(r['block'], r['cohort']): r for r in selected}
    if len(by) != len(selected) or set(by) != {(i, c) for i in needed for c in COHORTS}:
        raise ValueError('Missing/duplicate window endpoint')
    result = []
    for a, z in intervals:
        duration = (z-a)*data['block_time']
        dex = sum(native['smart_router_dex_exec_count'][a:z])
        cex = sum(native['smart_router_cex_exec_count'][a:z])
        context = dict(model=model, policy=policy, seed=seed, window=f'band_{a}_{z}', kind='band',
                       start_block=a, end_block_exclusive=z, duration_seconds=duration, numeraire='token1',
                       mean_fee=b._stats(native['fee_series'][a:z])['mean'],
                       smart_dex_execs=dex, smart_cex_execs=cex,
                       smart_dex_share=dex/(dex+cex) if dex+cex else None,
                       gross_input_value_y=sum(r['gross_input_value_y'] for r in data['paid'] if a <= r['block'] < z))
        atomic = []
        for cohort in COHORTS:
            first, last = by[a-1, cohort], by[z-1, cohort]
            row: dict[str, Any] = dict(cohort=cohort, agents=last['agents'],
                                       capital_initial_y=last['capital_initial_y'])
            for field in ['H_y', 'unhedged_y', 'benchmark_pnl_y', 'fee_flow_y', 'flash_cost_y']:
                row[field] = last[field]-first[field]
            _close(row['H_y'], row['unhedged_y']-row['benchmark_pnl_y'])
            row['lvr_flow_residual_y'] = row['fee_flow_y']-row['H_y']-row['flash_cost_y']
            for kind in ['mint', 'burn']:
                row[kind+'_count'] = sum(e['kind'] == kind and e['cohort'] == cohort and a <= e['block'] < z
                                         for e in data['activity'])
            atomic.append(row)
        combined = atomic + [dict(cohort=name, **{k: sum(r[k] for r in atomic if r['cohort'] in members)
                              for k in atomic[0] if k != 'cohort'})
                             for name, members in [('ordinary', ['active', 'passive']), ('all_lp', list(COHORTS))]]
        for row in combined:
            row = context | row
            row['gross_input_per_second'] = row['gross_input_value_y']/duration
            for dest, field in [('H', 'H_y'), ('fee_flow', 'fee_flow_y'), ('lvr_flow', 'lvr_flow_residual_y'),
                                ('mint', 'mint_count'), ('burn', 'burn_count')]:
                row[dest+'_per_second'] = row[field]/duration
            cap = row['capital_initial_y']
            row['H_return_per_second'] = row['H_y']/cap/duration if cap > 0 else None
            result.append(row)
    return result


def temporal_contrasts(rows, seeds, metrics=h.METRICS):
    grouped = defaultdict(list)
    for row in rows:
        if row['kind'] == 'band':
            grouped[row['model'], row['policy'], row['cohort']].append(row)
    result = []
    for key, group in sorted(grouped.items()):
        intervals = sorted({(r['start_block'], r['end_block_exclusive']) for r in group})
        contrasts = list(zip(intervals, intervals[1:]))
        if len(intervals) > 2:
            contrasts.append((intervals[0], intervals[-1]))
        for first, last in contrasts:
            maps = []
            for win in [first, last]:
                picked = [r for r in group if (r['start_block'], r['end_block_exclusive']) == win]
                mapping = {r['seed']: r for r in picked}
                if len(picked) != len(seeds) or set(mapping) != set(seeds):
                    raise ValueError('Missing/duplicate temporal seed')
                maps.append(mapping)
            for metric in metrics:
                values = [maps[1][s][metric]-maps[0][s][metric]
                          if maps[1][s][metric] is not None and maps[0][s][metric] is not None else None for s in seeds]
                stat = b._stats(values)
                result.append(dict(model=key[0], policy=key[1], cohort=key[2], metric=metric,
                    first_window=f'band_{first[0]}_{first[1]}', second_window=f'band_{last[0]}_{last[1]}',
                    n=stat['n'], available_pairs=stat['available'], status=stat['status'],
                    mean_difference=stat['mean'], SD_difference=stat['SD'],
                    MCSE_difference=stat['SD']/math.sqrt(stat['n']) if stat['SD'] is not None else None, ddof=1))
    return result


def frontier(rows):
    """Descriptive Pareto set of means; not a scalar economic optimum or inference."""
    result = []
    for row in rows:
        hval, sval = row['H_mean'], row['share_mean']
        dominated = sorted(r['policy'] for r in rows if r['model'] == row['model'] and r['share_mean'] is not None
                           and sval is not None and r['H_mean'] >= hval and r['share_mean'] >= sval
                           and (r['H_mean'] > hval or r['share_mean'] > sval))
        result.append(row | dict(mean_nondominated=not dominated if sval is not None else None,
                                 dominated_by=';'.join(dominated)))
    return result


def joint_figure(rows, model, zoom=False):
    fig = go.Figure()
    n = ','.join(str(x) for x in sorted({r['n'] for r in rows if r['model'] == model}))
    for row in [r for r in rows if r['model'] == model and r['share_mean'] is not None]:
        policy = row['policy']
        dynamic = policy in plots.LABELS
        color = plots.COLORS.get(policy.removeprefix('matched_'), '#444444')
        label = plots.LABELS.get(policy, policy)
        static_label = policy.removeprefix('static_') if policy.startswith('static_') else ''
        fig.add_trace(go.Scatter(x=[100*row['share_mean']], y=[row['H_mean']], name=label,
            mode='markers+text' if static_label else 'markers', text=[static_label], textposition='top center',
            marker=dict(size=13, color=color, symbol='diamond' if dynamic else 'circle-open'),
            error_x=dict(type='data', array=[100*row['share_SD'] if row['share_SD'] is not None else None]),
            error_y=dict(type='data', array=[row['H_SD']]),
            hovertemplate=policy+'<br>DEX share %{x:.3f}%<br>H %{y:.3f}<extra></extra>'))
    fig.update_layout(template='plotly_white', width=1250, height=850, font=dict(size=20),
        title=(f'A05 long — {model}: PnL and contestable DEX share<br>'
               f'<sup>Mean ± sample SD; seed N={n}</sup>'),
        xaxis_title='Smart-router DEX share (%)', yaxis_title='Hedged PnL H — ordinary LPs (token1)',
        legend=dict(font=dict(size=14)), margin=dict(l=110, r=40, t=110, b=85),
        meta=dict(dispersion='sample_SD', ddof=1, ranking='no_scalar_economic_winner',
                  routing='per_replica_ratio_of_smart_execution_counts_not_total_market_share'))
    if zoom:
        focus = [r for r in rows if r['model'] == model and r['share_mean'] is not None
                 and (r['policy'] in plots.LABELS or r['policy'].startswith('matched_'))]
        if not focus:
            raise ValueError('Controller zoom requires controller/matched rows')
        for field, sd, factor, updater in [('share_mean', 'share_SD', 100, fig.update_xaxes),
                                           ('H_mean', 'H_SD', 1, fig.update_yaxes)]:
            low = min(factor*(r[field]-(r[sd] if r[sd] is not None else 0)) for r in focus)
            high = max(factor*(r[field]+(r[sd] if r[sd] is not None else 0)) for r in focus)
            padding = .15*(high-low if high > low else 1.)  # display margin only, never a ratio floor
            updater(range=[low-padding, high+padding])
        fig.update_layout(title=(f'A05 long — {model}: controller/matched viewport<br>'
                                 f'<sup>Same points; mean ± SD, N={n}; full-range companion retained</sup>'),
                          meta=dict(fig.layout.meta) | dict(viewport='controllers_and_mean_matched_SD_envelope'))
    return fig


def temporal_figure(summary, model, share=False):
    n = ','.join(str(x) for x in sorted({r['n'] for r in summary if r['model'] == model}))
    cohorts = ['ordinary'] if share else ['ordinary', 'active', 'passive', 'seed', 'all_lp']
    metric = 'smart_dex_share' if share else 'H_per_second'
    fig = make_subplots(rows=len(cohorts), cols=1, shared_xaxes=True, vertical_spacing=.05,
                        subplot_titles=cohorts)
    for index, cohort in enumerate(cohorts, 1):
        for policy in POLICIES:
            picked = sorted([r for r in summary if r['model'] == model and r['policy'] == policy
                            and r['cohort'] == cohort and r['kind'] == 'band' and r['metric'] == metric],
                            key=lambda r: r['start_block'])
            if not picked:
                continue
            factor = 100 if share else 1
            fig.add_trace(go.Scatter(name=policy, legendgroup=policy, showlegend=index == 1,
                line=dict(color=plots.COLORS.get(policy, '#333333' if policy == 'static_1bps' else '#AA3377')),
                x=[(r['start_block']+r['end_block_exclusive'])/2 for r in picked],
                y=[factor*r['mean'] if r['mean'] is not None else None for r in picked],
                error_y=dict(type='data', array=[factor*r['SD'] if r['SD'] is not None else None for r in picked]),
                mode='lines+markers'), row=index, col=1)
        fig.update_yaxes(title_text='DEX share (%)' if share else 'Hedged PnL H (token1/s)', row=index, col=1)
    fig.update_xaxes(title_text='Block midpoint of fixed 2500-block bands', row=len(cohorts), col=1)
    fig.update_layout(template='plotly_white', width=1200, height=750 if share else 1750,
        font=dict(size=18), title=f'A05 long — {model} — post-burn-in bands; mean ± SD, N={n} seed paths',
        legend=dict(orientation='h', y=-.08), margin=dict(t=110, b=130))
    return fig


def publish(bundle, proof, output, render=True):
    root, output = Path(bundle).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    generator_paths = [Path(__file__), Path(h.__file__), Path(plots.__file__), Path(b.__file__)]
    generator_hashes = {str(f.relative_to(b.ROOT)): sha(f) for f in generator_paths}
    design, frozen, homes = certified_inputs(root, proof)
    intervals = bands(design['start_block'], design['blocks'])
    full = (design['start_block'], design['blocks'])
    originals = list(csv.DictReader((root/'replicas.csv').open()))
    targets = {(r['model'], r['policy'], int(r['seed']), r['cohort']): r for r in originals
               if r['split'] == 'evaluation' and r['estimator'] == 'analysis_window'}
    windows = []
    runs = 0
    for (split, model, policy, seed), home in sorted(homes.items()):
        if split != 'evaluation':
            continue
        ledger = json.loads((home/'ledger.json').read_text())
        native = json.loads((home/'native.json').read_text())
        values = window_rows(ledger, native, intervals+[full], model, policy, seed)
        for row in values:
            if (row['start_block'], row['end_block_exclusive']) == full:
                row['kind'], row['window'] = 'full', 'analysis_window'
                target = targets[model, policy, seed, row['cohort']]
                for metric in b.METRICS+['mean_fee']:
                    expected = float(target[metric]) if target[metric] else None
                    if expected is None or row[metric] is None:
                        if expected is not row[metric]:
                            raise ValueError('Undefined whole-window metric mismatch')
                    else:
                        _close(row[metric], expected)
                bands_for_cohort = [r for r in values if r['cohort'] == row['cohort']
                                    and (r['start_block'], r['end_block_exclusive']) != full]
                for metric in ['H_y', 'fee_flow_y', 'lvr_flow_residual_y', 'gross_input_value_y',
                               'smart_dex_execs', 'smart_cex_execs', 'mint_count', 'burn_count']:
                    _close(sum(r[metric] for r in bands_for_cohort), row[metric])
        windows.extend(values)
        runs += 1
        print(f'[A05 closure] certified endpoints {runs} evaluation paths', flush=True)
    summary = h.summary_rows(windows)
    contrasts = temporal_contrasts(windows, design['evaluation_seeds'])
    source_summary = list(csv.DictReader((root/'summary.csv').open()))
    joint = []
    for model in design['models']:
        for policy in b._policies(design, frozen, model):
            rows = [r for r in windows if r['kind'] == 'full' and r['cohort'] == 'ordinary'
                    and r['model'] == model and r['policy'] == policy]
            hs, shares = b._stats([r['H_y'] for r in rows]), b._stats([r['smart_dex_share'] for r in rows])
            joint.append(dict(model=model, policy=policy, n=hs['n'], H_mean=hs['mean'], H_SD=hs['SD'],
                              share_mean=shares['mean'], share_SD=shares['SD'],
                              information=b.INFO.get(policy, 'static')))
    output.mkdir(parents=True)
    for source in generator_paths:
        target = output/'source_snapshot'/source.relative_to(b.ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        if sha(target) != generator_hashes[str(source.relative_to(b.ROOT))]:
            raise ValueError('Post-processing source changed during publication')
    for name, rows in [('window_replicas.csv', windows), ('window_summary.csv', summary),
                       ('temporal_paired.csv', contrasts), ('joint_frontier.csv', frontier(joint))]:
        write_replica_csv(output/name, rows)
    figures = {}
    if render:
        for model in design['models']:
            curve = plots.curve_figure(source_summary, model)
            curve.update_layout(title=(f'A05 long — {model}: fee level, PnL and activity; mean ± SD, '
                                       f'N={len(design["evaluation_seeds"])}'))
            figures.update({f'joint_{model}': joint_figure(joint, model), f'curve_{model}': curve,
                            f'joint_zoom_{model}': joint_figure(joint, model, zoom=True),
                            f'cohorts_{model}': temporal_figure(summary, model),
                            f'share_bands_{model}': temporal_figure(summary, model, share=True)})
        for name, fig in figures.items():
            fig.write_html(output/(name+'.html'))
            fig.write_image(output/(name+'.png'), scale=1.25)
    result = dict(scope='A05_closed_scoped_joint_PnL_DEX_share_no_general_optimum',
                  bundle=str(root), readback=str(Path(proof).resolve()), readback_sha256=sha(proof),
                  design=design, git_head=json.loads((root/'manifest.json').read_text())['git_head'],
                  bands=intervals, evaluation_runs=runs, window_rows=len(windows),
                  temporal_paired_rows=len(contrasts), mean_frontier='descriptive_not_inference_cross_information',
                  DEX_share='mean_per_seed_smart_DEX_execution_count/(DEX+CEX)_not_total_market_share',
                  threshold_or_scalar_score_added=False, calibration_selection_unchanged=True,
                  simulations_run=0, full_accounting_replays_run=0, SD_ddof=1,
                  source_hashes=generator_hashes, figure_count=len(figures),
                  artifacts={str(f.relative_to(output)): sha(f) for f in output.rglob('*') if f.is_file()})
    (output/'manifest.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--readback', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(publish(args.bundle, args.readback, args.output), indent=2))


if __name__ == '__main__':
    main()
