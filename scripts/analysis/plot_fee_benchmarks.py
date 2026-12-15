"""Build pilot-only A05 static-frontier plots from verified retained CSVs.

No simulation or policy fitting occurs here. The x-axis is evaluation time-mean
fee, not the calibration matching target; error bars are sample SD, not MCSE.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from scripts.analysis.benchmark_fees import verify_benchmark

LABELS = {'volatility_dex': 'DEX volatility (DEX)', 'volatility_cex': 'CEX volatility (oracle)',
          'toxicity': 'Gap controller (oracle)'}
COLORS = {'volatility_dex': '#0072B2', 'volatility_cex': '#D55E00', 'toxicity': '#009E73'}


def curve_figure(rows, model):
    selected = [r for r in rows if r['model'] == model and r['split'] == 'evaluation' and r['cohort'] == 'ordinary']
    by = {(r['policy'], r['metric']): r for r in selected}
    policies = sorted({r['policy'] for r in selected})
    metrics = ['H_y', 'gross_input_value_y', 'smart_dex_share']
    if not policies or any((p, m) not in by for p in policies for m in metrics+['mean_fee']):
        raise ValueError('Missing frontier data')
    n = by[policies[0], 'H_y']['n']
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=.08,
                        subplot_titles=['Ordinary LP hedged PnL', 'Whole-pool gross DEX input',
                                        'Smart-router DEX share'])
    grid = sorted([p for p in policies if p.startswith('static_')], key=lambda p: float(by[p, 'mean_fee']['mean']))
    groups = [('Static grid', grid, '#333333', 'circle', 'lines+markers')]
    for p in LABELS:
        if p in policies:
            groups.append((LABELS[p], [p], COLORS[p], 'diamond', 'markers'))
        if 'matched_'+p in policies:
            groups.append((LABELS[p]+' — matched static', ['matched_'+p], COLORS[p], 'circle-open', 'markers'))
    for row_index, metric in enumerate(metrics, 1):
        for name, group, color, symbol, mode in groups:
            valid = [p for p in group if by[p, metric]['mean'] not in [None, '']]
            fig.add_trace(go.Scatter(name=name, legendgroup=name, showlegend=row_index == 1,
                x=[10000*float(by[p, 'mean_fee']['mean']) for p in valid],
                y=[float(by[p, metric]['mean']) for p in valid],
                error_y=dict(type='data', array=[float(by[p, metric]['SD'])
                             if by[p, metric]['SD'] not in [None, ''] else None for p in valid]),
                mode=mode, marker=dict(color=color, symbol=symbol, size=11),
                line=dict(color=color), text=valid,
                hovertemplate='%{text}<br>Fee %{x:.3f} bps<br>Mean %{y:.5g}<extra>%{fullData.name}</extra>'),
                row=row_index, col=1)
    fig.add_hline(y=0, line_dash='dot', line_color='#888888', row=1, col=1)
    fig.update_yaxes(title_text='H (token1)', row=1, col=1)
    fig.update_yaxes(title_text='Gross input (token1)', row=2, col=1)
    fig.update_yaxes(title_text='DEX / (DEX+CEX)', row=3, col=1)
    fig.update_xaxes(type='log', row=1, col=1)
    fig.update_xaxes(type='log', row=2, col=1)
    fig.update_xaxes(type='log', title_text='Evaluation time-mean input fee (bps, log scale)', row=3, col=1)
    fig.update_layout(template='plotly_white', width=1100, height=1100, font=dict(size=17),
        title=dict(text=f'A05 pilot — {model} — evaluation N={n}<br>'
                        '<sup>Mean ± sample SD (ddof=1); not final inference</sup>'),
        margin=dict(l=110, r=45, t=130, b=240),
        legend=dict(orientation='h', yanchor='top', y=-.13, x=0, font=dict(size=14)),
        meta=dict(scope='pilot_not_final_economic_inference', dispersion='SD', ddof=1,
                  x='evaluation_time_mean_bps', H_population='ordinary', volume_population='whole_pool',
                  routing='mean_per_replica_ratio_not_pooled_ratio', information='DEX_and_oracle_separated'))
    return fig


def publish_figures(bundle, output):
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    result = verify_benchmark(bundle)
    if output.exists():
        raise FileExistsError(output)
    with (bundle/'summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    output.mkdir(parents=True)
    models = sorted({r['model'] for r in rows})
    for model in models:
        fig = curve_figure(rows, model)
        fig.write_html(output/(model+'.html'))
        fig.write_image(output/(model+'.png'), width=1100, height=1100, scale=1.5)
    if any(not (output/(m+'.'+ext)).is_file() for m in models for ext in ['html', 'png']):
        raise ValueError('Expected figure artifact missing')
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = dict(scope=result['scope'], bundle=str(bundle), summary_sha256=sha(bundle/'summary.csv'),
                    generator_sha256=sha(Path(__file__)), models=models,
                    artifacts={p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()})
    (output/'manifest.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(publish_figures(args.bundle, args.output), indent=2))


if __name__ == '__main__':
    main()
