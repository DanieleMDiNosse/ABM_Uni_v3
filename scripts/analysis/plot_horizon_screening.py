"""Read-only A05 diagnostics: screening_not_stationarity, not policy selection.

Example: python -m scripts.analysis.plot_horizon_screening --bundle SCREEN --output NEW
The output must be new and outside SCREEN. All present cohorts get separate plots;
public figure helpers default to all_lp (never sum SDs across cohorts).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from scripts.analysis import benchmark_fees as b
from scripts.analysis import screen_horizons as h

POLICIES = ('static_1bps', 'static_30bps', 'static_100bps',
            'volatility_dex', 'volatility_cex', 'toxicity')
COLORS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#000000')
BURNINS = (0., .2, .5)
DESIGN = dict(horizons=[40, 200, 600], burnin_fractions=list(BURNINS), band_blocks=200)
BAND_METRICS = (
    ('H_per_second', 'H (token1/s)', 1),
    ('fee_flow_per_second', 'Fee flow (token1/s)', 1),
    ('mint_per_second', 'Mint (events/s)', 1),
    ('burn_per_second', 'Burn (events/s)', 1),
    ('gross_input_per_second', 'Gross DEX input (token1/s)', 1),
    ('mean_fee', 'Mean fee (bps)', 10000),
    ('smart_dex_share', 'Smart DEX share (fraction)', 1),
)
NOTE = ('screening_not_stationarity | N=3 seed groups per point; error bars = SD (ddof=1), not MCSE'
        '<br>Temporal bands share the same seeds: not independent replicas; no stationarity claim.'
        '<br>volatility_dex: DEX-observed; volatility_cex and toxicity: oracle-assisted; static: constant.')


def _number(value):
    return None if value is None or value == '' else float(value)


def _validated(rows, model, cohort, block_time):
    """Validate the complete native metric/window grid; undefined estimates stay null."""
    if not math.isfinite(block_time) or block_time <= 0:
        raise ValueError('Require positive finite block_time in seconds')
    selected = [dict(r) for r in rows if r['model'] == model and r['cohort'] == cohort]
    wins = {w['window']: w for w in h.windows(DESIGN)}
    expected = {(p, w, m) for p in POLICIES for w in wins for m in h.METRICS}
    indexed = {}
    for r in selected:
        key = r['policy'], r['window'], r['metric']
        if key not in expected or key in indexed:
            raise ValueError('Unexpected/duplicate policy-window-metric')
        w = wins[r['window']]
        if (r['kind'] != w['kind'] or int(r['start_block']) != w['start']
                or int(r['end_block_exclusive']) != w['end']):
            raise ValueError('Window identity/bounds mismatch')
        if int(r['n']) != 3 or int(r['ddof']) != 1:
            raise ValueError('Require N=3 seed groups and SD ddof=1')
        mean, sd = _number(r['mean']), _number(r['SD'])
        available = int(r['available'])
        if mean is None:
            if (sd is not None or not 0 <= available < 3
                    or r['status'] != 'undefined_pair_no_complete_case_selection'):
                raise ValueError('Undefined summary status/availability mismatch')
        elif (not math.isfinite(mean) or sd is None or not math.isfinite(sd) or sd < 0
              or available != 3 or r['status'] != 'complete'):
            raise ValueError('Require finite mean and nonnegative SD for complete summaries')
        r.update(mean=mean, SD=sd, n=3, available=available)
        indexed[key] = r
    if set(indexed) != expected:
        raise ValueError(f'Incomplete summary for {model}/{cohort}')
    return indexed


def _style(fig, model, cohort, title, height):
    fig.update_layout(
        title=dict(text=f'{model} / {cohort}: {title}', x=.035, y=.99),
        template='plotly_white', width=1600, height=height,
        font=dict(size=19), margin=dict(l=110, r=310, t=210, b=110),
        legend=dict(x=1.04, y=1, font=dict(size=18), title_text='Series'),
        hovermode='closest',
    )
    fig.update_annotations(font_size=19)
    fig.add_annotation(text=NOTE, xref='paper', yref='paper', x=0, y=1.05,
                       xanchor='left', yanchor='bottom', align='left',
                       font=dict(size=16), showarrow=False)
    fig.update_xaxes(automargin=True, title_font_size=19)
    # Deliberately no range, bounds clamp, or zero floor: SD can extend below zero.
    fig.update_yaxes(automargin=True, title_font_size=19, zeroline=True)
    return fig


def _trace(points, xs, *, name, color, metric, scale=1, showlegend=True, group=None):
    def scaled(value):
        return None if value is None else value*scale
    return go.Scatter(
        x=xs, y=[scaled(r['mean']) for r in points], mode='lines+markers',
        name=name, legendgroup=group or name, showlegend=showlegend, connectgaps=False,
        line=dict(color=color, width=3), marker=dict(size=9),
        error_y=dict(type='data', array=[scaled(r['SD']) for r in points],
                     symmetric=True, visible=True, thickness=1.5, width=5),
        customdata=[[r['n'], r['available'], r['window']] for r in points],
        meta=dict(metric=metric),
        hovertemplate=('%{x} s<br>mean=%{y}<br>N=%{customdata[0]}, available=%{customdata[1]}'
                       '<br>%{customdata[2]}<extra>%{fullData.name}</extra>'),
    )


def curve_figure(summaryrows, model, block_time=5, *, cohort='all_lp'):
    """Six policy panels: native H rate (token1/s) versus full physical horizon.

    Each line is a burn-in fraction; plotted SD is already the between-seed SD of
    that window rate. Neither values nor SD are divided by duration a second time.
    """
    data = _validated(summaryrows, model, cohort, block_time)
    fig = make_subplots(rows=3, cols=2, subplot_titles=POLICIES,
                        vertical_spacing=.13, horizontal_spacing=.17)
    for i, policy in enumerate(POLICIES):
        row, col = i//2+1, i % 2+1
        for j, fraction in enumerate(BURNINS):
            ends = DESIGN['horizons']
            points = [data[policy, f'prefix_{end}_burn_{int(end*fraction)}', 'H_per_second']
                      for end in ends]
            fig.add_trace(_trace(points, [end*block_time for end in ends],
                                 name=f'burn-in {fraction:.0%}', color=COLORS[j],
                                 metric='H_per_second', showlegend=i == 0), row=row, col=col)
        fig.update_xaxes(title_text='Full horizon (physical seconds)', row=row, col=col)
        fig.update_yaxes(title_text='H (token1/s)', row=row, col=col)
    return _style(fig, model, cohort, 'H rate by horizon and burn-in', 1450)


def band_figure(summaryrows, model, block_time=5, *, cohort='all_lp'):
    """Nonoverlapping time bands, with N=3 seed groups separately at every point."""
    data = _validated(summaryrows, model, cohort, block_time)
    fig = make_subplots(rows=4, cols=2, subplot_titles=[m[1] for m in BAND_METRICS],
                        vertical_spacing=.12, horizontal_spacing=.17)
    bands = [w for w in h.windows(DESIGN) if w['kind'] == 'band']
    xs = [(w['start']+w['end'])/2*block_time for w in bands]
    for i, (metric, label, scale) in enumerate(BAND_METRICS):
        row, col = i//2+1, i % 2+1
        for policy, color in zip(POLICIES, COLORS):
            points = [data[policy, w['window'], metric] for w in bands]
            fig.add_trace(_trace(points, xs, name=policy, color=color, metric=metric,
                                 scale=scale, showlegend=i == 0), row=row, col=col)
        fig.update_xaxes(title_text='Band midpoint (physical seconds)', row=row, col=col)
        fig.update_yaxes(title_text=label, row=row, col=col)
    return _style(fig, model, cohort, 'Temporal band diagnostics', 1850)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_bundle(bundle, output):
    """Verify native evidence before rendering; never modify the input bundle.

    Success is recorded only after every PNG and self-contained HTML is written.
    Rendering failures propagate and leave no success manifest (partial files may
    remain for diagnosis); retry with a new output directory, never overwrite.
    """
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    if output == bundle or bundle in output.parents or output in bundle.parents:
        raise ValueError('Output and bundle must be disjoint')
    if output.exists():
        raise FileExistsError(output)
    verification = h.verify_screen(bundle)
    inputs = {name: _sha(bundle/name) for name in ['manifest.json', 'summary.csv']}
    manifest = json.loads((bundle/'manifest.json').read_text())
    design = manifest['design']
    if (any(design[k] != value for k, value in DESIGN.items())
            or design['static_bps'] != [1, 30, 100]
            or set(design['dynamic_policies']) != set(POLICIES[3:])
            or len(design['seeds']) != 3):
        raise ValueError('Require A05 six-policy, three-seed horizon design')
    base, _ = b._frozen_base(bundle, design['source_scenario'])
    block_time = base['block_time']
    with (bundle/'summary.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    cohorts = sorted({r['cohort'] for r in rows})
    if not cohorts or {r['model'] for r in rows} != set(design['models']):
        raise ValueError('Incomplete model/cohort summary')
    for model in design['models']:
        for cohort in cohorts:
            _validated(rows, model, cohort, block_time)
    output.mkdir(parents=True, exist_ok=False)
    source = output/'plot_horizon_screening.py'
    source.write_bytes(Path(__file__).read_bytes())
    artifacts = {source.name: _sha(source)}
    for model in design['models']:
        for cohort in cohorts:
            if cohort not in {'active', 'passive', 'seed', 'jit', 'ordinary', 'all_lp'}:
                raise ValueError('Unknown cohort')
            for label, maker in [('curves', curve_figure), ('bands', band_figure)]:
                fig = maker(rows, model, block_time, cohort=cohort)
                stem = f'{model}_{cohort}_{label}'
                png, html = output/f'{stem}.png', output/f'{stem}.html'
                fig.write_image(png, format='png', scale=1)
                fig.write_html(html, include_plotlyjs=True, full_html=True, auto_open=False)
                if (not png.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
                        or 'Plotly.newPlot' not in html.read_text()):
                    raise RuntimeError('Renderer did not produce real PNG/HTML')
                artifacts.update({p.name: _sha(p) for p in (png, html)})
    if inputs != {name: _sha(bundle/name) for name in inputs}:
        raise ValueError('Screen input changed while rendering')
    result = dict(interpretation='screening_not_stationarity', bundle=str(bundle),
                  input_hashes=inputs, plot_source_sha256=artifacts[source.name],
                  artifact_hashes=artifacts, verification=verification,
                  block_time_seconds=block_time, cohorts=cohorts, SD_ddof=1, n_seed_groups=3,
                  policy_parameters_source='verified immutable bundle manifest.plan',
                  frozen_policy_plan=manifest['plan'])
    with (output/'manifest.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render_bundle(args.bundle, args.output), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
