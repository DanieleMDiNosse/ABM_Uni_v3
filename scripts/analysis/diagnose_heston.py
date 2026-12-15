"""A01: isolated, reproducible audit of projected Euler versus the declared CIR law.

No simulator defaults are changed. Exact CIR transitions apply ONLY to variance,
not to the correlated Heston price. Internal dt and all horizons are in seconds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import gamma, ncx2, norm

from core.heston import qe_m_step

ROOT = Path(__file__).resolve().parents[2]
METHODS = ('projected_euler', 'exact_cir_variance', 'gbm_theta', 'qe_m')  # append: preserve older stream IDs


def cir_moments(v, dt, p):
    """Conditional mean/variance of CIR, including deterministic eta=0."""
    decay = math.exp(-p['kappa'] * dt)
    one_minus = -math.expm1(-p['kappa'] * dt)
    return {'mean': p['theta'] + (v - p['theta']) * decay,
            'variance': (v * p['eta']**2 * decay * one_minus / p['kappa']
                         + p['theta'] * p['eta']**2 * one_minus**2 / (2 * p['kappa']))}


def projected_moments(v, dt, p):
    """Moments of max(0, a+bZ); not moments of the continuous-time CIR law."""
    a = v + p['kappa'] * (p['theta'] - v) * dt
    b = p['eta'] * math.sqrt(v * dt)
    if b == 0:
        return {'mean': max(0.0, a), 'variance': 0.0, 'probability_negative': float(a < 0)}
    d = a / b
    mean = a * norm.cdf(d) + b * norm.pdf(d)
    second = (a*a + b*b) * norm.cdf(d) + a*b * norm.pdf(d)
    return {'mean': float(mean), 'variance': float(max(0.0, second - mean*mean)),
            'probability_negative': float(norm.cdf(-d))}


def heston_log_return_cf(u, horizon, p):
    """Continuous Heston log-return CF, in the decaying-exponential representation.

    The principal square root gives the little-Heston-trap form at real u.
    This is a joint continuous-time reference, not the CF of the QE law.
    eta=0 uses the exact deterministic integrated variance Gaussian limit.
    """
    u = np.asarray(u, dtype=complex)
    k, theta, eta, rho, v0, mu = (p[key] for key in ('kappa', 'theta', 'eta', 'rho', 'v0', 'mu'))
    if eta == 0:
        integrated = theta*horizon + (v0-theta)*(-math.expm1(-k*horizon))/k
        return np.exp(1j*u*(mu*horizon-integrated/2) - u*u*integrated/2)
    a = k - rho*eta*1j*u
    d = np.sqrt(a*a + eta*eta*(u*u+1j*u))
    # Rationalize (a-d)/eta² before subtraction loses the O(eta²) real part.
    # log((1-g*exp(-dT))/(1-g)) = log1p(eta²*x_scaled). Divide
    # analytically via log1p(x)/x, whose value at x=0 is exactly one.
    # This is an equivalent formula, not a small-eta deterministic fallback.
    h = -(u*u+1j*u)/(a+d)
    g_scaled = h/(a+d)
    g = eta*eta*g_scaled
    one_minus_decay = -np.expm1(-d*horizon)
    decay = 1-one_minus_decay
    x_scaled = g_scaled*one_minus_decay/(1-g)
    x = eta*eta*x_scaled
    log1p_over_x = np.divide(np.log1p(x), x, out=np.ones_like(x), where=x != 0)
    # Complex NumPy log1p can itself lose the tiny real part. Its convergent
    # series has remainder O(|x|^5) here (<1e-20), below double roundoff.
    log1p_over_x = np.where(abs(x) < 1e-4, 1-x/2+x*x/3-x**3/4+x**4/5, log1p_over_x)
    c = 1j*u*mu*horizon + k*theta*(h*horizon - 2*x_scaled*log1p_over_x)
    big_d = h * one_minus_decay/(1-g*decay)
    return np.exp(c + big_d*v0)


def projected_step(v, dt, p, z1, z2):
    """Vectorized diagnostic analogue of ReferenceMarket at dt=1.

    v: instantaneous log-price variance per second. Return is a log-price change;
    both drift and diffusion use the OLD variance, before state projection.
    """
    v = np.maximum(v, 0.0)
    proposal = v + p['kappa'] * (p['theta'] - v) * dt + p['eta'] * np.sqrt(v * dt) * z1
    ret = (p['mu'] - 0.5 * v) * dt + np.sqrt(v * dt) * (
        p['rho'] * z1 + math.sqrt(1 - p['rho']**2) * z2)
    return np.maximum(proposal, 0.0), ret, proposal < 0.0


def exact_cir_step(v, dt, p, rng):
    """Sample the exact conditional variance marginal; no joint price is supplied."""
    if p['eta'] == 0:
        return p['theta'] + (v - p['theta']) * math.exp(-p['kappa'] * dt)
    one_minus = -math.expm1(-p['kappa'] * dt)
    scale = p['eta']**2 * one_minus / (4 * p['kappa'])
    df = 4 * p['kappa'] * p['theta'] / p['eta']**2
    noncentrality = np.asarray(v) * math.exp(-p['kappa'] * dt) / scale
    return scale * rng.noncentral_chisquare(df, noncentrality)


def acf(series, lag):
    """Biased sample ACF by independent path; undefined constant paths return None."""
    centered = series - np.mean(series, axis=1, keepdims=True)
    denominator = np.sum(centered**2, axis=1)
    numerator = np.sum(centered[:, :-lag] * centered[:, lag:], axis=1)
    result = np.full(len(series), np.nan)
    np.divide(numerator, denominator, out=result, where=denominator > 0)
    return np.array([float(v) if np.isfinite(v) else None for v in result], dtype=object)


def validate_design(c, p):
    """Fail before any output creation on an unsupported physical-time design."""
    if c.get('schema_version') != 1 or isinstance(c.get('schema_version'), bool):
        raise ValueError('Unsupported diagnostic design version')
    for field in ('paths_per_seed', 'horizon_seconds', 'burn_seconds'):
        value = c[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f'{field} must be a nonnegative integer')
    if c['paths_per_seed'] < 2 or not 0 <= c['burn_seconds'] < c['horizon_seconds']:
        raise ValueError('Require paths>=2 and 0<=burn<horizon')
    seeds = c['seeds']
    if not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be unique nonnegative integers')
    dts = c['dts_seconds']
    if not dts or len(set(dts)) != len(dts):
        raise ValueError('dt grid must be nonempty and unique')
    for dt in dts:
        if isinstance(dt, bool) or not math.isfinite(dt) or dt <= 0 or dt > 1 or not math.isclose(
                1 / dt, round(1 / dt), rel_tol=0, abs_tol=1e-12):
            raise ValueError('Each dt must divide the common one-second observation interval')
    methods = c['methods']
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError('Unknown or duplicate methods')
    fraction = c['near_zero_theta_fraction']
    if isinstance(fraction, bool) or not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError('Near-zero diagnostic fraction must lie in (0,1)')
    lags = c['acf_lags_seconds']
    if not lags or len(set(lags)) != len(lags) or any(
            type(lag) is not int or not 0 < lag < c['horizon_seconds'] - c['burn_seconds'] for lag in lags):
        raise ValueError('ACF lags must be unique positive physical seconds smaller than retained horizon')
    if set(p) != {'kappa', 'theta', 'eta', 'rho', 'v0', 'mu'} or any(
            isinstance(v, bool) or not math.isfinite(v) for v in p.values()):
        raise ValueError('Require finite, explicit Heston parameters')
    if p['kappa'] <= 0 or p['theta'] <= 0 or p['eta'] < 0 or p['v0'] <= 0 or not -1 <= p['rho'] <= 1:
        raise ValueError('Require kappa,theta,v0>0, eta>=0 and rho in [-1,1]')


def parameters_from_scenario(source):
    """Read the source's explicit Heston law, preserving zero versus absent v0."""
    if source['cex_sigma_mode'] != 'heston' or source.get('cex_heston_theta_schedule'):
        raise ValueError('Diagnostic requires a constant-parameter Heston source scenario')
    fields = {'kappa': 'cex_heston_kappa', 'theta': 'cex_heston_theta', 'eta': 'cex_heston_sigma_v',
              'rho': 'cex_heston_rho', 'mu': 'cex_mu'}
    if any(isinstance(source[key], bool) for key in fields.values()):
        raise ValueError('Boolean Heston parameters are not supported')
    p = {short: float(source[long]) for short, long in fields.items()}
    initial = source.get('cex_heston_v0')
    if isinstance(initial, bool) or (initial is None and isinstance(source['cex_sigma'], bool)):
        raise ValueError('Boolean initial volatility is not supported')
    p['v0'] = float(source['cex_sigma'])**2 if initial is None else float(initial)
    return p


def _batch(c, p, method, dt, seed):
    n, horizon, burn = c['paths_per_seed'], c['horizon_seconds'], c['burn_seconds']
    substeps = round(1 / dt)
    # Independent named streams, NOT a coupled-shock design across methods/dt.
    stream = np.random.SeedSequence([seed, METHODS.index(method), substeps])
    rng = np.random.default_rng(stream)
    v = np.full(n, p['theta'] if method == 'gbm_theta' else p['v0'])
    mean_v = np.zeros(n)
    zero_time = np.zeros(n)
    near_time = np.zeros(n)
    clips = np.zeros(n)
    longest_near = np.zeros(n)
    current_near = np.zeros(n)
    longest_zero = np.zeros(n)
    current_zero = np.zeros(n)
    returns = np.zeros((n, horizon - burn)) if method != 'exact_cir_variance' else None
    observed_v = np.empty((n, horizon - burn))
    curve = []
    near_threshold = c['near_zero_theta_fraction'] * p['theta']
    for second in range(horizon):
        one_second_return = np.zeros(n)
        curve.append({'second': second, 'mean_variance': float(v.mean()),
                      'variance_across_paths': float(v.var(ddof=1))})
        for _ in range(substeps):
            if second >= burn:
                near, zero = v <= near_threshold, v == 0.0
                mean_v += v * dt
                zero_time += zero * dt
                near_time += near * dt
                current_near = np.where(near, current_near + dt, 0.0)
                current_zero = np.where(zero, current_zero + dt, 0.0)
                longest_near = np.maximum(longest_near, current_near)
                longest_zero = np.maximum(longest_zero, current_zero)
            if method == 'projected_euler':
                z = rng.standard_normal((2, n))
                v, ret, clipped = projected_step(v, dt, p, z[0], z[1])
                one_second_return += ret
                if second >= burn:
                    clips += clipped
            elif method == 'qe_m':
                z = rng.standard_normal((2, n))
                v, ret = qe_m_step(v, dt, kappa=p['kappa'], theta=p['theta'], eta=p['eta'],
                                  rho=p['rho'], mu=p['mu'], z_variance=z[0], z_price=z[1])
                one_second_return += ret
            elif method == 'exact_cir_variance':
                v = exact_cir_step(v, dt, p, rng)
            else:
                one_second_return += ((p['mu'] - 0.5 * p['theta']) * dt
                                      + math.sqrt(p['theta'] * dt) * rng.standard_normal(n))
        if second >= burn:
            observed_v[:, second - burn] = v
            if returns is not None:
                returns[:, second - burn] = one_second_return
    curve.append({'second': horizon, 'mean_variance': float(v.mean()), 'variance_across_paths': float(v.var(ddof=1))})
    duration = horizon - burn
    metrics = {'mean_variance': mean_v / duration, 'terminal_variance': v,
               'zero_time_share': zero_time / duration, 'near_zero_time_share': near_time / duration,
               'longest_observed_near_zero_spell_seconds': longest_near,
               'longest_observed_zero_spell_seconds': longest_zero}
    if method == 'projected_euler':
        metrics['negative_proposal_share'] = clips / (duration * substeps)
    if returns is not None:
        metrics['realized_squared_return_per_second'] = np.sum(returns**2, axis=1) / duration
        metrics['variance_one_second_returns'] = np.var(returns, axis=1, ddof=1)
        metrics['mean_log_return_per_second'] = np.mean(returns, axis=1)
        metrics['discounted_price_growth'] = np.exp(np.sum(returns, axis=1)-p['mu']*duration)
        for lag in c['acf_lags_seconds']:
            metrics[f'acf_squared_returns_lag_{lag}s'] = acf(returns**2, lag)
    records = [{'method': method, 'dt_seconds': dt, 'seed': seed, 'path': i,
                **{key: None if value[i] is None else float(value[i]) for key, value in metrics.items()}}
               for i in range(n)]
    thresholds = p['theta'] * np.logspace(-12, 4, 97)
    flat = np.sort(observed_v, axis=None)
    distribution = [{'variance_threshold': float(threshold),
                     'cdf': float(np.searchsorted(flat, threshold, side='right') / len(flat))}
                    for threshold in thresholds]
    return records, curve, distribution


def _write_csv(path, records):
    fields = list(dict.fromkeys(key for row in records for key in row))
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _plots(output, summary, curves, distributions, p):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    groups = list(dict.fromkeys((r['method'], r['dt_seconds']) for r in summary))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    fig2, ax2 = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for group_index, (method, dt) in enumerate(groups):
        label = f'{method}, dt={dt:g}s'
        color = f'C{group_index}'
        curve = [r for r in curves if r['method'] == method and r['dt_seconds'] == dt]
        times = sorted({r['second'] for r in curve})
        axes[0].plot(times, [np.mean([r['mean_variance'] for r in curve if r['second'] == t]) / p['theta']
                             for t in times], label=label, color=color)
        dist = [r for r in distributions if r['method'] == method and r['dt_seconds'] == dt]
        thresholds = sorted({r['variance_threshold'] for r in dist})
        axes[1].semilogx(np.array(thresholds) / p['theta'],
                        [np.mean([r['cdf'] for r in dist if r['variance_threshold'] == v]) for v in thresholds],
                        label=label, color=color)
        acfs = [r for r in summary if r['method'] == method and r['dt_seconds'] == dt
                and r['metric'].startswith('acf_squared') and r['mean'] is not None]
        if acfs:
            lags = [int(r['metric'].split('_')[-1][:-1]) for r in acfs]
            axes[2].plot(lags, [r['mean'] for r in acfs], 'o-', label=label, color=color)
        if method in ('projected_euler', 'qe_m'):
            row = next(r for r in summary if r['method'] == method and r['dt_seconds'] == dt
                       and r['metric'] == 'mean_variance')
            ax2.errorbar([dt], [row['mean'] / p['theta']], yerr=[row['mc_se'] / p['theta']], fmt='o',
                         color='C0' if method == 'projected_euler' else 'C3', label=method)
    if p['eta'] > 0:
        x = np.logspace(-12, 4, 300)
        shape = 2 * p['kappa'] * p['theta'] / p['eta']**2
        axes[1].semilogx(x, gamma.cdf(x * p['theta'], a=shape, scale=p['eta']**2 / (2*p['kappa'])),
                        'k--', label='CIR stationary law (analytic)')
    for ax in (axes[0], ax2):
        ax.axhline(1, color='black', ls='--')
        ax.set_ylabel('Mean variance / theta')
    axes[0].set_xlabel('Physical time (seconds)')
    axes[1].set(xlabel='Variance threshold / theta (log scale)', ylabel='CDF at common 1s observations')
    axes[2].set(xlabel='Physical lag (seconds)', ylabel='Mean per-path ACF of squared 1s returns')
    ax2.set(xscale='log', xlabel='Internal dt (seconds)',
            title='Variance bias (bars: Monte Carlo SE, not path SD)')
    for ax in (*axes, ax2):
        ax.grid(alpha=0.25)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, fontsize=9)
    fig.savefig(output / 'heston_diagnostics.png', dpi=170)
    fig2.savefig(output / 'variance_bias.png', dpi=170)
    plt.close(fig)
    plt.close(fig2)


def run_diagnostic(c, p, output, *, render=False):
    """Execute an isolated design, writing a new evidence root and per-path data."""
    validate_design(c, p)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    source_hashes = {s: _hash(ROOT / s) for s in ('core/utils.py', 'core/heston.py',
                                               'scripts/analysis/diagnose_heston.py')}
    started = time.perf_counter()
    records, curves, distributions = [], [], []
    for method in c['methods']:
        dts = c['dts_seconds'] if method in ('projected_euler', 'qe_m') else [1.0]
        for dt in dts:
            for seed in c['seeds']:
                rows, curve, distribution = _batch(c, p, method, dt, seed)
                records.extend(rows)
                for target, source in ((curves, curve), (distributions, distribution)):
                    target.extend([{'method': method, 'dt_seconds': dt, 'seed': seed, **row} for row in source])
    summary = []
    keys = list(dict.fromkeys(k for row in records for k in row if k not in ('method', 'dt_seconds', 'seed', 'path')))
    for method, dt in dict.fromkeys((r['method'], r['dt_seconds']) for r in records):
        group = [r for r in records if (r['method'], r['dt_seconds']) == (method, dt)]
        for key in keys:
            values = np.array([r[key] for r in group if r.get(key) is not None], dtype=float)
            if len(values) and not np.isfinite(values).all():
                raise ValueError(f'Nonfinite metric: {method}, {key}')
            sd = float(values.std(ddof=1)) if len(values) > 1 else None
            summary.append({'method': method, 'dt_seconds': dt, 'metric': key, 'n_paths': len(values),
                            'mean': float(values.mean()) if len(values) else None, 'sd_across_paths_ddof1': sd,
                            'mc_se': sd / math.sqrt(len(values)) if sd is not None else None})
    theory = {'feller_ratio': 2 * p['kappa'] * p['theta'] / p['eta']**2 if p['eta'] else None,
              'conditional_at_theta': [{'dt_seconds': dt, 'projected': projected_moments(p['theta'], dt, p),
                                        'cir': cir_moments(p['theta'], dt, p)} for dt in c['dts_seconds']],
              'exact_expected_integrated_variance_after_burn': p['theta'] * (c['horizon_seconds'] - c['burn_seconds'])
              + (p['v0'] - p['theta']) * (math.exp(-p['kappa'] * c['burn_seconds'])
                                         - math.exp(-p['kappa'] * c['horizon_seconds'])) / p['kappa']}
    output.mkdir(parents=True, exist_ok=False)
    _write_csv(output / 'per_path.csv', records)
    _write_csv(output / 'summary.csv', summary)
    _write_csv(output / 'time_moments.csv', curves)
    _write_csv(output / 'distribution.csv', distributions)
    (output / 'theory.json').write_text(json.dumps(theory, indent=2, allow_nan=False) + '\n')
    (output / 'design_snapshot.yml').write_text(yaml.safe_dump({'design': c, 'parameters': p}, sort_keys=False))
    if render:
        _plots(output, summary, curves, distributions, p)
    version = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False)
    manifest = {'scope': 'isolated_reference_process_not_abm_policy_comparison', 'design': c, 'parameters': p,
                'exact_cir_scope': 'variance_marginal_only_no_price', 'code_git_head_observed': version.stdout.strip(),
                'python': sys.version, 'platform': platform.platform(),
                'rng': 'PCG64 SeedSequence(seed,method_index,substeps)',
                'coupling': 'independent_streams_no_claim_of_shared_shocks',
                'observation_seconds': 1, 'occupation_definition': 'left_state_grid_time_after_burn_at_internal_dt',
                'spell_definition': 'longest_observed_grid_spell_censored_by_analysis_window_not_mean_exit_time',
                'distribution_definition': 'post_burn_right_endpoint_variance_at_common_one_second_grid',
                'acf_definition': 'demeaned_squared_1s_returns_per_path_biased_sample_ACF_null_if_constant',
                'source_hashes': source_hashes,
                'packages': {s: importlib.metadata.version(s) for s in ('numpy', 'scipy', 'matplotlib', 'pyyaml')},
                'elapsed_seconds': time.perf_counter() - started, 'path_rows': len(records),
                'numeric_sha256': {s: _hash(output / s) for s in ('per_path.csv', 'summary.csv', 'time_moments.csv',
                                                                'distribution.csv', 'theory.json')}}
    if render:
        manifest['figure_sha256'] = {s: _hash(output / s) for s in ('heston_diagnostics.png', 'variance_bias.png')}
    if any(_hash(ROOT / s) != digest for s, digest in source_hashes.items()):
        raise ValueError('Source changed during diagnostic; do not certify this output')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    return manifest


def run_joint_validation(c, p, output):
    """Independent one-second terminal ensembles versus continuous joint references.

    Six-MC-SE gates use independent terminal paths, not observations along a
    path. Variance/CDF gates additionally allow the predeclared 2%/0.02 bias.
    The CF gate has no added bias allowance. Passing here alone does not certify
    the stationary near-zero distribution or longer-horizon ABM conclusions.
    """
    validate_design(c, p)
    joint = c['joint_validation']
    check = c | {'seeds': joint['seeds'], 'paths_per_seed': joint['paths_per_seed']}
    validate_design(check, p)
    if type(joint['horizon_seconds']) is not int or joint['horizon_seconds'] != 1:
        raise ValueError('Joint validation currently requires a one-second horizon')
    frequencies = joint['scaled_frequencies']
    if not frequencies or len(set(frequencies)) != len(frequencies) or any(
            isinstance(x, bool) or not math.isfinite(x) or x <= 0 for x in frequencies):
        raise ValueError('Scaled CF frequencies must be finite, positive and unique')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    sources = {s: _hash(ROOT / s) for s in ('core/heston.py', 'scripts/analysis/diagnose_heston.py')}
    n = joint['paths_per_seed']
    u = np.array(frequencies)/math.sqrt(p['theta'])
    cf = heston_log_return_cf(u, 1.0, p)
    moments = cir_moments(p['v0'], 1.0, p)
    thresholds = p['theta'] * np.array([0.01, 0.1, 1.0, 10.0])
    if p['eta'] > 0:
        scale = p['eta']**2*(-math.expm1(-p['kappa']))/(4*p['kappa'])
        cdf = ncx2.cdf(thresholds/scale, 4*p['kappa']*p['theta']/p['eta']**2,
                       p['v0']*math.exp(-p['kappa'])/scale)
    else:
        cdf = (thresholds >= moments['mean']).astype(float)
    rows, ensembles, passed_steps = [], {}, []

    def record(dt, metric, argument, observed, expected, se, bias):
        error = abs(observed-expected)
        tolerance = bias + 6*se
        # Roundoff tolerance only, never a change to a metric or its denominator.
        scale = (moments['mean']**2 if metric == 'variance_second_central_moment'
                 else moments['mean'] if metric == 'variance_mean' else 1.0)
        roundoff = 64*np.finfo(float).eps*max(scale, abs(expected))
        passed = error <= tolerance + roundoff
        rows.append({'dt_seconds': dt, 'metric': metric, 'argument': argument,
                     'observed_real': float(np.real(observed)), 'observed_imag': float(np.imag(observed)),
                     'expected_real': float(np.real(expected)), 'expected_imag': float(np.imag(expected)),
                     'absolute_error': float(error), 'mc_se': float(se), 'bias_allowance': float(bias),
                     'tolerance': float(tolerance), 'roundoff_tolerance': float(roundoff),
                     'passed': bool(passed), 'n_paths': total})

    for dt in c['dts_seconds']:
        substeps = round(1/dt)
        vs, rs = [], []
        for seed in joint['seeds']:
            rng = np.random.default_rng(np.random.SeedSequence([seed, 30, substeps]))
            v, ret = np.full(n, p['v0']), np.zeros(n)
            for _ in range(substeps):
                z = rng.standard_normal((2, n))
                v, increment = qe_m_step(v, dt, kappa=p['kappa'], theta=p['theta'], eta=p['eta'],
                                         rho=p['rho'], mu=p['mu'], z_variance=z[0], z_price=z[1])
                ret += increment
            vs.append(v)
            rs.append(ret)
        v, ret = np.concatenate(vs), np.concatenate(rs)
        total = len(v)
        start = len(rows)
        record(dt, 'variance_mean', '', v.mean(), moments['mean'], v.std(ddof=1)/math.sqrt(total),
               0.02*moments['mean'])
        squared = (v-moments['mean'])**2
        record(dt, 'variance_second_central_moment', '', squared.mean(), moments['variance'],
               squared.std(ddof=1)/math.sqrt(total), 0.02*moments['variance'])
        growth = np.exp(ret-p['mu'])
        record(dt, 'discounted_price_growth', '', growth.mean(), 1.0, growth.std(ddof=1)/math.sqrt(total), 0)
        for i, frequency in enumerate(u):
            observed = np.mean(np.exp(1j*frequency*ret))
            se = math.sqrt(max(0.0, 1-abs(cf[i])**2)/total)
            record(dt, 'price_cf', frequencies[i], observed, cf[i], se, 0)
        for threshold, expected in zip(thresholds, cdf):
            observed = np.mean(v <= threshold)
            record(dt, 'variance_cdf', threshold/p['theta'], observed, expected,
                   math.sqrt(expected*(1-expected)/total), 0.02)
        if all(r['passed'] for r in rows[start:]):
            passed_steps.append(substeps)
        ensembles[f'terminal_substeps_{substeps}.npz'] = {
            'variance': v, 'log_return': ret, 'seed': np.repeat(joint['seeds'], n),
            'path': np.tile(np.arange(n), len(joint['seeds']))}
    output.mkdir(parents=True, exist_ok=False)
    _write_csv(output / 'joint_validation.csv', rows)
    for name, arrays in ensembles.items():
        np.savez_compressed(output / name, **arrays)
    manifest = {'scope': 'qe_m_joint_validation_against_continuous_heston_and_cir', 'design': c, 'parameters': p,
                'source_hashes': sources, 'joint_passed_substeps': passed_steps,
                'rng': 'PCG64 SeedSequence(seed,30,substeps); independent between step sizes',
                'conditional_initial_variance': p['v0'], 'cf_frequency_definition': 'scaled_frequency/sqrt(theta*1s)',
                'path_rows': sum(len(a['variance']) for a in ensembles.values()),
                'numeric_sha256': {s: _hash(output / s) for s in ['joint_validation.csv', *ensembles]},
                'elapsed_seconds': time.perf_counter()-started, 'python': sys.version,
                'packages': {s: importlib.metadata.version(s) for s in ('numpy', 'scipy', 'pyyaml')},
                'gate': '6 independent-path MC SE; variance relative bias 0.02; CDF bias 0.02; CF no bias allowance'}
    if any(_hash(ROOT / s) != digest for s, digest in sources.items()):
        raise ValueError('Source changed during joint validation')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--joint-validation', action='store_true',
                        help='One-second independent terminal-path CF/CIR gates')
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    c = yaml.safe_load(config_bytes)
    source_path = ROOT / c['source_scenario']
    source_bytes = source_path.read_bytes()
    source = yaml.safe_load(source_bytes)['simulate']
    p = parameters_from_scenario(source)
    manifest = (run_joint_validation(c, p, args.output) if args.joint_validation
                else run_diagnostic(c, p, args.output, render=True))
    # Preserve both declared input files, not only the effective subset above.
    if args.config.read_bytes() != config_bytes or source_path.read_bytes() != source_bytes:
        raise ValueError('Input config changed during diagnostic; do not certify this output')
    (args.output / 'diagnostic_config_snapshot.yml').write_bytes(config_bytes)
    (args.output / 'source_scenario_snapshot.yml').write_bytes(source_bytes)
    manifest['input_sha256'] = {'diagnostic_config': hashlib.sha256(config_bytes).hexdigest(),
                              'source_scenario': hashlib.sha256(source_bytes).hexdigest()}
    manifest['command'] = sys.argv
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(args.output.resolve()), 'elapsed_seconds': manifest['elapsed_seconds'],
                      'path_rows': manifest['path_rows']}, indent=2))


if __name__ == '__main__':
    main()
