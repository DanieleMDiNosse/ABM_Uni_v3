"""Frozen report for approximate Feller-constrained Heston parameters, not ABM runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from core.heston import qe_m_step, validate_qe_parameters
from scripts.analysis.heston_informed_fit import (
    combine_moments,
    daily_moments,
    fit_informed,
    integrated_covariance,
    sha256,
)

SPLIT_MS = 1696118400000  # 2023-10-01 00:00 UTC, frozen before seeing estimates.
MIN_FELLER = 1.1


def build_candidate(fit):
    """Export a candidate parameter PATCH, never a replacement historical run."""
    theta, kappa, eta = (float(fit[key]) for key in ['theta', 'kappa', 'sigma_v'])
    if not all(np.isfinite([theta, kappa, eta])) or theta <= 0 or kappa <= 0 or eta <= 0:
        raise ValueError('Invalid candidate coefficients')
    ratio = 2 * kappa * theta / eta ** 2
    if ratio < MIN_FELLER * (1 - 1e-12):
        raise ValueError('Feller constraint not met')
    if fit.get('persistence_at_search_boundary', False):
        raise ValueError('Persistence not identified away from search boundary')
    validate_qe_parameters(kappa=kappa, theta=theta, eta=eta, rho=0., mu=0.)
    return {'purpose': 'candidate parameter patch, not a complete simulation scenario',
            'time_unit': 'second', 'source_proxy': 'Binance spot ETHUSDT 2023; trade closes, not midprice',
            'feller_ratio_recomputed': float(ratio), 'minimum_feller_ratio': MIN_FELLER,
            'parameter_status': {'theta': 'empirical training mean realized variance per second',
                                 'kappa': 'approximate decay fit of integrated-variance covariance',
                                 'sigma_v': 'empirical covariance amplitude subject to explicit Feller constraint',
                                 'rho': 'assumed zero; NOT identified by variance-only moments',
                                 'mu': 'assumed zero to preserve driftless price benchmark',
                                 'v0': 'initialization at theta, not estimated historical initial state'},
            'simulate': {'cex_sigma_mode': 'heston', 'cex_mu': 0., 'cex_sigma': float(np.sqrt(theta)),
                         'cex_heston_theta': theta, 'cex_heston_kappa': kappa,
                         'cex_heston_sigma_v': eta, 'cex_heston_rho': 0., 'cex_heston_v0': theta,
                         'cex_heston_scheme': 'qe_m', 'cex_heston_substeps': 128}}


def numerical_check(fit, *, horizon, dt, paths, seed, rho=0.):
    """Native QE-M moment/martingale screening; paths, not steps, are replicates."""
    theta, kappa, eta = (float(fit[key]) for key in ['theta', 'kappa', 'sigma_v'])
    steps = round(horizon / dt)
    if not np.isclose(steps * dt, horizon):
        raise ValueError('Horizon must be an integer number of steps')
    rng = np.random.default_rng(seed)
    variance = np.full(paths, theta)
    returns = np.zeros(paths)
    negatives = 0
    for _ in range(steps):
        next_variance, increment = qe_m_step(variance, dt, kappa=kappa, theta=theta, eta=eta,
                                            rho=rho, mu=0., z_price=rng.standard_normal(paths),
                                            z_variance=rng.standard_normal(paths))
        variance = np.asarray(next_variance, dtype=float)
        returns += np.asarray(increment, dtype=float)
        negatives += int(np.count_nonzero(variance < 0))
    ex = np.exp(-kappa * horizon)
    expected_var = theta * eta ** 2 * (1 - ex ** 2) / (2 * kappa)
    mean_se = variance.std(ddof=1) / np.sqrt(paths)
    squared = (variance - variance.mean()) ** 2
    var_se = squared.std(ddof=1) / np.sqrt(paths)
    price = np.exp(returns)
    price_se = price.std(ddof=1) / np.sqrt(paths)
    variance_pass = abs(variance.mean() - theta) <= 6 * mean_se
    second_pass = abs(variance.var(ddof=1) - expected_var) <= 0.02 * expected_var + 6 * var_se
    price_pass = abs(price.mean() - 1) <= 6 * price_se
    finite = bool(np.all(np.isfinite(variance)) and np.all(np.isfinite(price)))
    return {'horizon_seconds': horizon, 'dt_seconds': dt, 'paths': paths, 'seed': seed, 'rho': rho,
            'variance_mean_over_theta': float(variance.mean() / theta),
            'variance_second_central_moment_over_theory': float(variance.var(ddof=1) / expected_var),
            'price_martingale_mean': float(price.mean()), 'price_mean_mcse': float(price_se),
            'negative_variance_states': negatives, 'finite': finite,
            'passed': bool(variance_pass and second_pass and price_pass and finite and negatives == 0),
            'gate': 'mean and martingale within 6 MCSE; variance within 2 percent plus 6 MCSE'}


def bootstrap(moments, window_s, *, replications=200, seed=20261117):
    """Seven-calendar-day moving-block percentile stability ranges, approximate."""
    rng = np.random.default_rng(seed)
    n = len(moments['day'])
    if np.any(np.diff(moments['day']) != 1):
        raise ValueError('Daily bootstrap requires a contiguous observed day calendar')
    rows = []
    for replicate in range(replications):
        starts = rng.integers(0, n - 7 + 1, size=int(np.ceil(n / 7)))
        indices = np.concatenate([np.arange(start, start + 7) for start in starts])[:n]
        sampled = {key: value[indices] for key, value in moments.items()}
        theta, covariance, _ = combine_moments(sampled)
        fitted = fit_informed(theta, covariance, window_s, min_feller=MIN_FELLER)
        rows.append({'replicate': replicate, **{key: fitted.get(key) for key in
                    ['theta', 'kappa', 'sigma_v', 'feller_ratio', 'unconstrained_feller_ratio',
                     'half_life_seconds', 'constraint_active', 'persistence_at_search_boundary']}})
    return pd.DataFrame(rows)


def synthetic_recovery(*, seed=20261118, paths=16384):
    """Independent exact CIR transitions + trapezoidal Gaussian RV proxy at 5s.

    This tests the observation approximation in an ideal diffusion setting, not
    exact joint Heston inference, jumps or price microstructure noise.
    """
    theta, kappa, alpha, dt, window = 2e-9, 0.001, 2., 5., 300
    eta = np.sqrt(2 * kappa * theta / alpha)
    rng = np.random.default_rng(seed)
    variance = rng.gamma(alpha, theta / alpha, paths)
    observations = np.zeros((paths, 13))
    ex = np.exp(-kappa * dt)
    scale = eta ** 2 * (1 - ex) / (4 * kappa)
    degrees = 4 * kappa * theta / eta ** 2
    for block in range(13):
        rv = np.zeros(paths)
        for _ in range(round(window / dt)):
            next_variance = scale * rng.noncentral_chisquare(degrees, variance * ex / scale)
            integrated = (variance + next_variance) * dt / 2
            rv += integrated * rng.standard_normal(paths) ** 2
            variance = next_variance
        observations[:, block] = rv / window
    mean = float(observations.mean())
    covariance = np.array([np.mean((observations[:, :-lag] - mean) * (observations[:, lag:] - mean))
                           for lag in range(1, 13)])
    estimated = fit_informed(mean, covariance, window, min_feller=MIN_FELLER)
    errors = {'theta': estimated['theta'] / theta - 1, 'kappa': estimated['kappa'] / kappa - 1,
              'feller_ratio': estimated['feller_ratio'] / alpha - 1}
    return {'seed': seed, 'paths': paths, 'true': {'theta': theta, 'kappa': kappa, 'alpha': alpha},
            'estimated': estimated, 'relative_errors': errors,
            'passed_20_percent_screen': all(abs(value) < 0.2 for value in errors.values()),
            'scope': 'exact CIR transitions, trapezoidal integrated variance and independent Gaussian RV approximation'}


def run(prepared_root, output_root):
    prepared_root, output_root = Path(prepared_root), Path(output_root)
    preparation_path = prepared_root / 'preparation.json'
    preparation = json.loads(preparation_path.read_text())
    if preparation['state'] != 'complete':
        raise ValueError('Incomplete preparation')
    if sha256(prepared_root / 'producer_source.py') != preparation['source_sha256']:
        raise ValueError('Preparation producer identity mismatch')
    raw_manifest = Path(preparation['raw_manifest'])
    if sha256(raw_manifest) != preparation['raw_manifest_sha256']:
        raise ValueError('Raw acquisition manifest changed')
    raw_root = Path(preparation['raw_root'])
    for record in preparation['raw_records']:
        if sha256(raw_root / record['path']) != record['sha256']:
            raise ValueError('Raw bytes changed')
    output_root.mkdir(parents=True, exist_ok=False)
    source_identity = {'report': sha256(__file__),
                       'estimator': sha256(Path(__file__).with_name('heston_informed_fit.py')),
                       'native_kernel': sha256(Path(__file__).parents[2] / 'core' / 'heston.py')}
    for label, source in [('report', Path(__file__)),
                          ('estimator', Path(__file__).with_name('heston_informed_fit.py')),
                          ('native_kernel', Path(__file__).parents[2] / 'core' / 'heston.py')]:
        with (output_root / f'producer_{label}.py').open('xb') as target:
            target.write(source.read_bytes())
    rows, complete_fits = [], []
    primary, primary_moments, primary_panel, primary_holdout = None, None, None, None
    for record in preparation['outputs']:
        path = prepared_root / record['path']
        if sha256(path) != record['sha256']:
            raise ValueError('Prepared panel changed')
        panel = pd.read_csv(path)
        if len(panel) != record['rows']:
            raise ValueError('Prepared panel count mismatch')
        step, window = record['price_step_seconds'], record['window_seconds']
        max_lag = 3600 // window
        for period, part in [('training', panel[panel.timestamp_ms <= SPLIT_MS]),
                             ('heldout_descriptive_refit', panel[panel.timestamp_ms > SPLIT_MS])]:
            moments = daily_moments(part, window, max_lag=max_lag)
            theta, covariance, counts = combine_moments(moments)
            fit = fit_informed(theta, covariance, window, min_feller=MIN_FELLER)
            values = part.variance.to_numpy()
            row = {'price_step_seconds': step, 'window_seconds': window, 'period': period,
                   'windows': len(part), 'days': len(moments['day']),
                   **{key: fit[key] for key in ['theta', 'kappa', 'sigma_v', 'feller_ratio',
                      'unconstrained_feller_ratio', 'constraint_active', 'half_life_seconds',
                      'shape_rmse', 'relative_covariance_rmse', 'persistence_at_search_boundary']},
                   'rv_coefficient_of_variation': float(values.std(ddof=1) / values.mean()),
                   'annualized_volatility': float(np.sqrt(theta * 365 * 86400)),
                   'rv_median': float(np.median(values)), 'rv_q99': float(np.quantile(values, 0.99))}
            rows.append(row)
            complete_fits.append({**row, 'full_fit': fit, 'lag_pair_counts': counts.tolist()})
            if (step, window, period) == (5, 300, 'training'):
                primary, primary_moments, primary_panel = fit, moments, part
            if (step, window, period) == (5, 300, 'heldout_descriptive_refit'):
                primary_holdout = (part, covariance)
    assert (primary is not None and primary_moments is not None
            and primary_holdout is not None and primary_panel is not None)
    candidate = build_candidate(primary)
    with (output_root / 'candidate_parameters.yml').open('x') as target:
        yaml.safe_dump(candidate, target, sort_keys=False)
    pd.DataFrame(rows).to_csv(output_root / 'sensitivity.csv', index=False)
    boot = bootstrap(primary_moments, 300)
    boot.to_csv(output_root / 'bootstrap.csv', index=False)
    ranges = {key: {'p025': float(boot[key].quantile(.025)), 'median': float(boot[key].median()),
                    'p975': float(boot[key].quantile(.975))}
              for key in ['theta', 'kappa', 'sigma_v', 'half_life_seconds', 'unconstrained_feller_ratio']}
    numerical = [numerical_check(primary, horizon=horizon, dt=dt, paths=32768, seed=seed, rho=rho)
                 for horizon, dt, seed, rho in [(1., 1., 101, 0.), (1., 1/128, 102, 0.),
                                                (60., 1., 103, 0.), (60., .25, 104, 0.),
                                                (60., 1., 105, -.5), (60., 1., 106, .5)]]
    recovery = synthetic_recovery()
    holdout_panel, holdout_covariance = primary_holdout
    heldout_prediction = integrated_covariance(np.arange(1, 13), 300, primary['theta'],
                                              primary['kappa'], primary['feller_ratio'])
    heldout_error = float(np.linalg.norm(heldout_prediction - holdout_covariance)
                          / np.linalg.norm(holdout_covariance))
    raw_rows = sum(row['rows'] for row in preparation['monthly_audit'])
    zero_trades = sum(row['zero_trade_rows'] for row in preparation['monthly_audit'])
    result = {'status': 'completed_approximate_parametrization_not_full_calibration',
              'primary_training_fit': primary, 'candidate': candidate,
              'bootstrap_stability_ranges_not_exact_confidence_intervals': ranges,
              'bootstrap': {'seed': 20261117, 'replications': 200, 'moving_block_days': 7,
                            'boundary_hits': int(boot.persistence_at_search_boundary.sum()),
                            'feller_bound_hits': int(boot.constraint_active.sum())},
              'data': {'raw_rows': raw_rows, 'zero_trade_rows': zero_trades,
                       'zero_trade_share': zero_trades / raw_rows,
                       'missing_seconds': sum(g['missing_seconds'] for g in preparation['gaps']),
                       'gap_count': len(preparation['gaps']), 'first_ms': preparation['monthly_audit'][0]['first_ms'],
                       'last_ms': preparation['monthly_audit'][-1]['last_ms']},
              'training': '2023-01-01 through 2023-09-30 UTC',
              'heldout': '2023-10-01 through 2023-12-31 UTC',
              'primary_price_step_seconds': 5, 'primary_variance_window_seconds': 300,
              'covariance_horizon_seconds': 3600, 'within_day_pairs_only': True,
              'heldout_frozen_training_covariance_relative_rmse': heldout_error,
              'heldout_mean_variance_over_training_theta': float(holdout_panel.variance.mean() / primary['theta']),
              'numerical_checks': numerical, 'synthetic_recovery': recovery, 'sensitivity': complete_fits,
              'provenance': {'preparation_sha256': sha256(preparation_path),
                             'raw_manifest_sha256': sha256(raw_manifest), 'source_identity': source_identity}}
    if not all(row['passed'] for row in numerical) or not recovery['passed_20_percent_screen']:
        result['status'] = 'numerical_or_recovery_gate_failed'
    with (output_root / 'results.json').open('x') as target:
        json.dump(result, target, indent=2, allow_nan=False)
        target.write('\n')
    plt.rcParams.update({'font.size': 12})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    empirical = np.array(primary['empirical_covariance_normalized'])
    model = np.array(primary['model_covariance_normalized'])
    lag_minutes = np.arange(1, 13) * 5
    axes[0].plot(lag_minutes, empirical, 'o-', label='Dati ETH/USDT')
    axes[0].plot(lag_minutes, model, 's-', label='Heston vincolato da Feller')
    axes[0].set(xlabel='Ritardo (minuti)', ylabel='Autocovarianza / theta²', title='Compromesso sulla dispersione')
    axes[0].legend()
    daily = primary_panel.assign(day=(primary_panel.timestamp_ms - 1) // 86400000).groupby('day').variance.mean()
    axes[1].plot(pd.to_datetime(daily.index, unit='D'), np.sqrt(daily * 365 * 86400) * 100)
    axes[1].axhline(np.sqrt(primary['theta'] * 365 * 86400) * 100, color='black', linestyle='--',
                    label='Scala stimata nel training')
    axes[1].set(xlabel='Training 2023', ylabel='Volatilità annualizzata (%)', title='Scala giornaliera osservata')
    axes[1].legend()
    fig.autofmt_xdate()
    fig.savefig(output_root / 'diagnostics.png', dpi=170)
    fig.savefig(output_root / 'diagnostics.pdf')
    plt.close(fig)
    for label, source in [('report', Path(__file__)),
                          ('estimator', Path(__file__).with_name('heston_informed_fit.py')),
                          ('native_kernel', Path(__file__).parents[2] / 'core' / 'heston.py')]:
        if sha256(source) != source_identity[label]:
            raise RuntimeError('Producer changed during estimation')
    if sha256(raw_manifest) != preparation['raw_manifest_sha256']:
        raise RuntimeError('Raw manifest changed during estimation')
    # Exact artifact identities: no claim that passing a formula test validates empirical fit.
    outputs = {path.name: sha256(path) for path in output_root.iterdir() if path.is_file()}
    with (output_root / 'artifacts.json').open('x') as target:
        json.dump({'outputs_sha256': outputs, 'results_status': result['status']}, target, indent=2)
    print(json.dumps({'status': result['status'], 'parameters': candidate['simulate'], 'ranges': ranges,
                      'numerical_passed': sum(row['passed'] for row in numerical),
                      'synthetic_recovery_errors': recovery['relative_errors'],
                      'relative_covariance_rmse': primary['relative_covariance_rmse'],
                      'data': result['data']}, indent=2))
    if result['status'] == 'numerical_or_recovery_gate_failed':
        raise RuntimeError('Numerical/recovery gate failed; retain artifacts, do not claim acceptance')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    run(args.prepared_root, args.output_root)


if __name__ == '__main__':
    main()
