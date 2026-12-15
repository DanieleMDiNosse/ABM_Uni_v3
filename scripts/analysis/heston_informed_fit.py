"""Data-informed, explicitly approximate Heston parametrization in physical seconds.

Raw Binance spot candles are preserved. Realized variance is an observation
proxy, not the latent CIR variance. No ABM scenarios are changed by this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

BASE = 'https://data.binance.vision/data/spot/monthly/klines/ETHUSDT/1s/'


def fetch_url(url, target):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as response, target.open('wb') as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def sha256(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def acquire_month(root, month, *, fetcher=fetch_url):
    """Verify/reuse one original monthly archive; never overwrite a final ZIP."""
    if re.fullmatch(r'2023-(0[1-9]|1[0-2])', month) is None:
        raise ValueError('Expected a month of 2023')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    name = f'ETHUSDT-1s-{month}.zip'
    path = root / name
    checksum = root / (name + '.CHECKSUM')
    url = BASE + name
    if not checksum.exists():
        partial = root / (checksum.name + '.partial')
        fetcher(url + '.CHECKSUM', partial)
        os.link(partial, checksum)
        partial.unlink()
    fields = checksum.read_text().split()
    if (len(fields) < 2 or re.fullmatch('[0-9a-fA-F]{64}', fields[0]) is None
            or fields[1].lstrip('*') != name):
        raise ValueError('Malformed published checksum')
    reused = path.exists()
    candidate = path if reused else root / (name + '.partial')
    if not reused:
        fetcher(url, candidate)
    digest = sha256(candidate)
    if digest != fields[0].lower():
        raise ValueError('Published checksum mismatch')
    with zipfile.ZipFile(candidate) as archive:
        names = archive.namelist()
        if names != [name[:-4] + '.csv'] or archive.testzip() is not None:
            raise ValueError('Unexpected or corrupt ZIP contents')
        uncompressed = sum(info.file_size for info in archive.infolist())
    if not reused:
        os.link(candidate, path)
        candidate.unlink()
    return {'month': month, 'symbol': 'ETHUSDT', 'interval': '1s', 'status': 'verified',
            'path': name, 'url': url, 'checksum_url': url + '.CHECKSUM',
            'sha256': digest, 'bytes': path.stat().st_size,
            'uncompressed_bytes': uncompressed, 'reused': reused}


def realized_panel(times_ms, close, *, step_s, window_s):
    """Nonoverlapping RV/H (log-price variance per second), full-support only.

    Closes are sampled at exact multiples of step_s. A sampled return is invalid
    if ANY raw one-second observation is missing within its interval. Windows
    contain returns ending in (start,end], never returns across absent support.
    """
    times = np.asarray(times_ms)
    prices = np.asarray(close, dtype=float)
    if (times.ndim != 1 or prices.ndim != 1 or len(times) != len(prices)
            or times.dtype.kind not in 'iu'):
        raise ValueError('Invalid timestamp/price arrays')
    if len(times) < 2:
        return pd.DataFrame(columns=['timestamp_ms', 'variance', 'log_return'])
    if np.any(np.diff(times) <= 0) or np.any(times % 1000):
        raise ValueError('Invalid or duplicate timestamp')
    if np.any(~np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError('Invalid price')
    if (isinstance(step_s, bool) or isinstance(window_s, bool)
            or int(step_s) != step_s or int(window_s) != window_s
            or step_s <= 0 or window_s <= 0 or window_s % step_s):
        raise ValueError('Window must be a positive multiple of price step')
    indices = np.flatnonzero(times % (step_s * 1000) == 0)
    chosen = times[indices]
    returns = np.diff(np.log(prices[indices]))
    valid = (np.diff(chosen) == step_s * 1000) & (np.diff(indices) == step_s)
    returns[~valid] = np.nan
    bucket = (chosen[1:] - 1) // (window_s * 1000)
    frame = pd.DataFrame({'bucket': bucket, 'r': returns, 'r2': returns ** 2})
    grouped = frame.groupby('bucket', sort=True).agg(n=('r', 'count'),
                                                      variance=('r2', 'sum'), log_return=('r', 'sum'))
    grouped = grouped[grouped['n'] == window_s // step_s].copy()
    grouped['timestamp_ms'] = (grouped.index.to_numpy() + 1) * window_s * 1000
    grouped['variance'] /= window_s
    return grouped[['timestamp_ms', 'variance', 'log_return']].reset_index(drop=True)


def empirical_covariance(times_ms, variance, window_s, *, max_lag=12):
    """Global-mean-centered pair covariance with exact calendar-lag membership."""
    times = np.asarray(times_ms, dtype=np.int64)
    values = np.asarray(variance, dtype=float)
    if len(times) != len(values) or np.any(np.diff(times) <= 0):
        raise ValueError('Invalid covariance timestamps')
    if len(values) == 0 or np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError('Invalid variance proxy')
    centered = values - values.mean()
    covariance, counts = [], []
    for lag in range(1, max_lag + 1):
        target = times + lag * window_s * 1000
        positions = np.searchsorted(times, target)
        source = np.flatnonzero(positions < len(times))
        source = source[times[positions[source]] == target[source]]
        counts.append(len(source))
        covariance.append(float(np.mean(centered[source] * centered[positions[source]]))
                          if len(source) else np.nan)
    return np.asarray(covariance), np.asarray(counts)


def integrated_covariance(lags, window_s, theta, kappa, alpha):
    """Stationary CIR average-variance covariance for nonoverlapping windows.

    alpha=2*kappa*theta/eta^2 is the Feller ratio. For h>=1, Cov(I_0/H,I_h/H)
    = theta^2/alpha * ((1-exp(-kappa H))/(kappa H))^2 * exp(-kappa H(h-1)).
    Measurement noise/jumps/leverage in realized variance are NOT in this formula.
    """
    lags = np.asarray(lags, dtype=float)
    if theta <= 0 or kappa <= 0 or alpha <= 0 or window_s <= 0 or np.any(lags < 1):
        raise ValueError('Invalid CIR covariance parameters')
    x = kappa * window_s
    attenuation = -np.expm1(-x) / x
    return (theta ** 2 / alpha) * attenuation ** 2 * np.exp(-x * (lags - 1))


def fit_covariance(theta, covariance, window_s, *, min_feller=1.1):
    """Approximate minimum-distance fit to normalized positive-lag RV covariances.

    This is moment-informed parametrization, not likelihood calibration of the
    latent Heston law. The unconstrained reference uses min_feller=1e-4.
    """
    covariance = np.asarray(covariance, dtype=float)
    if not np.isfinite(theta) or theta <= 0 or min_feller <= 0:
        raise ValueError('Invalid scale or Feller constraint')
    if not np.all(np.isfinite(covariance)):
        raise ValueError('Nonfinite empirical covariance')
    if np.max(covariance) <= 0:
        return {'status': 'unidentified_persistence', 'kappa': None, 'sigma_v': None,
                'theta': float(theta), 'feller_ratio': None}
    lags = np.arange(1, len(covariance) + 1)
    normalized = covariance / theta ** 2
    # Physical persistence bounds: 1 second to 30 days; explicit identifiability guard.
    lower = np.log([1 / (30 * 86400), min_feller])
    upper = np.log([1.0, 1e6])

    def residual(parameters):
        kappa, alpha = np.exp(parameters)
        return integrated_covariance(lags, window_s, 1.0, kappa, alpha) - normalized

    fits = []
    for kappa0 in [1 / 3600, 1 / 300, 1 / 86400]:
        start = np.clip(np.log([kappa0, max(min_feller * 1.01, 1.)]), lower + 1e-9, upper - 1e-9)
        fits.append(least_squares(residual, start, bounds=(lower, upper),
                                  xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=2000))
    fitted = min(fits, key=lambda fit: np.dot(fit.fun, fit.fun))
    if not fitted.success:
        raise RuntimeError('Covariance optimization did not converge')
    kappa, alpha = np.exp(fitted.x)
    eta = np.sqrt(2 * kappa * theta / alpha)
    model = integrated_covariance(lags, window_s, theta, kappa, alpha)
    norm = np.sqrt(np.mean(covariance ** 2))
    return {'status': 'estimated_approximate', 'theta': float(theta), 'kappa': float(kappa),
            'sigma_v': float(eta), 'feller_ratio': float(alpha),
            'constraint_active': bool(alpha <= min_feller * (1 + 1e-5)),
            'persistence_at_search_boundary': bool(kappa < np.exp(lower[0]) * 1.001 or kappa > 0.999),
            'half_life_seconds': float(np.log(2) / kappa),
            'relative_covariance_rmse': float(np.sqrt(np.mean((model - covariance) ** 2)) / norm),
            'empirical_covariance_normalized': normalized.tolist(),
            'model_covariance_normalized': (model / theta ** 2).tolist()}


def fit_informed(theta, covariance, window_s, *, min_feller=1.1):
    """Hierarchical moment-informed fit: mean, persistence, constrained amplitude.

    Fit decay C_h/C_1 first, which is independent of the variance amplitude.
    Then recover alpha from C_1 and project alpha onto the declared feasible set.
    This preserves observed persistence when empirical dispersion is incompatible
    with Feller; the amplitude mismatch is reported, never hidden by kappa->0.
    """
    covariance = np.asarray(covariance, dtype=float)
    if (not np.isfinite(theta) or theta <= 0 or not np.isfinite(min_feller)
            or min_feller <= 0 or window_s <= 0 or len(covariance) < 2
            or np.any(~np.isfinite(covariance))):
        raise ValueError('Invalid moment inputs')
    if covariance[0] <= 0:
        return {'status': 'unidentified_persistence', 'theta': float(theta),
                'kappa': None, 'sigma_v': None, 'feller_ratio': None}
    lags = np.arange(len(covariance))
    normalized_shape = covariance / covariance[0]
    lower, upper = np.log(1 / (30 * 86400)), 0.

    def residual(log_kappa):
        return np.exp(-np.exp(log_kappa[0]) * window_s * lags[1:]) - normalized_shape[1:]

    fitted = least_squares(residual, [np.log(1 / 3600)], bounds=([lower], [upper]),
                           ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not fitted.success:
        raise RuntimeError('Persistence optimization failed')
    kappa = float(np.exp(fitted.x[0]))
    a = -np.expm1(-kappa * window_s) / (kappa * window_s)
    raw_alpha = float(theta ** 2 * a ** 2 / covariance[0])
    alpha = max(raw_alpha, min_feller)
    eta = float(np.sqrt(2 * kappa * theta / alpha))
    model = integrated_covariance(lags + 1, window_s, theta, kappa, alpha)
    return {'status': 'estimated_approximate', 'method': 'hierarchical_mean_decay_amplitude',
            'theta': float(theta), 'kappa': kappa, 'sigma_v': eta, 'feller_ratio': float(alpha),
            'unconstrained_feller_ratio': raw_alpha, 'constraint_active': raw_alpha < min_feller,
            'persistence_at_search_boundary': bool(kappa < np.exp(lower) * 1.001 or kappa > 0.999),
            'half_life_seconds': float(np.log(2) / kappa),
            'shape_rmse': float(np.sqrt(np.mean(fitted.fun ** 2))),
            'relative_covariance_rmse': float(np.sqrt(np.mean((model - covariance) ** 2))
                                              / np.sqrt(np.mean(covariance ** 2))),
            'empirical_covariance_normalized': (covariance / theta ** 2).tolist(),
            'model_covariance_normalized': (model / theta ** 2).tolist()}


def daily_moments(panel, window_s, *, max_lag=12):
    """Sufficient moments per UTC day; pairs never cross daily boundaries."""
    rows = []
    day_keys = (panel['timestamp_ms'].to_numpy(dtype=np.int64) - 1) // 86400000
    for day, frame in panel.groupby(day_keys, sort=True):
        times = frame['timestamp_ms'].to_numpy(dtype=np.int64)
        values = frame['variance'].to_numpy(dtype=float)
        pair_n, sum_x, sum_y, sum_xy = [], [], [], []
        for lag in range(1, max_lag + 1):
            targets = times + lag * window_s * 1000
            positions = np.searchsorted(times, targets)
            source = np.flatnonzero(positions < len(times))
            source = source[times[positions[source]] == targets[source]]
            x, y = values[source], values[positions[source]]
            pair_n.append(len(x))
            sum_x.append(x.sum())
            sum_y.append(y.sum())
            sum_xy.append(np.dot(x, y))
        rows.append({'day': day, 'n': len(values), 'sum': values.sum(), 'pair_n': pair_n,
                     'sum_x': sum_x, 'sum_y': sum_y, 'sum_xy': sum_xy})
    if not rows:
        raise ValueError('Empty daily moments')
    return {key: np.asarray([row[key] for row in rows]) for key in rows[0]}


def combine_moments(moments):
    n = moments['n'].sum()
    theta = float(moments['sum'].sum() / n)
    counts = moments['pair_n'].sum(axis=0)
    if np.any(counts == 0):
        raise ValueError('Insufficient calendar pairs')
    numerator = moments['sum_xy'].sum(axis=0) - theta * (
        moments['sum_x'].sum(axis=0) + moments['sum_y'].sum(axis=0))
    return theta, numerator / counts + theta ** 2, counts


def prepare_panels(raw_root, output_root):
    """Verify complete raw acquisition, then write nine frozen RV panels."""
    raw_root, output_root = Path(raw_root), Path(output_root)
    manifest_path = raw_root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    expected = [f'2023-{i:02d}' for i in range(1, 13)]
    if (manifest['state'] != 'complete' or [r['month'] for r in manifest['records']] != expected
            or any(r['status'] != 'verified' for r in manifest['records'])):
        raise ValueError('Incomplete or mismatched raw acquisition')
    output_root.mkdir(parents=True, exist_ok=False)
    source_hash = sha256(__file__)
    with (output_root / 'producer_source.py').open('xb') as target:
        target.write(Path(__file__).read_bytes())
    frames = {(step, window): [] for step in [1, 5, 10] for window in [60, 300, 900]}
    audits, gaps = [], []
    previous_time = None
    for record in manifest['records']:
        path = raw_root / record['path']
        if sha256(path) != record['sha256']:
            raise ValueError(f'Changed raw archive: {path.name}')
        with zipfile.ZipFile(path) as archive:
            with archive.open(path.name[:-4] + '.csv') as source:
                data = pd.read_csv(source, header=None, usecols=[0, 4, 5, 8],
                                   dtype={0: 'int64', 4: 'float64', 5: 'float64', 8: 'int64'})
        times = data[0].to_numpy()
        close = data[4].to_numpy()
        if (len(times) < 2 or np.any(np.diff(times) <= 0) or np.any(times % 1000)
                or np.any(~np.isfinite(close)) or np.any(close <= 0)):
            raise ValueError('Invalid raw timestamps/prices')
        if previous_time is not None and times[0] <= previous_time:
            raise ValueError('Month overlap or regression')
        joined = np.concatenate(([previous_time], times)) if previous_time is not None else times
        differences = np.diff(joined)
        for index in np.flatnonzero(differences != 1000):
            gaps.append({'previous_ms': int(joined[index]), 'next_ms': int(joined[index + 1]),
                         'missing_seconds': int(differences[index] // 1000 - 1)})
        previous_time = int(times[-1])
        audit = {'month': record['month'], 'rows': len(data), 'first_ms': int(times[0]),
                 'last_ms': int(times[-1]), 'zero_trade_rows': int((data[8] == 0).sum()),
                 'zero_volume_rows': int((data[5] == 0).sum()),
                 'unchanged_adjacent_closes': int((np.diff(close) == 0).sum())}
        audits.append(audit)
        for (step, window), collected in frames.items():
            collected.append(realized_panel(times, close, step_s=step, window_s=window))
        print(json.dumps({'prepared_month': record['month'], **audit}), flush=True)
    outputs = []
    for (step, window), collected in frames.items():
        panel = pd.concat(collected, ignore_index=True)
        path = output_root / f'panel_step{step}_window{window}.csv.gz'
        panel.to_csv(path, index=False, compression={'method': 'gzip', 'mtime': 0})
        outputs.append({'price_step_seconds': step, 'window_seconds': window, 'path': path.name,
                        'rows': len(panel), 'sha256': sha256(path)})
    if sha256(__file__) != source_hash:
        raise RuntimeError('Preparation source changed during processing')
    receipt = {'state': 'complete', 'raw_manifest': str(manifest_path.resolve()),
               'raw_manifest_sha256': sha256(manifest_path), 'source_sha256': source_hash,
               'raw_root': str(raw_root.resolve()), 'raw_records': manifest['records'],
               'monthly_audit': audits, 'gaps': gaps, 'outputs': outputs,
               'month_boundary_policy': 'each month processed independently; incomplete first/last RV windows excluded',
               'timestamp_convention': ('Binance candle open timestamp labels its close; '
                                        'uniform one-second offset not corrected'),
               'return_policy': 'raw gaps invalidate sampled returns/windows; zeros retained; no tail trimming'}
    with (output_root / 'preparation.json').open('x') as target:
        json.dump(receipt, target, indent=2)
        target.write('\n')


def acquire_year(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    snapshot = root / 'acquisition_source.py'
    if not snapshot.exists():
        with snapshot.open('xb') as output:
            output.write(Path(__file__).read_bytes())
    records = []
    months = [f'2023-{i:02d}' for i in range(1, 13)]
    started = datetime.now(timezone.utc).isoformat()
    payload = {'state': 'incomplete'}
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(acquire_month, root, month): month for month in months}
        for future in as_completed(futures):
            month = futures[future]
            try:
                record = future.result()
            except Exception as exc:
                record = {'month': month, 'status': 'error', 'error': str(exc)}
            records.append(record)
            payload = {'symbol': 'ETHUSDT', 'interval': '1s', 'requested_months': months,
                       'started_utc': started, 'code_sha256': sha256(snapshot),
                       'code_snapshot': snapshot.name,
                       'state': 'complete' if len(records) == 12 and all(r['status'] == 'verified' for r in records)
                       else 'incomplete', 'records': sorted(records, key=lambda r: r['month'])}
            partial = root / 'manifest.json.partial'
            partial.write_text(json.dumps(payload, indent=2) + '\n')
            partial.replace(root / 'manifest.json')
            print(json.dumps(record), flush=True)
    if payload['state'] != 'complete':
        raise RuntimeError('Acquisition incomplete; see manifest')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['acquire', 'prepare'])
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path)
    args = parser.parse_args()
    if args.command == 'acquire':
        acquire_year(args.raw_root)
    elif args.command == 'prepare':
        if args.output_root is None:
            parser.error('--output-root is required for prepare')
        prepare_panels(args.raw_root, args.output_root)


if __name__ == '__main__':
    main()
