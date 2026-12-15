"""Contracts for data-informed Heston fits; synthetic inputs only."""
import hashlib
import io
import zipfile

import numpy as np
import pytest

try:
    from scripts.analysis import heston_informed_fit as hf
except ImportError:
    hf = None


def api():
    assert hf is not None, 'data-informed Heston analysis module is not implemented'
    return hf


def test_month_download_verifies_checksum_and_reuses_bytes(tmp_path):
    module = api()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        archive.writestr('ETHUSDT-1s-2023-01.csv', '1672531200000,1,1,1,1,0,1672531200999,0,0,0,0,0\n')
    payload = buffer.getvalue()
    calls = []

    def fetch(url, target):
        calls.append(url)
        target.write_bytes((hashlib.sha256(payload).hexdigest() + '  ETHUSDT-1s-2023-01.zip').encode()
                           if url.endswith('.CHECKSUM') else payload)

    result = module.acquire_month(tmp_path, '2023-01', fetcher=fetch)
    assert result['status'] == 'verified'
    before = (tmp_path / result['path']).stat().st_mtime_ns
    second = module.acquire_month(tmp_path, '2023-01', fetcher=fetch)
    assert second['reused'] and len(calls) == 2
    assert (tmp_path / result['path']).stat().st_mtime_ns == before


def test_bad_checksum_is_not_published(tmp_path):
    module = api()

    def fetch(url, target):
        target.write_bytes(('0' * 64 + '  ETHUSDT-1s-2023-01.zip').encode()
                           if url.endswith('.CHECKSUM') else b'not the expected bytes')

    with pytest.raises(ValueError, match='checksum'):
        module.acquire_month(tmp_path, '2023-01', fetcher=fetch)
    assert not (tmp_path / 'ETHUSDT-1s-2023-01.zip').exists()


def test_nonoverlapping_variance_uses_calendar_time_and_full_support():
    module = api()
    times = np.arange(601, dtype=np.int64) * 1000 + 1672531200000
    close = np.exp(np.arange(601) * 0.001)
    panel = module.realized_panel(times, close, step_s=5, window_s=300)
    assert len(panel) == 2
    np.testing.assert_allclose(panel['variance'], (0.005 ** 2) / 5, rtol=1e-10)
    np.testing.assert_allclose(panel['log_return'], 0.3, rtol=1e-10)
    assert np.diff(panel['timestamp_ms']).tolist() == [300000]


def test_gap_invalidates_affected_window_without_bridging():
    module = api()
    times = np.arange(601, dtype=np.int64) * 1000 + 1672531200000
    keep = np.arange(601) != 150
    panel = module.realized_panel(times[keep], np.exp(np.arange(601)[keep] * 0.001), step_s=5, window_s=300)
    assert len(panel) == 1
    assert panel.iloc[0]['timestamp_ms'] == 1672531800000


@pytest.mark.parametrize('bad', [0.0, -1.0, np.nan, np.inf])
def test_invalid_prices_rejected(bad):
    module = api()
    with pytest.raises(ValueError, match='price'):
        module.realized_panel(np.arange(11) * 1000, np.array([1.] * 10 + [bad]), step_s=1, window_s=5)


def test_duplicate_timestamps_rejected():
    module = api()
    with pytest.raises(ValueError, match='timestamp'):
        module.realized_panel(np.array([0, 1000, 1000]), np.ones(3), step_s=1, window_s=2)


def test_integrated_cir_covariance_recovers_analytic_parameters():
    module = api()
    lags = np.arange(1, 13)
    theta, kappa, alpha = 2e-9, 0.001, 2.0
    expected = module.integrated_covariance(lags, 300, theta, kappa, alpha)
    fit = module.fit_covariance(theta, expected, 300, min_feller=1.1)
    assert fit['feller_ratio'] == pytest.approx(alpha, rel=1e-4)
    assert fit['kappa'] == pytest.approx(kappa, rel=1e-4)
    assert fit['sigma_v'] ** 2 == pytest.approx(2 * fit['kappa'] * theta / alpha, rel=1e-4)


def test_feller_constraint_is_enforced_for_incompatible_covariance():
    module = api()
    covariance = module.integrated_covariance(np.arange(1, 13), 300, 2e-9, 0.001, 0.2)
    result = module.fit_covariance(2e-9, covariance, 300, min_feller=1.1)
    assert result['feller_ratio'] >= 1.1 * (1 - 1e-12)
    assert result['constraint_active']
    assert result['relative_covariance_rmse'] > 0.1


def test_covariance_pairs_never_cross_missing_windows():
    module = api()
    times = np.array([300, 600, 1500, 1800]) * 1000
    values = np.array([1., 2., 3., 4.])
    covariance, counts = module.empirical_covariance(times, values, 300, max_lag=1)
    assert counts.tolist() == [2]
    assert covariance[0] == pytest.approx(0.75)


def test_constant_variance_is_explicit_degenerate_case():
    module = api()
    result = module.fit_covariance(2e-9, np.zeros(12), 300, min_feller=1.1)
    assert result['status'] == 'unidentified_persistence'
    assert result['kappa'] is None and result['sigma_v'] is None


def test_hierarchical_fit_preserves_persistence_when_feller_binds():
    module = api()
    covariance = module.integrated_covariance(np.arange(1, 13), 300, 2e-9, 0.001, 0.2)
    free = module.fit_informed(2e-9, covariance, 300, min_feller=1e-4)
    constrained = module.fit_informed(2e-9, covariance, 300, min_feller=1.1)
    assert constrained['kappa'] == pytest.approx(0.001, rel=1e-4)
    assert constrained['kappa'] == pytest.approx(free['kappa'], rel=1e-10)
    assert free['feller_ratio'] == pytest.approx(0.2, rel=1e-4)
    assert constrained['feller_ratio'] == pytest.approx(1.1, rel=1e-10)
    assert constrained['relative_covariance_rmse'] > 0.5


def test_hierarchical_fit_recovers_compatible_integrated_covariance():
    module = api()
    covariance = module.integrated_covariance(np.arange(1, 13), 300, 2e-9, 0.001, 2.0)
    result = module.fit_informed(2e-9, covariance, 300, min_feller=1.1)
    assert result['kappa'] == pytest.approx(0.001, rel=1e-4)
    assert result['feller_ratio'] == pytest.approx(2.0, rel=1e-4)
    assert result['relative_covariance_rmse'] < 1e-4


def test_daily_sufficient_moments_match_exact_calendar_pairs():
    module = api()
    times = np.array([300, 600, 1500, 1800]) * 1000
    values = np.array([1., 2., 3., 4.])
    import pandas as pd
    panel = pd.DataFrame({'timestamp_ms': times, 'variance': values})
    moments = module.daily_moments(panel, 300, max_lag=1)
    theta, covariance, counts = module.combine_moments(moments)
    assert theta == pytest.approx(2.5)
    assert covariance[0] == pytest.approx(0.75)
    assert counts.tolist() == [2]


def test_daily_moments_do_not_invent_overnight_pairs():
    module = api()
    import pandas as pd
    panel = pd.DataFrame({'timestamp_ms': np.array([300, 600, 86700, 87000]) * 1000,
                          'variance': [1., 2., 3., 4.]})
    moments = module.daily_moments(panel, 300, max_lag=1)
    theta, covariance, counts = module.combine_moments(moments)
    assert theta == pytest.approx(2.5)
    assert counts.tolist() == [2]
    assert covariance[0] == pytest.approx(0.75)
