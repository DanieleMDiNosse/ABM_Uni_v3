"""Characterize the legacy reference-market law without changing the simulator."""

import math
from typing import Any

import numpy as np
import pytest

from core.utils import ReferenceMarket


def market(**overrides):
    params: dict[str, Any] = dict(m=2000.0, mu=0.0, sigma=0.00015, kappa=0.0,
                  sigma_mode='heston', heston_kappa=1.0, heston_theta=1e-8,
                  heston_sigma_v=0.001, heston_rho=-0.5, heston_v0=2.25e-8)
    return ReferenceMarket(**(params | overrides))


def shocks(monkeypatch, values):
    sequence = iter(values)
    monkeypatch.setattr(np.random, 'normal', lambda: next(sequence))


def test_negative_variance_proposal_projects_to_zero(monkeypatch):
    ref = market()
    shocks(monkeypatch, [-10.0, 0.0])
    ref.diffuse_only()
    assert ref._heston_v == 0.0
    assert ref.sigma == 0.0
    assert ref.m > 0.0


def test_zero_is_not_absorbing_when_theta_positive(monkeypatch):
    ref = market()
    ref._heston_v = 0.0  # Reachable runtime state; constructor v0 remains positive.
    ref.sigma = 0.0
    shocks(monkeypatch, [-100.0, 100.0])
    ref.diffuse_only()
    assert ref._heston_v == ref.heston_kappa * ref.heston_theta
    assert ref.sigma == math.sqrt(ref._heston_v)
    assert ref.m == pytest.approx(2000.0, abs=1e-12)


def test_price_uses_old_variance_even_when_next_variance_is_zero(monkeypatch):
    ref = market()
    v = ref._heston_v
    z1, z2 = -10.0, 2.0
    expected = ref.m * math.exp(-0.5 * v + math.sqrt(v) *
                               (ref.heston_rho * z1 + math.sqrt(1 - ref.heston_rho**2) * z2))
    shocks(monkeypatch, [z1, z2])
    ref.diffuse_only()
    assert ref._heston_v == 0.0
    assert ref.m == pytest.approx(expected, rel=1e-14)
    assert ref.m != 2000.0


@pytest.mark.parametrize('rho', [-1.0, 0.0, 1.0])
def test_price_correlation_and_sigma_sync(monkeypatch, rho):
    ref = market(heston_rho=rho)
    v = ref._heston_v
    z1, z2 = 0.2, -0.4
    expected_v = max(0.0, v + ref.heston_kappa * (ref.heston_theta - v)
                     + ref.heston_sigma_v * math.sqrt(v) * z1)
    expected_m = ref.m * math.exp(-0.5 * v + math.sqrt(v) *
                                 (rho * z1 + math.sqrt(1 - rho**2) * z2))
    shocks(monkeypatch, [z1, z2])
    ref.diffuse_only()
    assert ref._heston_v == pytest.approx(expected_v, rel=1e-14)
    assert ref.sigma == pytest.approx(math.sqrt(expected_v), rel=1e-14)
    assert ref.m == pytest.approx(expected_m, rel=1e-14)


def test_theta_zero_can_be_absorbing_without_implying_positive_theta_is(monkeypatch):
    ref = market(heston_theta=0.0)
    ref._heston_v = ref.sigma = 0.0
    shocks(monkeypatch, [1.0, 1.0])
    ref.diffuse_only()
    assert ref._heston_v == 0.0
    assert ref.m == pytest.approx(2000.0, abs=1e-12)


def test_static_volatility_retains_its_single_draw_gbm_law(monkeypatch):
    ref = market(sigma_mode='static', sigma=0.02, mu=0.001)
    shocks(monkeypatch, [0.7])
    ref.diffuse_only()
    assert ref.m == pytest.approx(2000 * math.exp(0.001 - 0.5 * 0.02**2 + 0.02 * 0.7), rel=1e-14)


def test_explicit_legacy_preserves_default_path_and_rng():
    state = np.random.get_state()
    try:
        np.random.seed(41)
        a = market()
        path_a = [(a.diffuse_only(), a._heston_v) for _ in range(50)]
        next_a = np.random.normal()
        np.random.seed(41)
        b = market(heston_scheme='euler_legacy', heston_substeps=1)
        path_b = [(b.diffuse_only(), b._heston_v) for _ in range(50)]
        assert path_a == path_b
        assert np.random.normal() == next_a
    finally:
        np.random.set_state(state)


def test_qem_substeps_cover_one_second_and_sync_sigma(monkeypatch):
    from core.heston import qe_m_step

    ref = market(heston_scheme='qe_m', heston_substeps=4)
    v, log_m = ref._heston_v, math.log(ref.m)
    # ReferenceMarket draws variance normal first, independent price normal second.
    shocks(monkeypatch, [0.2, -0.3] * 4)
    for _ in range(4):
        v, ret = qe_m_step(v, 0.25, kappa=1, theta=1e-8, eta=0.001, rho=-0.5,
                          mu=0, z_variance=0.2, z_price=-0.3)
        log_m += ret
    ref.diffuse_only()
    assert ref._heston_v == pytest.approx(v, rel=1e-14)
    assert ref.m == pytest.approx(math.exp(log_m), rel=1e-14)
    assert ref.sigma == math.sqrt(ref._heston_v)


@pytest.mark.parametrize('settings', [dict(heston_scheme='unknown'), dict(heston_substeps=True),
                                     dict(heston_substeps=1.5), dict(heston_substeps=0),
                                     dict(heston_scheme='euler_legacy', heston_substeps=2),
                                     dict(heston_scheme='qe_m', heston_theta=float('nan'))])
def test_invalid_heston_discretization_is_rejected(settings):
    with pytest.raises(ValueError):
        market(**settings)


@pytest.mark.parametrize('v0', [0.0, 1e-25])
def test_qem_initial_variance_has_no_inherited_legacy_floor(v0):
    ref = market(heston_scheme='qe_m', heston_v0=v0)
    assert ref._heston_v == v0
    assert ref.sigma == math.sqrt(v0)


def test_qem_zero_volatility_fallback_and_positive_theta_can_leave_zero(monkeypatch):
    ref = market(heston_scheme='qe_m', heston_v0=None, sigma=0.0)
    shocks(monkeypatch, [10.0, 0.0])
    ref.diffuse_only()
    assert ref._heston_v > 0
    assert ref.sigma == math.sqrt(ref._heston_v)
    assert math.isfinite(ref.m)


def test_legacy_initialization_still_rejects_zero_and_keeps_historical_floor():
    with pytest.raises(ValueError):
        market(heston_v0=0.0)
    assert market(heston_v0=1e-25)._heston_v == 1e-18
