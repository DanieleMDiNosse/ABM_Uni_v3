"""QE-M semantics and moments, not an empirical Heston calibration."""

import math

import numpy as np
import pytest
from scipy.special import ndtr

from core.heston import qe_m_step
from scripts.analysis.diagnose_heston import cir_moments

P = dict(kappa=1.0, theta=1e-8, eta=0.001, rho=-0.5, mu=0.0)


def qstep(v, dt=1.0, z_price=0.2, z_variance=-0.3, **kw):
    return qe_m_step(v, dt, z_price=z_price, z_variance=z_variance, **(P | kw))


@pytest.mark.parametrize('p,v,dt', [
    (P, 1e-8, 1.0),
    (dict(kappa=2.0, theta=0.04, eta=0.1, rho=-0.4, mu=0.01), 0.04, 0.25)])
def test_qem_matches_reference_algebra_in_both_branches(p, v, dt):
    z_price, z_variance = 0.7, 1.3
    ex = math.exp(-p['kappa'] * dt)
    m = p['theta'] + (v - p['theta']) * ex
    s2 = (v*p['eta']**2*ex/p['kappa']*(1-ex)
          + p['theta']*p['eta']**2/(2*p['kappa'])*(1-ex)**2)
    psi = s2 / m**2
    k1 = dt/2*(p['kappa']*p['rho']/p['eta'] - 0.5) - p['rho']/p['eta']
    k2 = dt/2*(p['kappa']*p['rho']/p['eta'] - 0.5) + p['rho']/p['eta']
    k3 = k4 = dt/2*(1-p['rho']**2)
    a_mgf = k2 + k4/2
    if psi < 1.5:
        b2 = 2/psi - 1 + math.sqrt(2/psi*(2/psi - 1))
        a = m/(1+b2)
        v_next = a*(math.sqrt(b2) + z_variance)**2
        k0 = -a_mgf*b2*a/(1-2*a_mgf*a) + 0.5*math.log(1-2*a_mgf*a) - (k1+k3/2)*v
    else:
        prob = (psi-1)/(psi+1)
        beta = (1-prob)/m
        u = ndtr(z_variance)
        v_next = 0.0 if u <= prob else math.log((1-prob)/(1-u))/beta
        k0 = -math.log(prob + beta*(1-prob)/(beta-a_mgf)) - (k1+k3/2)*v
    expected = p['mu']*dt + k0+k1*v+k2*v_next + math.sqrt(k3*v+k4*v_next)*z_price
    actual_v, actual_r = qe_m_step(v, dt, z_price=z_price, z_variance=z_variance, **p)
    assert actual_v == pytest.approx(v_next, rel=1e-13, abs=0)
    assert actual_r == pytest.approx(expected, rel=1e-11, abs=1e-16)


@pytest.mark.parametrize('p,v,dt', [
    (P, 1e-8, 1.0),
    (dict(kappa=2.0, theta=0.04, eta=0.1, rho=-0.4, mu=0.01), 0.04, 0.25)])
def test_qem_conditional_moments_and_price_martingale(p, v, dt):
    n = 250_000
    z = np.random.default_rng(23).standard_normal((2, n))
    vn, ret = qe_m_step(v, dt, z_price=z[0], z_variance=z[1], **p)
    expected = cir_moments(v, dt, p)
    assert np.min(vn) >= 0
    assert abs(vn.mean() - expected['mean']) < 6 * math.sqrt(expected['variance']/n)
    # The mixture branch has high kurtosis; 5% is a fixed sampling tolerance.
    assert vn.var() == pytest.approx(expected['variance'], rel=0.05)
    growth = np.exp(ret - p['mu'] * dt)
    assert abs(growth.mean()-1) < 6*growth.std(ddof=1)/math.sqrt(n)


@pytest.mark.parametrize('rho', [-1.0, 0.0, 1.0])
def test_qem_deterministic_variance_integrates_price_variance_exactly(rho):
    v, dt, kappa, theta = 0.08, 0.4, 2.0, 0.04
    vn, ret = qstep(v, dt, kappa=kappa, theta=theta, eta=0.0, rho=rho)
    integrated = theta*dt + (v-theta)*(-math.expm1(-kappa*dt))/kappa
    z = rho*(-0.3) + math.sqrt(1-rho*rho)*0.2
    assert vn == pytest.approx(theta+(v-theta)*math.exp(-kappa*dt))
    assert ret == pytest.approx(-0.5*integrated+math.sqrt(integrated)*z, rel=1e-14)


def test_qem_zero_with_zero_theta_is_absorbing_but_price_retains_drift():
    vn, ret = qstep(0.0, theta=0.0, mu=0.01)
    assert vn == 0.0
    assert ret == 0.01


def test_qem_positive_theta_can_leave_zero_and_handles_extreme_gaussians():
    z = np.array([-40., 0., 8., 40.])
    vn, ret = qstep(np.zeros(4), z_variance=z, z_price=z)
    assert np.isfinite(vn).all() and np.isfinite(ret).all()
    assert (vn >= 0).all() and vn[-1] > 0.0


@pytest.mark.parametrize('change', [{'eta': -1.0}, {'rho': 1.01}, {'theta': -1.0},
                                    {'kappa': 0.0}, {'mu': float('nan')}, {'theta': True}])
def test_qem_rejects_invalid_parameters(change):
    with pytest.raises(ValueError):
        qstep(1e-8, **change)


@pytest.mark.parametrize('v,dt,z', [(-1., 1., 0.), (float('nan'), 1., 0.),
                                   (1e-8, 0., 0.), (1e-8, float('inf'), 0.),
                                   (1e-8, 1., float('nan'))])
def test_qem_rejects_invalid_state_step_and_draw(v, dt, z):
    with pytest.raises(ValueError):
        qstep(v, dt, z_variance=z)


def test_qem_invalid_exponential_moment_fails_without_clamping():
    with pytest.raises(ValueError, match='moment'):
        qstep(0.04, 10.0, kappa=2.0, theta=0.04, eta=1.0, rho=1.0)
