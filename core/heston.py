"""Andersen quadratic-exponential Heston step with martingale correction (QE-M).

Variance is log-price variance per second; dt is seconds. The two supplied
standard normals are independent. No RNG, market impact, or agent clocks live
here. This is an approximate joint scheme, not the exact CIR transition.

Reference: Andersen (2008), DOI 10.21314/JCF.2008.189; compare QuantLib's
HestonProcess::QuadraticExponentialMartingale. gamma1=gamma2=1/2, psi_c=1.5.
The centered log-MGF expression below is algebraically equivalent to its k0
correction, while avoiding cancellation of k1*v against the correction.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import log_ndtr


def validate_heston_discretization(scheme, substeps):
    """Validate the integration choice without silently changing physical clocks."""
    if scheme not in ('euler_legacy', 'qe_m'):
        raise ValueError('heston_scheme must be euler_legacy or qe_m')
    if isinstance(substeps, (bool, np.bool_)) or not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError('heston_substeps must be a positive integer')
    if scheme == 'euler_legacy' and substeps != 1:
        raise ValueError('euler_legacy requires heston_substeps=1 to preserve the historical law')


def validate_qe_parameters(*, kappa, theta, eta, rho, mu):
    """Reject unsupported parameters; no clipping/fallback changes their meaning."""
    for name, value in dict(kappa=kappa, theta=theta, eta=eta, rho=rho, mu=mu).items():
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be a finite real number, not Boolean')
        try:
            valid = math.isfinite(value)
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError(f'{name} must be finite')
    if kappa <= 0 or theta < 0 or eta < 0 or not -1 <= rho <= 1:
        raise ValueError('QE-M requires kappa>0, theta>=0, eta>=0 and rho in [-1,1]')


def qe_m_step(v, dt, *, kappa, theta, eta, rho, mu, z_price, z_variance):
    """Return (next variance, log-price increment), scalar or broadcast arrays.

    Let m and s2 be the exact conditional CIR moments, psi=s2/m². The low-psi
    quadratic branch and high-psi zero/exponential mixture match those moments.
    For A=k2+k4/2, L=log E[exp(A*(V_next-m)) | v], price evolves as

      mu*dt + k2*(V_next-m) - k3*v/2 - k4*m/2 - L
            + sqrt(k3*v+k4*V_next)*z_price.

    Integrating z_price and the QE variance law gives E[exp(return)|v]=exp(mu*dt)
    whenever the required MGF exists. Invalid MGF domains fail explicitly; they
    are NOT silently clamped or changed to Euler. eta=0 uses exact deterministic
    integrated variance and the corresponding Gaussian price law.
    """
    validate_qe_parameters(kappa=kappa, theta=theta, eta=eta, rho=rho, mu=mu)
    if isinstance(dt, (bool, np.bool_)) or not math.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be positive and finite')
    if any(np.asarray(x).dtype.kind == 'b' for x in (v, z_price, z_variance)):
        raise ValueError('State and Gaussian draws must not be Boolean')
    v, zp, zv = np.broadcast_arrays(np.asarray(v, dtype=float), np.asarray(z_price, dtype=float),
                                    np.asarray(z_variance, dtype=float))
    if not all(np.isfinite(x).all() for x in (v, zp, zv)) or np.any(v < 0):
        raise ValueError('Variance must be finite/nonnegative and draws finite')
    ex = math.exp(-kappa * dt)
    one_minus = -math.expm1(-kappa * dt)
    m = v * ex + theta * one_minus
    if eta == 0:
        # Stable integral: v*t1 + theta*(dt-t1). Taylor branch only avoids
        # cancellation in dt-t1; it is not a volatility floor/regularizer.
        x = kappa * dt
        t1 = one_minus / kappa
        remainder = dt * (x/2 - x*x/6 + x**3/24 - x**4/120) if x < 1e-4 else dt-t1
        integrated = v * t1 + theta * remainder
        ret = mu*dt - integrated/2 + np.sqrt(integrated) * (rho*zv + math.sqrt(1-rho*rho)*zp)
        return (float(m), float(ret)) if v.ndim == 0 else (m, ret)

    vn = np.zeros_like(v)
    centered_log_mgf = np.zeros_like(v)
    active = m > 0
    if np.any(~active & (v != 0)):
        raise ValueError('Conditional mean underflow: refine the Heston step')
    k2 = dt/2 * (kappa*rho/eta - 0.5) + rho/eta
    k3 = k4 = dt/2 * (1-rho*rho)
    a_mgf = k2 + k4/2
    if np.any(active):
        ma, va, za = m[active], v[active], zv[active]
        psi = (eta*eta*one_minus/kappa) * ((va*ex + theta*one_minus/2) / ma) / ma
        if not np.isfinite(psi).all() or np.any(psi <= 0):
            raise ValueError('Conditional variance outside supported floating-point domain')
        next_active = np.empty_like(ma)
        log_active = np.empty_like(ma)
        quadratic = psi < 1.5
        if np.any(quadratic):
            ps, mean = psi[quadratic], ma[quadratic]
            # a=m/(1+b²), but without forming b²~1/psi for tiny psi.
            a = mean * ps / (2 + np.sqrt(2 * (2-ps)))
            x = 2*a_mgf*a
            if np.any(x >= 1):
                raise ValueError('QE-M exponential moment does not exist in quadratic branch')
            next_active[quadratic] = (np.sqrt(mean-a) + np.sqrt(a)*za[quadratic])**2
            log_active[quadratic] = -0.5*np.log1p(-x) + a_mgf*(mean*x-a)/(1-x)
        exponential = ~quadratic
        if np.any(exponential):
            mean = ma[exponential]
            weight = 2/(psi[exponential]+1)  # 1-p, kept directly to avoid p rounding to 1.
            beta = weight/mean
            ratio = a_mgf/beta
            if np.any(ratio >= 1):
                raise ValueError('QE-M exponential moment does not exist in exponential branch')
            log_tail = log_ndtr(-za[exponential])
            log_weight = np.log(weight)
            next_active[exponential] = np.maximum(0.0, log_weight-log_tail)/beta
            log_active[exponential] = np.log1p(weight*ratio/(1-ratio)) - a_mgf*mean
        vn[active], centered_log_mgf[active] = next_active, log_active
    ret = (mu*dt + k2*(vn-m) - k3*v/2 - k4*m/2 - centered_log_mgf
           + np.sqrt(k3*v+k4*vn)*zp)
    if not np.isfinite(vn).all() or not np.isfinite(ret).all():
        raise ValueError('Nonfinite QE-M transition: refine step/check parameter scales')
    return (float(vn), float(ret)) if v.ndim == 0 else (vn, ret)
