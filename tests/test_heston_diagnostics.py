"""Diagnostic APIs: exact CIR marginal is not an exact joint Heston price scheme."""

import copy
import json
import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from core.utils import ReferenceMarket
from scripts.analysis import diagnose_heston as diag

PARAMS = dict(kappa=1.0, theta=1e-8, eta=0.001, rho=-0.5, v0=2.25e-8, mu=0.0)


def config():
    return {'schema_version': 1, 'source_scenario': 'configs/scenarios/section4_microstructure_model0_static.yml',
            'seeds': [101, 102], 'paths_per_seed': 16, 'horizon_seconds': 8,
            'burn_seconds': 2, 'dts_seconds': [1.0, 0.25], 'near_zero_theta_fraction': 0.01,
            'acf_lags_seconds': [1, 2], 'methods': ['projected_euler', 'exact_cir_variance', 'gbm_theta']}


def test_projected_moments_match_gaussian_integral_not_cir_mean():
    p = PARAMS
    result = diag.projected_moments(p['theta'], 1.0, p)
    a = p['theta']
    b = p['eta'] * math.sqrt(p['theta'])
    # Integrate dimensionless quantities to avoid quad's absolute tolerance on tiny v.
    mean = quad(lambda z: max(0, (a + b * z) / a) * norm.pdf(z), -10, 10, points=[-a/b])[0] * a
    assert result['mean'] == pytest.approx(mean, rel=1e-10)
    assert result['probability_negative'] == pytest.approx(norm.cdf(-a/b), rel=1e-14)
    assert result['mean'] > 4 * p['theta']


def test_cir_moments_match_deterministic_and_long_horizon_limits():
    p = PARAMS | {'eta': 0.0}
    result = diag.cir_moments(p['v0'], 0.5, p)
    assert result['mean'] == pytest.approx(p['theta'] + (p['v0'] - p['theta']) * math.exp(-0.5))
    assert result['variance'] == 0.0
    states = np.array([0.0, p['v0']])
    np.testing.assert_allclose(diag.exact_cir_step(states, 0.5, p, np.random.default_rng(3)),
                               p['theta'] + (states - p['theta']) * math.exp(-0.5), rtol=1e-14, atol=0)
    projected = diag.projected_moments(0.0, 0.5, p)
    assert projected == {'mean': p['kappa'] * p['theta'] * 0.5,
                         'variance': 0.0, 'probability_negative': 0.0}
    result = diag.cir_moments(PARAMS['v0'], 1000, PARAMS)
    assert result['mean'] == PARAMS['theta']
    assert result['variance'] == pytest.approx(PARAMS['theta'] * PARAMS['eta']**2 / 2)


def test_source_parameters_do_not_replace_explicit_zero_v0_or_accept_boolean():
    source = {'cex_sigma_mode': 'heston', 'cex_mu': 0.0, 'cex_sigma': 0.1,
              'cex_heston_kappa': 1.0, 'cex_heston_theta': 1e-8, 'cex_heston_sigma_v': 0.001,
              'cex_heston_rho': -0.5, 'cex_heston_v0': 0.0}
    p = diag.parameters_from_scenario(source)
    assert p['v0'] == 0.0
    with pytest.raises(ValueError):
        diag.validate_design(config(), p)
    source['cex_heston_v0'] = None
    assert diag.parameters_from_scenario(source)['v0'] == pytest.approx(0.01)
    source['cex_heston_theta'] = True
    with pytest.raises(ValueError):
        diag.parameters_from_scenario(source)


def test_exact_cir_sampling_matches_conditional_moments():
    p = dict(kappa=2.0, theta=0.04, eta=0.3, rho=-0.5, v0=0.05, mu=0.0)
    theoretical = diag.cir_moments(p['v0'], 0.5, p)
    values = diag.exact_cir_step(np.full(200_000, p['v0']), 0.5, p, np.random.default_rng(37))
    assert np.min(values) >= 0.0
    # Six Monte Carlo SE for mean; 4% for variance with this fixed sample budget.
    assert abs(values.mean() - theoretical['mean']) < 6 * math.sqrt(theoretical['variance'] / len(values))
    assert values.var() == pytest.approx(theoretical['variance'], rel=0.04)


def test_diagnostic_kernel_matches_real_legacy_path(monkeypatch):
    p = PARAMS
    ref = ReferenceMarket(m=2000, mu=p['mu'], sigma=math.sqrt(p['v0']), kappa=0,
                          sigma_mode='heston', heston_kappa=p['kappa'], heston_theta=p['theta'],
                          heston_sigma_v=p['eta'], heston_rho=p['rho'], heston_v0=p['v0'])
    variance = p['v0']
    log_price = math.log(ref.m)
    for z1, z2 in np.random.default_rng(11).standard_normal((40, 2)):
        seq = iter([z1, z2])
        monkeypatch.setattr(np.random, 'normal', lambda: next(seq))
        ref.diffuse_only()
        variance, ret, _ = diag.projected_step(variance, 1.0, p, z1, z2)
        log_price += ret
        assert variance == pytest.approx(ref._heston_v, rel=1e-14, abs=0)
        assert math.exp(log_price) == pytest.approx(ref.m, rel=1e-13)


def test_autocorrelation_undefined_for_constant_series():
    assert diag.acf(np.zeros((3, 8)), 1).tolist() == [None, None, None]


def test_shared_plot_legend_retains_method_colors_when_cir_has_no_price(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    figures = []
    monkeypatch.setattr(Figure, 'savefig', lambda self, *args, **kwargs: figures.append(self))
    summary, curves, distributions = [], [], []
    for method in diag.METHODS:
        base = {'method': method, 'dt_seconds': 1.0}
        summary.append(base | {'metric': 'mean_variance', 'mean': 1e-8, 'mc_se': 1e-10})
        if method != 'exact_cir_variance':
            summary.append(base | {'metric': 'acf_squared_returns_lag_1s', 'mean': 0.1})
        curves.append(base | {'second': 1, 'mean_variance': 1e-8})
        distributions.append(base | {'variance_threshold': 1e-8, 'cdf': 0.5})
    diag._plots(tmp_path, summary, curves, distributions, PARAMS)
    seen = {}
    for ax in figures[0].axes:
        for line in ax.lines:
            label = line.get_label()
            if 'dt=' in label:
                if label in seen:
                    assert line.get_color() == seen[label], label
                seen[label] = line.get_color()


@pytest.mark.parametrize('field,value', [('paths_per_seed', True), ('paths_per_seed', 0),
                                        ('horizon_seconds', float('inf')), ('burn_seconds', 8),
                                        ('dts_seconds', [0.3]), ('dts_seconds', [1, 1]),
                                        ('seeds', [1, 1]), ('seeds', [False]),
                                        ('near_zero_theta_fraction', 0), ('methods', ['invented'])])
def test_invalid_design_fails_before_creating_outputs(tmp_path, field, value):
    c = config()
    c[field] = value
    out = tmp_path / 'invalid'
    with pytest.raises(ValueError):
        diag.run_diagnostic(c, PARAMS, out)
    assert not out.exists()


def test_real_small_diagnostic_reproducible_and_rng_isolated(tmp_path):
    c = config()
    rng_before = copy.deepcopy(np.random.get_state())
    first = diag.run_diagnostic(c, PARAMS, tmp_path / 'first')
    second = diag.run_diagnostic(c, PARAMS, tmp_path / 'second')
    assert first['numeric_sha256'] == second['numeric_sha256']
    np.testing.assert_array_equal(rng_before[1], np.random.get_state()[1])
    assert rng_before[0] == np.random.get_state()[0]
    assert rng_before[2:] == np.random.get_state()[2:]
    assert (tmp_path / 'first/summary.csv').is_file()
    assert (tmp_path / 'first/per_path.csv').is_file()
    manifest = json.loads((tmp_path / 'first/manifest.json').read_text())
    assert manifest['exact_cir_scope'] == 'variance_marginal_only_no_price'
    assert manifest['design']['horizon_seconds'] == 8
    assert first['path_rows'] == 128  # 2 Euler dt + exact CIR + GBM, 2 seeds x 16 paths.
    with pytest.raises(FileExistsError):
        diag.run_diagnostic(c, PARAMS, tmp_path / 'first')


def test_qem_diagnostic_uses_the_shared_kernel_and_records_source(tmp_path):
    c = config()
    c['methods'] = ['qe_m', 'exact_cir_variance']
    result = diag.run_diagnostic(c, PARAMS, tmp_path / 'qe')
    assert result['path_rows'] == 96
    assert 'core/heston.py' in result['source_hashes']


def test_heston_characteristic_function_normalization_conjugacy_and_deterministic_limit():
    u = np.array([0., 1., 10., 100.])
    phi = diag.heston_log_return_cf(u, 1.0, PARAMS)
    assert phi[0] == 1.0
    np.testing.assert_allclose(diag.heston_log_return_cf(-u, 1.0, PARAMS), np.conjugate(phi), atol=1e-14)
    p = PARAMS | {'eta': 0.0, 'mu': 0.01}
    integrated = p['theta'] + (p['v0']-p['theta'])*(-math.expm1(-p['kappa']))/p['kappa']
    expected = np.exp(1j*u*(p['mu']-integrated/2)-u*u*integrated/2)
    np.testing.assert_allclose(diag.heston_log_return_cf(u, 1.0, p), expected, rtol=1e-14)


@pytest.mark.parametrize('rho', [-0.5, 0.7])
@pytest.mark.parametrize('regime', ['a01b', 'tiny_eta'])
def test_continuous_heston_cf_matches_independently_integrated_riccati(rho, regime):
    from scipy.integrate import solve_ivp

    p = PARAMS | {'rho': rho, 'mu': 0.00003}
    if regime == 'tiny_eta':
        p = dict(kappa=2., theta=.04, eta=1e-9, rho=rho, v0=.05, mu=.01)
    for u in np.array([0.25, 1.0, 4.0])/math.sqrt(p['theta']):
        def rhs(_t, y):
            c, d = y
            return [1j*u*p['mu'] + p['kappa']*p['theta']*d,
                    0.5*p['eta']**2*d*d + (1j*u*p['rho']*p['eta']-p['kappa'])*d
                    - 0.5*(u*u+1j*u)]

        solution = solve_ivp(rhs, (0, 1), np.zeros(2, dtype=complex), rtol=1e-11, atol=1e-12)
        assert solution.success
        c, d = solution.y[:, -1]
        expected = np.exp(c+d*p['v0'])
        assert diag.heston_log_return_cf(u, 1.0, p) == pytest.approx(expected, rel=1e-9, abs=1e-10)


def test_joint_validation_retains_terminal_paths_and_reference_gates(tmp_path):
    c = config()
    c['joint_validation'] = {'horizon_seconds': 1, 'seeds': [901, 902], 'paths_per_seed': 32,
                             'scaled_frequencies': [0.5, 1.0]}
    result = diag.run_joint_validation(c, PARAMS, tmp_path / 'joint')
    assert result['path_rows'] == 128
    assert result['scope'] == 'qe_m_joint_validation_against_continuous_heston_and_cir'
    data = np.load(tmp_path / 'joint/terminal_substeps_4.npz')
    assert len(data['log_return']) == 64
    assert np.isfinite(data['log_return']).all()
    assert np.unique(np.column_stack([data['seed'], data['path']]), axis=0).shape[0] == 64
    with pytest.raises(FileExistsError):
        diag.run_joint_validation(c, PARAMS, tmp_path / 'joint')
