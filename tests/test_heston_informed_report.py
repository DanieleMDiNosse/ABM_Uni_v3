"""Candidate export/numerical smoke checks, separate from empirical completion."""
import numpy as np
import pytest

try:
    from scripts.analysis import report_heston_informed as report
except ImportError:
    report = None


def module():
    assert report is not None, 'Heston report producer not implemented'
    return report


def test_candidate_yaml_preserves_physical_units_and_constraint():
    producer = module()
    fit = {'theta': 5e-9, 'kappa': 0.001, 'sigma_v': np.sqrt(2 * 0.001 * 5e-9 / 1.1),
           'feller_ratio': 1.1, 'persistence_at_search_boundary': False}
    candidate = producer.build_candidate(fit)
    p = candidate['simulate']
    assert p['cex_heston_theta'] == 5e-9
    assert 2 * p['cex_heston_kappa'] * p['cex_heston_theta'] / p['cex_heston_sigma_v'] ** 2 >= 1.0
    assert p['cex_heston_v0'] == p['cex_heston_theta']
    assert p['cex_sigma'] ** 2 == pytest.approx(p['cex_heston_theta'])
    assert p['cex_heston_rho'] == 0.0
    assert 'assumed' in candidate['parameter_status']['rho']


def test_candidate_refuses_violating_parameters():
    producer = module()
    with pytest.raises(ValueError, match='Feller'):
        producer.build_candidate({'theta': 5e-9, 'kappa': 0.001, 'sigma_v': 0.001,
                                  'feller_ratio': 1.1, 'persistence_at_search_boundary': False})


def test_numerical_check_exercises_native_kernel_without_model_mutation():
    producer = module()
    fit = {'theta': 5e-9, 'kappa': 0.001, 'sigma_v': np.sqrt(2 * 0.001 * 5e-9 / 1.1)}
    result = producer.numerical_check(fit, horizon=1., dt=1., paths=4096, seed=7)
    assert result['negative_variance_states'] == 0
    assert result['finite']
    assert abs(result['variance_mean_over_theta'] - 1) < 0.01
    assert result['passed']
