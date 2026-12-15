"""Focused contract tests for the pure, one-second noise-demand kernel."""

import math
import sys

import pytest


def rate(reference_rate, fee, kappa):
    from core.noise_demand import noise_arrival_rate

    return noise_arrival_rate(reference_rate, fee, kappa)


@pytest.mark.parametrize("reference", [0.0, 0.1, 7, sys.float_info.max])
@pytest.mark.parametrize("kappa", [0.0, 0.5, sys.float_info.max])
def test_one_bps_anchor_preserves_reference_exactly(reference, kappa):
    assert rate(reference, 0.0001, kappa) == reference


@pytest.mark.parametrize("fee", [0.0, 0.0001, 0.001, 0.999])
def test_zero_kappa_preserves_reference_exactly(fee):
    reference = sys.float_info.max
    assert rate(reference, fee, 0.0) == reference


@pytest.mark.parametrize("fee", [0.0, 0.00005, 0.0002, 0.001])
def test_fractional_fee_units_follow_analytic_exponential(fee):
    expected = 3.0 * math.exp(-0.2 * (10000.0 * fee - 1.0))
    assert rate(3.0, fee, 0.2) == pytest.approx(expected)


def test_fee_response_decreases_across_anchor():
    assert rate(5.0, 0.0, 0.2) > 5.0 > rate(5.0, 0.001, 0.2)


def test_kappa_decreases_demand_above_anchor():
    assert rate(5.0, 0.001, 0.1) > rate(5.0, 0.001, 0.2)


def test_kappa_increases_demand_below_anchor():
    assert rate(5.0, 0.0, 0.1) < rate(5.0, 0.0, 0.2)


@pytest.mark.parametrize("factor", [2.0, 10.0])
def test_calibrated_kappa_at_ten_bps(factor):
    assert rate(7.0, 0.001, math.log(factor) / 9.0) == pytest.approx(7.0 / factor)


@pytest.mark.parametrize("fee,kappa", [(0.0, 1000.0), (0.999, sys.float_info.max)])
def test_zero_reference_is_exact_zero_without_exponential_overflow(fee, kappa):
    assert rate(0.0, fee, kappa) == 0.0


def test_underflow_is_allowed_without_a_positive_floor():
    assert rate(1.0, 0.001, 1000.0) == 0.0


@pytest.mark.parametrize("name,index", [("reference_rate", 0), ("fee", 1), ("kappa", 2)])
@pytest.mark.parametrize("invalid", [True, False, math.nan, math.inf, -math.inf, "1", None, 1 + 0j])
def test_invalid_numeric_inputs_raise_named_value_error(name, index, invalid):
    args = [1.0, 0.0001, 0.1]
    args[index] = invalid
    with pytest.raises(ValueError, match=name):
        rate(*args)


@pytest.mark.parametrize("args,name", [
    ((-1.0, 0.0001, 0.1), "reference_rate"),
    ((1.0, -0.0001, 0.1), "fee"),
    ((1.0, 1.0, 0.1), "fee"),
    ((1.0, 2.0, 0.1), "fee"),
    ((1.0, 0.0001, -0.1), "kappa"),
    ((0.0, -0.0001, 0.0), "fee"),
    ((0.0, 0.0001, math.inf), "kappa"),
])
def test_domains_are_validated_before_exact_return_paths(args, name):
    with pytest.raises(ValueError, match=name):
        rate(*args)


@pytest.mark.parametrize("args", [
    (1.0, 0.0, 1000.0),
    (sys.float_info.max, 0.0, 1.0),
    (1.0, 0.999, sys.float_info.max),
])
def test_finite_inputs_with_overflow_raise_informative_value_error(args):
    with pytest.raises(ValueError, match="(?i)overflow"):
        rate(*args)
