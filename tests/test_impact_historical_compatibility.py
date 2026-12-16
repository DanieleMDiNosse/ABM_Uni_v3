"""Explicit neutral-parameter migration must not accept arbitrary new semantics."""
import inspect

import pytest

from scripts.analysis import benchmark_fees as b
from scripts.analysis import jit_counterfactuals as j


def test_historical_reader_records_both_neutral_defaults():
    _, base, _, evidence = j.historical_inputs(j.ROOT / j.BASELINE)
    expected = {'noise_fee_kappa': 0.0, 'external_impact_scale': 1.0, 'noise_demand_mode': 'fee_only'}
    assert evidence['parameter_migration'] == expected
    assert {key: base[key] for key in expected} == expected
    assert evidence['historical_producer_equals_current'] is False
    assert evidence['no_refit'] is True


@pytest.mark.parametrize('default', [0.0, True])
def test_historical_reader_rejects_changed_impact_default(monkeypatch, default):
    signature = inspect.signature(b.simulate)
    def unused():
        raise AssertionError('Historical loading must not execute a simulation')
    setattr(unused, '__signature__', signature.replace(parameters=[
        p.replace(default=default) if p.name == 'external_impact_scale' else p
        for p in signature.parameters.values()
    ]))
    monkeypatch.setattr(b, 'simulate', unused)
    with pytest.raises(ValueError, match='explicit migration'):
        j.historical_inputs(j.ROOT / j.BASELINE)


def test_historical_reader_rejects_unknown_optional_parameter(monkeypatch):
    signature = inspect.signature(b.simulate)
    def unused():
        raise AssertionError('Historical loading must not execute a simulation')
    setattr(unused, '__signature__', signature.replace(parameters=[
        *signature.parameters.values(),
        inspect.Parameter('unapproved_intervention', inspect.Parameter.KEYWORD_ONLY, default=1.0),
    ]))
    monkeypatch.setattr(b, 'simulate', unused)
    with pytest.raises(ValueError, match='explicit migration'):
        j.historical_inputs(j.ROOT / j.BASELINE)
