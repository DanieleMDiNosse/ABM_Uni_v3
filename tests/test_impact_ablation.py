"""A09: external impact is one intervention, not an arbitrage-only switch."""
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from core.utils import ReferenceMarket
from scripts.run import simulate
from scripts.analysis.benchmark_fees import load_simulation_parameters


def small_params(tmp_path):
    _, p = load_simulation_parameters(Path('configs/scenarios/jedc_jit_atomic_smoke_v1.yml'), simulate)
    return p | dict(T=16, skip_step=2, light_mode=False, record_keys=None,
                    results_root=str(tmp_path), accounting_trace=True)


def test_scale_is_explicit_and_defaults_to_legacy_one():
    assert 'external_impact_scale' in inspect.signature(simulate).parameters
    assert inspect.signature(simulate).parameters['external_impact_scale'].default == 1.0


@pytest.mark.parametrize('scale', [0., 1.])
def test_real_all_impact_channels_and_accounting(tmp_path, monkeypatch, scale):
    p = small_params(tmp_path) | dict(external_impact_scale=scale, f0=.0001)
    calls = []
    original = ReferenceMarket.apply_impact_only
    def observed(self, delta):
        frame = inspect.currentframe().f_back
        before = self.m
        impact = original(self, delta)
        calls.append((frame.f_code.co_name, delta, before, self.m, impact,
                      frame.f_back.f_code.co_name, frame.f_lineno))
        return impact
    monkeypatch.setattr(ReferenceMarket, 'apply_impact_only', observed)
    result = simulate(**p)
    assert result['total_jit_trades_executed'] > 0
    assert {'burn_any', '_execute_cash_budgeted_mint', '_apply_cex_impact_now', '_exec_one'}.issubset({x[0] for x in calls}), calls
    # JIT settlement has its own direct call in _exec_one.
    assert any(x[0] == '_exec_one' for x in calls)
    smart = [x for x in calls if x[0] == '_apply_cex_impact_now' and x[5] == 'maybe_enqueue_smart_router_intent']
    arb = [x for x in calls if x[0] == '_apply_cex_impact_now' and x[5] == '_exec_one']
    assert smart, 'real smart routing must touch CEX'
    assert arb, 'real arbitrage must touch CEX'
    for channel in [smart, arb]:
        assert any(x[1] > 0 for x in channel) and any(x[1] < 0 for x in channel)
        assert all(x[3] == x[2] for x in channel) if scale == 0 else any(x[3] != x[2] for x in channel)
    assert any(x[1] > 0 for x in calls) and any(x[1] < 0 for x in calls)
    assert all(x[3] == x[2] and x[4] == 0 for x in calls) if scale == 0 else any(x[3] != x[2] for x in calls)
    from core.accounting_indexed import verify_accounting
    ledger = json.loads(Path(result['accounting']['path']).read_text())
    verify_accounting(ledger)  # independently measures fee and cohort conservation
    assert len(set(result['CEX_price'])) > 1  # diffusion remains on at zero impact


@pytest.mark.parametrize('value', [-1., float('nan'), float('inf'), True, '0', None])
def test_invalid_scale_rejected_before_output(tmp_path, value):
    out = tmp_path/'not_created'
    with pytest.raises(ValueError, match='external_impact_scale'):
        simulate(**(small_params(out) | dict(external_impact_scale=value)))
    assert not out.exists()


def test_omitted_and_explicit_one_exact_indexed_regression(tmp_path):
    p = small_params(tmp_path/'omitted')
    p.pop('external_impact_scale', None)
    a = simulate(**p)
    b = simulate(**(p | dict(results_root=str(tmp_path/'explicit'), external_impact_scale=1.)))
    for key in a:
        if key not in {'accounting', 'rng_protocol', 'results_dir'}:
            np.testing.assert_equal(a[key], b[key], err_msg=key)
    assert json.loads(Path(a['accounting']['path']).read_text()) == json.loads(Path(b['accounting']['path']).read_text())
