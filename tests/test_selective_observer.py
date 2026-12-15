"""Selective observer: fewer callbacks, exact A06 science and rollback."""
import importlib
import importlib.util
import json
import random
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from core import accounting
from core.accounting_indexed import verify_accounting
from core.randomness import IndexedRandomness
from core.utils import load_simulation_parameters
from scripts.analysis import demand_mix as d
from scripts.run import simulate

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/'abm_results/scenarios/jedc_revision_A06_demand_mix/selective_observer_v1/before'


def test_selective_module_exists():
    assert importlib.util.find_spec('scripts.analysis.arrival_observer_selective') is not None


def module():
    return importlib.import_module('scripts.analysis.arrival_observer_selective')


def old_driver():
    spec = importlib.util.spec_from_file_location('a06_profile_reference', ARCHIVE/'scripts/analysis/demand_mix.py')
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def params(tmp_path, protocol='indexed_v1', **extra):
    _, p = load_simulation_parameters(ROOT/'configs/scenarios/jedc_revision_A04_accounting_pilot.yml', simulate)
    p.update(T=4, cex_heston_substeps=4, N_LP=6, p_jit=0., rng_protocol=protocol,
             rng_trace=False, results_root=str(tmp_path), light_mode=False,
             accounting_trace=True, record_keys=d.NATIVE, tau_seconds=1.)
    p.update(extra)
    return p


def receipt(native):
    if native['rng_protocol']['protocol'] != 'indexed_v1':
        return None
    data = json.loads(Path(native['rng_protocol']['receipt_path']).read_text())
    data.pop('receipt_path')
    return data


@pytest.mark.parametrize('protocol', ['legacy', 'indexed_v1'])
@pytest.mark.parametrize('stage', ['normal', 'prequeue', 'postqueue', 'lp_burn'])
def test_exact_profile_reference(tmp_path, protocol, stage):
    fast = module()
    extra = {}
    if stage in ['prequeue','postqueue']:
        extra = dict(T=2, smart_trades_per_second=5., noise_trades_per_second=5.,
                     slippage_tolerance=0., theta_T=0., cex_sigma_mode='static', cex_sigma=0.)
        if stage == 'prequeue':
            extra['trader_mean'] = -1000.
    elif stage == 'lp_burn':
        extra = dict(T=2, passive_lp_share=1., passive_burns_per_second=100.,
                     passive_mints_per_second=0., narrow_mints_per_second=0.)
    p = params(tmp_path, protocol, **extra)
    old_native, old_draws, old_funnel = old_driver().observe(p)
    old_ledger = json.loads(Path(old_native['accounting']['path']).read_text())
    old_receipt = receipt(old_native)
    numpy_state, python_state = np.random.get_state(), random.getstate()
    with patch.object(accounting, 'verify_accounting', verify_accounting):
        native, draws, funnel = fast.observe_simulation(p, include_slippage=True)
    assert old_draws == draws and old_funnel == funnel
    for key in d.NATIVE:
        np.testing.assert_equal(native[key], old_native[key], err_msg=key)
    assert json.loads(Path(native['accounting']['path']).read_text()) == old_ledger
    assert receipt(native) == old_receipt
    np.testing.assert_equal(np.random.get_state(), numpy_state)
    assert random.getstate() == python_state
    assert sys.getprofile() is None and sys.gettrace() is None
    assert sum(r['smart_arrivals']+r['noise_arrivals'] for r in funnel) > 0
    if stage in ['prequeue', 'postqueue']:
        assert sum(r['smart_'+stage+'_noop'] for r in funnel) > 0
        if stage == 'postqueue':
            assert sum(r['smart_slippage_reject'] for r in funnel) > 0
    if stage == 'lp_burn':
        assert funnel[0]['passive_burn_queued'] == funnel[0]['passive_burn_slots'] > 0


def test_target_trace_ignores_lines_c_calls_and_unrelated_returns():
    fast = module()
    events = []
    def unrelated():
        return len([1,2,3])
    def selected():
        value = unrelated()
        return value+1
    def unused():
        return None
    tracer = fast._SelectiveTrace((selected.__code__, unused.__code__),
                                  lambda frame,event,arg: events.append((frame.f_code,event)))
    before = sys.gettrace()
    try:
        sys.settrace(tracer.dispatch)
        assert selected() == 4
    finally:
        sys.settrace(before)
    assert events == [(selected.__code__,'call'),(selected.__code__,'return')]


def test_selective_observer_never_installs_global_profiler(tmp_path, monkeypatch):
    fast = module()
    def forbidden(_callback):
        pytest.fail('Global profiler must not be installed by selective observer')
    monkeypatch.setattr(sys, 'setprofile', forbidden)
    _, draws, blocks = fast.observe_simulation(params(tmp_path), include_slippage=True)
    assert len(draws) > 0 and len(blocks) == 4


def test_A06_installs_one_selective_trace(tmp_path, monkeypatch):
    installed = []
    original = sys.settrace
    def recording(callback):
        if callback is not None:
            installed.append(callback)
        original(callback)
    monkeypatch.setattr(sys, 'settrace', recording)
    _, draws, blocks = d.observe(params(tmp_path))
    assert draws and blocks
    assert len(installed) == 1
    assert sys.gettrace() is None and sys.getprofile() is None


@pytest.mark.parametrize('hook', ['trace', 'profile'])
def test_existing_instrumentation_not_overwritten(tmp_path, hook):
    fast = module()
    before = (sys.gettrace(), sys.getprofile(), np.random.poisson, IndexedRandomness.draw)
    def callback(*_):
        return None
    setter = getattr(sys,'set'+hook)
    getter = getattr(sys,'get'+hook)
    setter(callback)
    try:
        with pytest.raises(RuntimeError, match='unprofiled|untraced'):
            fast.observe_simulation(params(tmp_path))
        assert getter() is callback
        assert np.random.poisson is before[2] and IndexedRandomness.draw is before[3]
    finally:
        setter(before[0 if hook=='trace' else 1])


@pytest.mark.parametrize('failure', ['validation', 'in_loop', 'callback'])
def test_all_hooks_restored_after_exception(tmp_path, monkeypatch, failure):
    fast = module()
    before = (sys.gettrace(), sys.getprofile(), np.random.poisson, IndexedRandomness.draw)
    if failure == 'in_loop':
        original = IndexedRandomness.draw
        def broken(self, domain, *args, **kwargs):
            if domain == 'smart_arrivals':
                raise RuntimeError('deliberate in-loop failure')
            return original(self,domain,*args,**kwargs)
        monkeypatch.setattr(IndexedRandomness, 'draw', broken)
        before = before[:3]+(broken,)
    elif failure == 'callback':
        def broken_callback(self, frame, event, arg):
            raise RuntimeError('deliberate callback failure')
        monkeypatch.setattr(fast._SelectiveTrace, 'finish', broken_callback)
    p = params(tmp_path, **({'fee_mode':'invalid'} if failure=='validation' else {}))
    with pytest.raises((ValueError, RuntimeError)):
        fast.observe_simulation(p)
    assert (sys.gettrace(), sys.getprofile(), np.random.poisson, IndexedRandomness.draw) == before


def test_target_code_drift_fails_before_simulation():
    fast = module()
    def wrong():
        return None
    with pytest.raises(ValueError, match='call-site|code|target'):
        fast._target_codes(wrong.__code__)


def test_real_positive_jit_and_both_token_directions(tmp_path):
    fast = module()
    _, p = load_simulation_parameters(ROOT/'configs/scenarios/jedc_revision_A04_accounting_pilot.yml', simulate)
    p.update(T=8, cex_heston_substeps=4, results_root=str(tmp_path), rng_trace=False,
             rng_protocol='indexed_v1', light_mode=False, accounting_trace=True, record_keys=d.NATIVE)
    native, draws, funnel = old_driver().observe(p)
    ledger = json.loads(Path(native['accounting']['path']).read_text())
    original_receipt = receipt(native)
    with patch.object(accounting,'verify_accounting', verify_accounting):
        actual, new_draws, new_funnel = fast.observe_simulation(p, include_slippage=True)
    assert draws == new_draws and funnel == new_funnel
    assert ledger == json.loads(Path(actual['accounting']['path']).read_text())
    assert original_receipt == receipt(actual)
    assert ledger['financing'] and sum(r['cost_y'] for r in ledger['financing']) > 0
    transfers = [r for r in ledger['transfers'] if r['cohort']=='jit']
    assert sum(r['fees0'] for r in transfers)>0 and sum(r['fees1'] for r in transfers)>0
    for key in d.NATIVE:
        np.testing.assert_equal(native[key], actual[key], err_msg=key)
