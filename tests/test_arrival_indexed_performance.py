"""Indexed A06 observability must preserve original counts without history rescans."""
import importlib
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

from core.utils import load_simulation_parameters
from scripts.analysis import audit_arrivals as legacy
from scripts.analysis import demand_mix as d
from scripts.run import simulate

ROOT = Path(__file__).resolve().parents[1]


def test_indexed_observer_module_exists():
    assert importlib.util.find_spec('scripts.analysis.arrival_observer_indexed') is not None


def settings(path, protocol='indexed_v1', **overrides):
    _, p = load_simulation_parameters(ROOT/'configs/scenarios/jedc_revision_A02_rng_pilot.yml', simulate)
    p.update(T=6, block_time=5, cex_sigma_mode='static', cex_heston_substeps=1,
             rng_protocol=protocol, rng_trace=False, light_mode=True, results_root=str(path),
             p_jit=0., N_LP=4, tau_seconds=1., binom_n=0)
    p.update(overrides)
    return p


@pytest.mark.parametrize('protocol', ['legacy', 'indexed_v1'])
@pytest.mark.parametrize('stage', ['normal', 'prequeue', 'postqueue'])
def test_indexed_observer_exact_original_funnel_and_rng(tmp_path, protocol, stage):
    fast = importlib.import_module('scripts.analysis.arrival_observer_indexed')
    extra = {} if stage == 'normal' else dict(smart_trades_per_second=5., noise_trades_per_second=5.,
                                             slippage_tolerance=0., theta_T=0., cex_sigma=0.)
    if stage == 'prequeue':
        extra['trader_mean'] = -1000.
    params = settings(tmp_path/'same', protocol, **extra)
    old_native, old_draws, old_blocks = legacy.observe_simulation(params)
    old_receipt = None
    if protocol == 'indexed_v1':
        old_receipt = json.loads(Path(old_native['rng_protocol']['receipt_path']).read_text())
        old_receipt.pop('receipt_path')
    old_np, old_py = np.random.get_state(), random.getstate()
    native, draws, blocks = fast.observe_simulation(params)
    if protocol == 'indexed_v1':
        receipt = json.loads(Path(native['rng_protocol']['receipt_path']).read_text())
        receipt.pop('receipt_path')
        assert receipt == old_receipt
    assert draws == old_draws and blocks == old_blocks
    for key in old_native:
        if key != 'rng_protocol':
            np.testing.assert_equal(native[key], old_native[key], err_msg=key)

    np.testing.assert_equal(old_np, np.random.get_state())
    assert old_py == random.getstate() and sys.getprofile() is None
    assert sum(r['smart_arrivals']+r['noise_arrivals'] for r in blocks) > 0


def test_observer_does_not_iterate_entire_draw_log_at_each_block(tmp_path, monkeypatch):
    fast = importlib.import_module('scripts.analysis.arrival_observer_indexed')
    visits = []
    original = fast._DrawLog
    class CountingLog(original):
        def __iter__(self):
            for row in super().__iter__():
                visits.append(1)
                yield row
    monkeypatch.setattr(fast, '_DrawLog', CountingLog)
    _, draws, blocks = fast.observe_simulation(settings(tmp_path))
    assert len(draws) > 0 and len(blocks) == 6
    assert len(visits) == 0


def test_funnel_validator_reads_draw_block_only_once():
    # Standalone semantic fixture for scanner complexity, no simulated economics.
    reads = []
    class Counted(dict):
        def __getitem__(self, key):
            if key == 'block':
                reads.append(1)
            return super().__getitem__(key)
    n = 50
    draws = [Counted(domain=role+'_arrivals', block=block, second=block,
                     mean=.16, value=1) for role in ['smart','noise'] for block in range(n)]
    rows = [dict(block=block, **{role+'_'+key: value
            for role in ['smart','noise'] for key,value in [('arrivals',1),('queued',1),('cex_exec',0),
            ('dex_exec',1),('prequeue_noop',0),('postqueue_noop',0),('slippage_reject',0)]}) for block in range(n)]
    native = dict(smart_router_dex_exec_count=[1]*n, smart_router_cex_exec_count=[0]*n,
                  total_smart_router_swaps=n, total_noise_trader_swaps=n)
    d.check_funnel(rows, draws, native, dict(T=n, block_time=1,
                   smart_trades_per_second=.16, noise_trades_per_second=.16))
    assert len(reads) <= 2*len(draws)


def test_indexed_observer_restores_profile_on_error(tmp_path):
    from core.randomness import IndexedRandomness

    fast = importlib.import_module('scripts.analysis.arrival_observer_indexed')
    poisson = np.random.poisson
    indexed_draw = IndexedRandomness.draw
    with pytest.raises(ValueError):
        fast.observe_simulation(settings(tmp_path, fee_mode='invalid'))
    assert sys.getprofile() is None and np.random.poisson is poisson
    assert IndexedRandomness.draw is indexed_draw


@pytest.mark.parametrize('protocol', ['legacy', 'indexed_v1'])
def test_nonzero_lp_draws_and_capped_burn_match_original(tmp_path, protocol):
    fast = importlib.import_module('scripts.analysis.arrival_observer_indexed')
    p = settings(tmp_path, protocol, T=2, passive_lp_share=1., passive_burns_per_second=100.,
                 passive_mints_per_second=0., narrow_mints_per_second=0.)
    _, old_draws, old_blocks = legacy.observe_simulation(p)
    _, draws, blocks = fast.observe_simulation(p)
    assert draws == old_draws and blocks == old_blocks
    burn = next(r for r in draws if r['domain'] == 'lp_burn_count')
    assert burn['value'] > blocks[0]['passive_burn_slots'] > 0
    assert blocks[0]['passive_burn_queued'] == blocks[0]['passive_burn_slots']


def test_A06_publication_uses_scoped_verifier_and_restores_it(tmp_path, monkeypatch):
    from core import accounting

    original = accounting.verify_accounting
    calls = []
    def checked(data):
        calls.append(data['completed_blocks'])
        return original(data)
    monkeypatch.setattr(d, 'verify_accounting', checked)
    p = settings(tmp_path, T=2, light_mode=False, accounting_trace=True, record_keys=d.NATIVE)
    d.observe(p)
    assert calls == [2]
    assert accounting.verify_accounting is original
    with pytest.raises(ValueError):
        d.observe(p | dict(fee_mode='invalid'))
    assert accounting.verify_accounting is original and sys.getprofile() is None
