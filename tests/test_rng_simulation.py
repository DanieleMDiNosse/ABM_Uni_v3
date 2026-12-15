"""Exercise indexed inputs through the real simulator, not just an RNG helper."""
import json
import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from core.utils import ReferenceMarket
from scripts.run import simulate

ROOT = Path(__file__).resolve().parents[1]


def params(path, **overrides):
    c = yaml.safe_load((ROOT/'configs/scenarios/jedc_revision_A01b_qem_pilot.yml').read_text())['simulate']
    c.update(fee_mode='static', T=6, N_LP=6, passive_lp_share=.5, initial_binom_N=20,
             light_mode=False, verbose=False, results_root=path, tau_seconds=2.,
             cex_heston_substeps=4, p_jit=.5, smart_trades_per_second=.6,
             noise_trades_per_second=.6, narrow_mints_per_second=.4, passive_mints_per_second=.4,
             rng_protocol='indexed_v1', rng_trace=True)
    c.update(overrides)
    return c


def trace(out):
    return [json.loads(line) for line in Path(out['rng_protocol']['trace_path']).read_text().splitlines()]


def test_policy_receives_same_exogenous_inputs_even_when_global_draws_are_inserted(tmp_path, monkeypatch):
    a = simulate(**params(tmp_path/'a', fee_mode='static'))
    original = ReferenceMarket.diffuse_only

    def noisy_market(ref):
        np.random.normal(size=17)
        random.random()
        return original(ref)

    monkeypatch.setattr(ReferenceMarket, 'diffuse_only', noisy_market)
    b = simulate(**params(tmp_path/'b', fee_mode='volatility_cex'))
    common = a['rng_protocol']['shared_exogenous_domains']
    assert len(common) > 8
    for domain in common:
        assert a['rng_protocol']['domains'].get(domain) == b['rng_protocol']['domains'].get(domain), domain
    assert a['fee_series'] != b['fee_series']
    assert a['rng_protocol']['effective_exogenous_spec'] == b['rng_protocol']['effective_exogenous_spec']
    assert len(trace(a)) > 100


def test_indexed_simulator_does_not_use_global_random_generators(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('global RNG used by indexed simulator')

    for name in ['seed', 'normal', 'geometric', 'poisson', 'binomial', 'lognormal', 'randint']:
        monkeypatch.setattr(np.random, name, forbidden)
    for name in ['seed', 'choice', 'sample', 'shuffle', 'random', 'randint']:
        monkeypatch.setattr(random, name, forbidden)
    out = simulate(**params(tmp_path))
    assert out['rng_protocol']['protocol'] == 'indexed_v1'


@pytest.mark.parametrize('settings', [dict(rng_protocol='unknown'), dict(rng_trace=1),
                                     dict(rng_protocol='legacy', rng_trace=True)])
def test_invalid_rng_config_fails_before_output_creation(tmp_path, settings):
    out = tmp_path/'absent'
    with pytest.raises(ValueError, match='rng_'):
        simulate(**params(out, **settings))
    assert not out.exists()


def test_analysis_process_pool_equals_serial_and_preserves_rng_receipts(tmp_path):
    from scripts.analysis.common import _analysis_worker, iter_multi_seed

    base = params(tmp_path/'unused')
    keys = ['CEX_price', 'DEX_price', 'fee_series', 'rng_protocol']
    serial = [_analysis_worker(seed, base_params=base, tmp_root=tmp_path/'serial_tmp',
                               keys=keys, artifact_dir=tmp_path/'serial_artifacts') for seed in [10, 11]]
    parallel = list(iter_multi_seed(base, 2, seed_base=10, max_workers=2, keys=keys,
                                   tmp_root=tmp_path/'parallel_tmp', artifact_dir=tmp_path/'parallel_artifacts'))
    parallel.sort(key=lambda row: row['seed'])
    for a, b in zip(serial, parallel):
        for key in keys:
            if key != 'rng_protocol':
                np.testing.assert_equal(a[key], b[key])
        assert a['rng_protocol']['domains'] == b['rng_protocol']['domains']
        assert Path(b['rng_protocol']['trace_path']).is_file()
        assert json.loads(Path(b['rng_protocol']['receipt_path']).read_text()) == b['rng_protocol']
    assert not (tmp_path/'parallel_tmp').exists()


def test_analysis_indexed_protocol_requires_durable_artifact_destination(tmp_path):
    from scripts.analysis.common import iter_multi_seed

    with pytest.raises(ValueError, match='artifact_dir'):
        list(iter_multi_seed(params(tmp_path/'unused'), 1, tmp_root=tmp_path/'absent'))
    assert not (tmp_path/'absent').exists()


@pytest.mark.parametrize('mode,scheme,substeps', [('static', 'euler_legacy', 1),
                                              ('heston', 'euler_legacy', 1), ('heston', 'qe_m', 4)])
def test_indexed_reference_draws_have_physical_second_and_substep_keys(mode, scheme, substeps):
    from core.randomness import IndexedRandomness

    rng = IndexedRandomness(4, trace=True)
    ref = ReferenceMarket(m=2000, mu=0., sigma=.00015, kappa=0., sigma_mode=mode,
                          heston_scheme=scheme, heston_substeps=substeps, heston_kappa=1.,
                          heston_theta=1e-8, heston_sigma_v=.001, heston_rho=-.5, heston_v0=2.25e-8,
                          random_source=rng)
    for _ in range(3):
        ref.diffuse_only()
    assert [r['key'] for r in rng.records] == [[s, j] for s in range(3) for j in range(substeps)]


def test_repeated_indexed_run_leaves_both_global_states_unchanged(tmp_path):
    np.random.seed(813)
    random.seed(813)
    before_np, before_py = np.random.get_state(), random.getstate()
    a = simulate(**params(tmp_path/'a'))
    b = simulate(**params(tmp_path/'b', rng_trace=False))
    np.testing.assert_equal(a['DEX_price'], b['DEX_price'])
    assert a['rng_protocol']['domains'] == b['rng_protocol']['domains']
    np.testing.assert_equal(np.random.get_state(), before_np)
    assert random.getstate() == before_py


def test_analysis_rejects_artifact_root_that_cleanup_would_delete(tmp_path):
    from scripts.analysis.common import iter_multi_seed

    with pytest.raises(ValueError, match='outside'):
        list(iter_multi_seed(params(tmp_path/'unused'), 1, tmp_root=tmp_path/'absent',
                             artifact_dir=tmp_path/'absent'/'will_be_deleted'))
    assert not (tmp_path/'absent').exists()


def test_repeated_same_block_mints_share_one_position_slot_not_duplicate_identity(tmp_path, monkeypatch):
    from scripts import run

    agents = []
    original = run.LPAgent

    def observed_agent(*args, **kwargs):
        lp = original(*args, **kwargs)
        agents.append(lp)
        return lp

    monkeypatch.setattr(run, 'LPAgent', observed_agent)
    out = simulate(**params(tmp_path, T=1, N_LP=1, passive_lp_share=1., tau_seconds=1.,
                            smart_trades_per_second=0., noise_trades_per_second=0.,
                            passive_mints_per_second=10., narrow_mints_per_second=0.,
                            passive_burns_per_second=0., p_jit=0., mint_mu=-4., mint_sigma=0.))
    strategic = [lp for lp in agents if not lp.is_seed]
    assert len(strategic) == 1
    assert len(strategic[0].positions) == 1
    attempts = [r for r in trace(out) if r['domain'] == 'conditional_wallet_utilization']
    assert len(attempts) > 2
    assert len({json.dumps(r['key']) for r in attempts}) == len(attempts)
    for lp in agents:
        slots = [(pos.lower, pos.upper) for pos in lp.positions]
        assert len(slots) == len(set(slots))


@pytest.mark.parametrize('trace_enabled', [False, True])
@pytest.mark.parametrize('keys', [['CEX_price'], ['rng_protocol']])
def test_selective_output_always_carries_rng_provenance(tmp_path, trace_enabled, keys):
    out = simulate(**params(tmp_path, T=2, rng_trace=trace_enabled, record_keys=keys))
    receipt = out['rng_protocol']
    assert receipt['protocol'] == 'indexed_v1'
    assert json.loads(Path(receipt['receipt_path']).read_text()) == receipt
    assert (receipt['trace_path'] is not None) == trace_enabled
    if trace_enabled:
        assert Path(receipt['trace_path']).is_file()


@pytest.mark.parametrize('trace_enabled', [False, True])
def test_paper_worker_and_pool_preserve_rng_receipts(tmp_path, trace_enabled):
    from scripts.analysis.common import _analysis_worker, iter_multi_seed

    base = params(tmp_path/'unused', T=2, rng_trace=trace_enabled)
    direct = _analysis_worker(10, base_params=base, tmp_root=tmp_path/'direct_tmp', keys=[],
                              mode='paper', artifact_dir=tmp_path/'direct_artifacts')
    pooled, = iter_multi_seed(base, 1, seed_base=10, max_workers=2, keys=[], mode='paper',
                              tmp_root=tmp_path/'pool_tmp', artifact_dir=tmp_path/'pool_artifacts')
    for row in [direct, pooled]:
        assert Path(row['artifact_path']).is_file()
        receipt = row['rng_protocol']
        assert json.loads(Path(receipt['receipt_path']).read_text()) == receipt
        if trace_enabled:
            assert Path(receipt['trace_path']).is_file()
    assert direct['rng_protocol']['domains'] == pooled['rng_protocol']['domains']
    with np.load(direct['artifact_path']) as a, np.load(pooled['artifact_path']) as b:
        assert a.files == b.files
        for key in a.files:
            np.testing.assert_equal(a[key], b[key])


def test_materializing_multiseed_api_forwards_durable_artifact_destination(tmp_path):
    from scripts.analysis.common import run_multi_seed

    rows = run_multi_seed(params(tmp_path/'unused', T=2), 2, seed_base=10, max_workers=2,
                          keys=['CEX_price'], tmp_root=tmp_path/'scratch', artifact_dir=tmp_path/'durable')
    assert [row['seed'] for row in rows] == [10, 11]
    for row in rows:
        assert Path(row['rng_protocol']['trace_path']).is_file()
        assert Path(row['rng_protocol']['receipt_path']).is_file()
    assert not (tmp_path/'scratch').exists()
