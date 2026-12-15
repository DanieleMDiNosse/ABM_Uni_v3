"""Exact A08/A09 long gates and aggregation identity; no research simulations."""
import copy
import importlib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def long_design(label):
    name = 'lp_composition' if label == 'A08' else 'impact'
    c = yaml.safe_load((ROOT / f'configs/experiments/jedc_{label}_{name}_pilot_v1.yml').read_text())
    return c | dict(scope='long_13000_3000_v1', blocks=13000, start_block=3000, workers=10,
                    seeds=[1501, 1502, 1503] if label == 'A08' else [1601, 1602, 1603])


def api(label):
    return importlib.import_module('scripts.analysis.' + ('lp_composition' if label == 'A08' else 'impact_ablation'))


@pytest.mark.parametrize('label,expected', [('A08', 30), ('A09', 12)])
def test_exact_long_matrix_parameters_and_readonly_preflight(label, expected, tmp_path):
    module = api(label)
    c = long_design(label)
    jobs = module.plan(c)
    assert len(jobs) == len({tuple(sorted(j.items())) for j in jobs}) == expected
    assert {j['seed'] for j in jobs} == set(c['seeds'])
    frozen, base, _, _ = module.inputs(c)
    for job in jobs:
        p = module.parameters(c, base, frozen, job)
        assert (p['T'], p['skip_step']) == (13000, 3000)
        assert p['seed'] == job['seed']
        assert p['p_jit'] == 0 and p['N_jit'] == 0 and p['noise_fee_kappa'] == 0
        assert p['smart_trades_per_second'] == p['noise_trades_per_second'] == .16
        if job['policy'] == 'matched_toxicity':
            assert p['f0'] == p['f_min'] == p['f_max'] == .0005572202735677404
    out = tmp_path / 'absent'
    pre = module.preflight(c, out)
    assert pre['runs'] == expected and pre['jobs'] == jobs
    assert not list(tmp_path.iterdir())
    path = f'configs/experiments/jedc_{label}_{"lp_composition" if label == "A08" else "impact"}_long_v1.yml'
    assert path in pre['source_hashes']
    assert yaml.safe_load((ROOT / path).read_text()) == c


@pytest.mark.parametrize('label', ['A08', 'A09'])
@pytest.mark.parametrize('change', [dict(blocks=12999), dict(start_block=2999), dict(workers=2),
    dict(workers=True), dict(seeds=[1501, 1501, 1503]), dict(seeds=[1601, 1602]),
    dict(policies=['static_100bps'])])
def test_long_scope_rejects_noncanonical_design(label, change):
    with pytest.raises(ValueError):
        api(label).plan(long_design(label) | change)


@pytest.mark.parametrize('label', ['A08', 'A09'])
def test_declared_long_config_does_not_hide_foreign_seed_overlap(label, tmp_path):
    module = api(label)
    prior = tmp_path / 'configs/foreign.yml'
    prior.parent.mkdir()
    prior.write_text(yaml.safe_dump({'seeds': long_design(label)['seeds']}))
    with pytest.raises(ValueError, match='seed'):
        module.check_fresh_seeds(long_design(label)['seeds'], tmp_path)


def test_impact_price_export_uses_effective_design_seeds(monkeypatch):
    """Aggregation-only fixture of already-read rows, not a mock simulator run."""
    module = api('A09')
    canonical = long_design('A09')
    jobs = [dict(model='Model1', passive_share=.5, impact_scale=q, policy=p, seed=s)
            for q in module.SCALES for p in module.POLICIES for s in canonical['seeds']]
    c = canonical | dict(blocks=2, workers=1)
    monkeypatch.setattr(module, 'plan', lambda _: copy.deepcopy(jobs))

    def already_read(args):
        job = args[5]
        row = job | dict(cohort='ordinary', estimator='analysis_window',
                         **{m: float(job['seed']) + job['impact_scale'] for m in module.METRICS})
        prices = [float(job['seed']) + job['impact_scale']] * c['blocks']
        return [row], [], {'domains': {}}, {}, {'DEX_price': prices, 'CEX_price': prices}

    monkeypatch.setattr(module, '_job', already_read)
    tables, result = module._collect(Path('.'), c, None, None, None, {}, False)
    price_rows = dict(tables)['price_differences.csv']
    assert {r['seed'] for r in price_rows} == set(c['seeds'])
    assert len(price_rows) == len(module.POLICIES) * len(c['seeds']) * c['blocks']
    assert all(r['DEX_price_off_minus_on'] == -1 for r in price_rows)
    assert result['runs'] == 12
