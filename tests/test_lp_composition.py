"""A08 contracts; scientific integration uses the real tiny simulator."""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/experiments/jedc_A08_lp_composition_pilot_v1.yml'


def api():
    from scripts.analysis import lp_composition
    return lp_composition


def design(smoke=False):
    c = yaml.safe_load(CONFIG.read_text())
    if smoke:
        c.update(scope='technical_smoke', blocks=2, start_block=1, workers=1)
    return c


def test_matrix_and_effective_controls():
    a = api()
    c = design()
    jobs = a.plan(c)
    assert len(jobs) == len({tuple(j.values()) for j in jobs}) == 30
    frozen, base, _, _ = a.inputs(c)
    for job in jobs:
        p = a.parameters(c, base, frozen, job)
        assert p['passive_lp_share'] == job['passive_share']
        assert {'DEX_price', 'CEX_price'} <= set(p['record_keys'])
        assert p['N_LP'] == 100 and p['N_jit'] == 0 and p['p_jit'] == 0
        assert p['noise_fee_kappa'] == 0
        assert p['smart_trades_per_second'] == p['noise_trades_per_second'] == .16
        assert p['initial_total_L'] == base['initial_total_L']
        if job['policy'] == 'matched_toxicity':
            assert p['f0'] == p['f_min'] == p['f_max'] == .0005572202735677404


@pytest.mark.parametrize('change', [dict(workers=3), dict(blocks=201), dict(seeds=[1301]),
    dict(passive_shares=[.2,.4,.6,.8]), dict(policies=['static_100bps']),
    dict(start_block=0), dict(model='Model0'), dict(workers=True)])
def test_reject_unapproved_design(change):
    a = api()
    with pytest.raises(ValueError):
        a.plan(design() | change)


def test_seed_overlap_scan_and_no_write_preflight(tmp_path):
    a = api()
    prior = tmp_path/'configs/experiments'
    prior.mkdir(parents=True)
    (prior/'old.yml').write_text('seeds: [1302]\n')
    with pytest.raises(ValueError, match='seed'):
        a.check_fresh_seeds([1301,1302,1303], tmp_path)
    output = tmp_path/'absent'/'output'
    before = sorted(str(p) for p in tmp_path.rglob('*'))
    result = a.preflight(design(), output)
    assert result['runs'] == 30
    assert before == sorted(str(p) for p in tmp_path.rglob('*'))
    with pytest.raises(FileExistsError):
        a.run(design(True), tmp_path)


def test_guaranteed_rng_domains_only():
    a = api()
    first = dict(effective_exogenous_spec={'passive_lp_share': .2},
                 domains={k: {'draws': 1, 'sha256': 'a'} for k in a.INVARIANT_DOMAINS})
    other = copy.deepcopy(first)
    other['effective_exogenous_spec']['passive_lp_share'] = .8
    other['domains']['initial_lp_role'] = {'draws': 100, 'sha256': 'different'}
    a.check_coupling({1301:[first,other]})
    other['domains']['market']['sha256'] = 'changed'
    with pytest.raises(ValueError, match='market'):
        a.check_coupling({1301:[first,other]})


def test_paired_n3_sd_mcse_and_incomplete_rejection():
    a = api()
    rows = [dict(seed=s, cohort='active', policy=p, passive_share=q,
                 estimator='analysis_window', **{m: float(i)*(2 if p=='toxicity' else 1)
                 for m in a.METRICS})
            for i,s in enumerate([1301,1302,1303],1)
            for p in a.POLICIES for q in a.SHARES]
    summaries, pairs = a.statistics(rows,[1301,1302,1303])
    r = next(r for r in pairs if r['contrast']=='policy' and r['metric']=='H_y')
    assert r['n'] == 3 and r['mean_difference'] == 2 and r['SD_difference'] == 1
    assert r['MCSE_difference'] == pytest.approx(1/(3**.5))
    assert summaries
    with pytest.raises(ValueError, match='seed|matrix'):
        a.statistics(rows[:-1],[1301,1302,1303])


def test_price_recording_is_complete_and_does_not_change_real_path(tmp_path):
    a = api()
    c = design(True)
    frozen, base, _, _ = a.inputs(c)
    params = a.parameters(c, base, frozen, a.plan(c)[0])
    observed = []
    for label, keys in [('without_prices', a.d.NATIVE), ('with_prices', params['record_keys'])]:
        p = params | dict(record_keys=keys, results_root=str(tmp_path/label))
        native, draws, funnel = a.d.observe(p)
        observed.append((native, draws, funnel))
    left, right = observed
    for price in ['DEX_price', 'CEX_price']:
        assert len(right[0][price]) == c['blocks']
        assert all(value > 0 for value in right[0][price])
    for key in a.d.NATIVE:
        assert a.b._json(left[0][key]) == a.b._json(right[0][key])
    assert left[1:] == right[1:]
    for key, path_key in [('accounting', 'path'), ('rng_protocol', 'receipt_path')]:
        artifacts = [json.loads(Path(native[key][path_key]).read_text()) for native in [left[0], right[0]]]
        # Output identity is intentionally different; scientific content is not.
        for artifact in artifacts:
            artifact.pop('receipt_path', None)
        assert artifacts[0] == artifacts[1]


def test_real_smoke_conservation_budget_provenance_and_tamper(tmp_path):
    a = api()
    c = design(True)
    out = tmp_path/'smoke'
    result = a.run(c,out)
    assert result['runs'] == 30 and result['accounting_verified']
    assert a.verify(out,c) == result
    import csv
    rows = list(csv.DictReader((out/'replicas.csv').open()))
    budgets = list(csv.DictReader((out/'initial_conditions.csv').open()))
    assert len(budgets) == 30
    for r in budgets:
        assert float(r['ordinary_capital_y']) == pytest.approx(float(r['seed_capital_y']))
        assert float(r['active_agents']) + float(r['passive_agents']) == 100
        assert float(r['active_agents']) == round((1-float(r['passive_share']))*100)
    for r in rows:
        assert float(r['H_y']) == pytest.approx(float(r['fee_flow_y'])-float(r['lvr_flow_residual_y']),abs=1e-7)
        if float(r['agents']):
            assert float(r['H_y_per_capita']) == pytest.approx(float(r['H_y'])/float(r['agents']))
        else:
            assert r['H_y_per_capita'] == ''
    manifest = json.loads((out/'manifest.json').read_text())
    assert manifest['git_head'] and manifest['source_hashes'] and manifest['historical']['no_refit']
    for native_file in out.glob('runs/*/*/seed*/native.json'):
        native = json.loads(native_file.read_text())
        assert set(native) == set(a.NATIVE)
        for price in ['DEX_price', 'CEX_price']:
            assert len(native[price]) == c['blocks']
    ledger_file = next(out.glob('runs/*/*/seed*/ledger.json'))
    ledger = json.loads(ledger_file.read_text())
    ledger['snapshots'][0]['wealth_y'] += 1
    ledger_file.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match='artifact'):
        a.verify(out,c)


def test_cli_validate_only(tmp_path):
    result = subprocess.run([sys.executable,'-m','scripts.analysis.lp_composition',
        '--config',str(CONFIG),'--output',str(tmp_path/'never-created'),'--validate-only'],
        cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['runs'] == 30
    assert not list(tmp_path.iterdir())
