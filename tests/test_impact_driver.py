"""A09 bounded contracts and real CLI smoke, never the research horizon."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/experiments/jedc_A09_impact_pilot_v1.yml'


def api():
    from scripts.analysis import impact_ablation
    return impact_ablation


def design(smoke=False):
    c = yaml.safe_load(CONFIG.read_text())
    if smoke:
        c.update(scope='technical_smoke', blocks=2, start_block=1, workers=1)
    return c


def test_exact_matrix_controls_and_prices():
    a = api()
    c = design()
    assert len(a.plan(c)) == 12
    frozen, base, _, historical = a.inputs(c)
    assert historical['no_refit']
    for job in a.plan(c):
        p = a.parameters(c, base, frozen, job)
        assert p['external_impact_scale'] == job['impact_scale']
        assert p['passive_lp_share'] == .5
        assert p['N_jit'] == 0 and p['p_jit'] == 0
        assert p['noise_fee_kappa'] == 0
        assert p['smart_trades_per_second'] == p['noise_trades_per_second'] == .16
        assert {'DEX_price','CEX_price'} <= set(p['record_keys'])
        if job['policy'] == 'matched_toxicity':
            assert p['f0'] == p['f_min'] == p['f_max'] == .0005572202735677404


@pytest.mark.parametrize('change', [dict(workers=3),dict(workers=True),dict(blocks=100),
    dict(seeds=[1401]),dict(impact_scales=[0.,1.]),dict(impact_scales=[True,False]),
    dict(model='Model0'),dict(start_block=0),dict(policies=['static_100bps'])])
def test_reject_unapproved(change):
    with pytest.raises(ValueError):
        api().plan(design() | change)


def test_fresh_scan_and_read_only_validation(tmp_path):
    a = api()
    prior = tmp_path/'configs/old.yml'
    prior.parent.mkdir()
    prior.write_text('seeds: [1402]\n')
    with pytest.raises(ValueError, match='seed'):
        a.check_fresh_seeds([1401,1402,1403], tmp_path)
    before = sorted(str(p) for p in tmp_path.rglob('*'))
    pre = a.preflight(design(),tmp_path/'absent')
    assert pre['runs'] == 12 and pre['seed_scan_hashes']
    assert sorted(str(p) for p in tmp_path.rglob('*')) == before
    with pytest.raises(FileExistsError):
        a.run(design(True), tmp_path)


def test_paired_differences_then_n3_sd_mcse():
    a = api()
    rows = [dict(cohort='ordinary',estimator='analysis_window',policy=p,impact_scale=q,seed=s,
                 **{m: float(i)*(2-q) for m in a.METRICS})
            for p in a.POLICIES for q in a.SCALES for i,s in enumerate(a.SEEDS,1)]
    summary, differences, pairs = a.statistics(rows,a.SEEDS)
    r = next(r for r in pairs if r['metric']=='H_y')
    assert r['n'] == 3 and r['mean_difference'] == 2 and r['SD_difference'] == 1
    assert r['MCSE_difference'] == pytest.approx(1/3**.5)
    assert len(differences) == 6 and summary
    with pytest.raises(ValueError, match='matrix'):
        a.statistics(rows[:-1],a.SEEDS)


def test_real_cli_smoke_verify_and_tamper(tmp_path):
    a = api()
    c = design(True)
    config = tmp_path/'smoke.yml'
    config.write_text(yaml.safe_dump(c))
    output = tmp_path/'output'
    cmd = [sys.executable,'-m','scripts.analysis.impact_ablation','--config',str(config),'--output',str(output)]
    pre = subprocess.run(cmd+['--validate-only'],cwd=ROOT,text=True,capture_output=True)
    assert pre.returncode == 0, pre.stderr
    assert not output.exists()
    run = subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True)
    assert run.returncode == 0, run.stdout+run.stderr
    result = a.verify(output,c)
    assert result['runs'] == 12 and result['accounting_verified']
    assert result['paired_n'] == 3
    manifest = json.loads((output/'manifest.json').read_text())
    assert manifest['git_head'] and manifest['source_hashes']
    native = json.loads(next(output.glob('runs/*/*/seed*/native.json')).read_text())
    assert len(native['DEX_price']) == len(native['CEX_price']) == 2
    prices = list(csv.DictReader((output/'price_differences.csv').open()))
    assert len(prices) == 12 and any(float(r['CEX_price_off_minus_on']) != 0 for r in prices)
    assert list(csv.DictReader((output/'per_seed_differences.csv').open()))
    assert len(list(csv.DictReader((output/'initial_conditions.csv').open()))) == 12
    rerun = subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True)
    assert rerun.returncode != 0 and 'FileExistsError' in rerun.stderr
    target = next(output.glob('runs/*/*/seed*/native.json'))
    data = json.loads(target.read_text())
    data['CEX_price'][0] += 1
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='artifact'):
        a.verify(output,c)
