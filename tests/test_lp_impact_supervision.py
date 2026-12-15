"""Synthetic envelope checks only: never run the scientific producers."""
import importlib
import json
import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


def supervisor():
    assert importlib.util.find_spec('scripts.analysis.supervise_lp_impact'), 'missing sequential supervisor'
    return importlib.import_module('scripts.analysis.supervise_lp_impact')


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    m = supervisor()
    monkeypatch.setattr(m, 'ROOT', tmp_path)
    source = tmp_path/'producer.py'
    source.write_text('frozen producer')
    historical = tmp_path/'old.json'
    historical.write_text('{}')
    drivers = []
    for name, count, seeds in [('A08', 30, [1501,1502,1503]), ('A09',12,[1601,1602,1603])]:
        config = dict(scope='long_13000_3000_v1', blocks=13000, start_block=3000, workers=10, seeds=seeds)
        path = tmp_path/m.CONFIGS[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(config))
        jobs = [dict(index=i) for i in range(count)]
        pre = dict(contract=name, runs=count, jobs=jobs, frozen={}, historical=dict(artifact_hashes={'old.json': m.s.sha(historical)}), source_hashes={'producer.py':m.s.sha(source)})
        drivers.append(SimpleNamespace(CONTRACT=name, validate_design=lambda c: None,
            plan=lambda c, jobs=jobs: jobs, preflight=lambda c,o, pre=pre: pre,
            source_hashes=lambda: {'producer.py':m.s.sha(source)},
            _home=lambda root,j: root/'runs'/str(j['index'])))
    monkeypatch.setattr(m, '_drivers', lambda: drivers)
    commands = []
    def command(name, config, output, verify):
        commands.append((name, verify))
        d = drivers[['A08','A09'].index(name)]
        c = yaml.safe_load(config.read_text())
        pre = d.preflight(c, output)
        result = dict(contract=name, scope=c['scope']+'_not_economic_closure', runs=pre['runs'], no_refit=True, accounting_verified=True)
        script = "import json,pathlib,shutil; p=pathlib.Path(%r); result=%r; " % (str(output), result)
        if not verify:
            script += "p.mkdir(parents=True); "
            manifest = pre | dict(design=c)
            script += "(p/'manifest.json').write_text(json.dumps(%r)); (p/'verification.json').write_text(json.dumps(result)); " % manifest
            for directory, hashes in [('source_snapshot',pre['source_hashes']),('historical',pre['historical']['artifact_hashes'])]:
                for rel in hashes:
                    script += "q=p/%r/%r; q.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(%r,q); " % (directory,rel,str(tmp_path/rel))
            for job in pre['jobs']:
                script += "q=p/'runs'/%r; q.mkdir(parents=True); (q/'complete.json').write_text('{}'); " % str(job['index'])
            for table in m.TABLES[name]:
                script += "(p/%r).write_text('value\\n1\\n'); " % table
        script += 'print(json.dumps(result))'
        return [sys.executable,'-c',script]
    monkeypatch.setattr(m, '_command', command)
    monkeypatch.setattr(m.s, 'resources', lambda cwd: dict(mem_available_bytes=10**12,disk_free_bytes=10**12))
    return m, tmp_path, commands, drivers


def test_sequential_verified_snapshots(fixture):
    m, root, commands, _ = fixture
    record = m.run_campaign(root/'execution', sample_seconds=.01)
    assert commands == [('A08',False),('A08',True),('A09',False),('A09',True)]
    assert record['status'] == 'completed_verified_not_economic_reviewed'
    assert record['expected_jobs'] == 42
    assert record['bounds']['compute_seconds'] == {'A08':43200,'A09':28800}
    assert record['bounds']['verify_seconds'] == 21600
    assert record['bounds']['max_rss_bytes'] == 7*1024**3
    assert record['campaigns']['A08']['tables']['replicas.csv']['rows'] == 1
    assert (root/'execution/A09/config_snapshot.yml').exists()
    assert 'supervisor_hashes' in record and 'supervisor_hashes' not in record['campaigns']['A08']['preflight']['source_hashes']


def test_all_preflight_before_any_dispatch(fixture):
    m, root, commands, drivers = fixture
    def fail(c,o):
        raise ValueError('bad second matrix')
    drivers[1].preflight = fail
    with pytest.raises(ValueError, match='bad second matrix'):
        m.run_campaign(root/'execution')
    assert not commands and not (root/'execution').exists()


@pytest.mark.parametrize('existing', ['execution','A08','A09'])
def test_refuse_existing_roots(fixture, existing):
    m, root, commands, _ = fixture
    path = root/'execution' if existing=='execution' else root/m.OUTPUTS[existing]
    path.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        m.run_campaign(root/'execution')
    assert not commands


@pytest.mark.parametrize('target', ['config','producer','historical'])
def test_second_config_drift_blocks_first_launch(fixture, monkeypatch, target):
    m, root, commands, _ = fixture
    original = m._freeze
    def drift(*args):
        original(*args)
        path = {'config':root/m.CONFIGS['A09'], 'producer':root/'producer.py',
                'historical':root/'old.json'}[target]
        path.write_text('changed')
    monkeypatch.setattr(m, '_freeze', drift)
    with pytest.raises(ValueError, match='drift'):
        m.run_campaign(root/'execution')
    assert not commands


def test_resource_floor_prevents_dispatch(fixture, monkeypatch):
    m, root, commands, _ = fixture
    monkeypatch.setattr(m.s,'resources',lambda cwd:dict(mem_available_bytes=1,disk_free_bytes=10**12))
    with pytest.raises(RuntimeError, match='headroom'):
        m.run_campaign(root/'execution')
    assert not commands


@pytest.mark.parametrize('mode', ['deadline','rss','term'])
def test_guard_and_owned_cleanup(fixture, monkeypatch, mode):
    m, root, _, _ = fixture
    def command(*args):
        script = 'import subprocess,sys,time; subprocess.Popen([sys.executable,"-c","import time; time.sleep(30)"]); time.sleep(30)'
        if mode=='term':
            script = 'import os,signal,time; os.kill(%d,signal.SIGTERM); time.sleep(30)' % os.getpid()
        return [sys.executable,'-c',script]
    monkeypatch.setattr(m,'_command',command)
    kwargs = dict(sample_seconds=.01)
    expected = KeyboardInterrupt if mode=='term' else (TimeoutError if mode=='deadline' else MemoryError)
    if mode=='deadline':
        kwargs['compute_seconds'] = {'A08':.03,'A09':.03}
    if mode=='rss':
        kwargs['max_rss_bytes'] = 1
    previous = signal.getsignal(signal.SIGTERM)
    with pytest.raises(expected):
        m.run_campaign(root/'execution', **kwargs)
    assert signal.getsignal(signal.SIGTERM) == previous
    status = json.loads((root/'execution/A08/compute/status.json').read_text())
    assert status['status'] == 'failed'
    assert not [p for p in m.s.owned_processes(status['child_pid']) if p['state'] not in {'Z','X'}]
    assert not (root/'execution/A09/compute').exists()


@pytest.mark.parametrize('mode', ['write','matrix','nonzero','identity'])
def test_bad_first_bundle_never_advances(fixture, monkeypatch, mode):
    m, root, commands, _ = fixture
    original = m._command
    def command(name, config, output, verify):
        cmd = original(name,config,output,verify)
        if name=='A08':
            if mode=='write' and verify:
                cmd[-1] += "; (p/'side_effect').write_text('bad')"
            elif mode=='matrix' and not verify:
                cmd[-1] += "; (p/'runs/0/complete.json').unlink()"
            elif mode=='nonzero' and not verify:
                cmd[-1] += '; raise SystemExit(7)'
            elif mode=='identity' and verify:
                cmd[-1] = cmd[-1].replace('print(json.dumps(result))', "print(json.dumps(result | {'runs':1}))")
        return cmd
    monkeypatch.setattr(m,'_command',command)
    with pytest.raises((ValueError,RuntimeError)):
        m.run_campaign(root/'execution',sample_seconds=.01)
    assert all(name=='A08' for name, _ in commands)
    record = json.loads((root/'execution/campaign.json').read_text())
    assert record['status']=='failed_or_interrupted'
    assert record['campaigns']['A09']['status']=='pending'


def test_cli_only_exposes_new_execution_root():
    import subprocess
    m = supervisor()
    completed = subprocess.run([sys.executable,'-m','scripts.analysis.supervise_lp_impact','--help'],
                               capture_output=True,text=True,check=True)
    assert '--execution' in completed.stdout and '--resume' not in completed.stdout
    command = m._command('A08',Path('/config'),Path('/output'),True)
    assert command[:3] == ['nice','-n','10']
    assert command[-1]=='--verify'
