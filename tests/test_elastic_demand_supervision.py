"""Bounded smoke acceptance plus isolated, real-child supervision failure tests."""
import importlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


def api():
    assert importlib.util.find_spec('scripts.analysis.supervise_elastic_demand'), 'missing A06b supervisor'
    return importlib.import_module('scripts.analysis.supervise_elastic_demand')


def test_module_and_default_bounds():
    m = api()
    defaults = inspect.signature(m.run_campaign).parameters
    assert defaults['max_rss_bytes'].default == 8*1024**3
    assert defaults['sample_seconds'].default == 15
    assert defaults['compute_seconds'].default == 8*3600
    assert defaults['verify_seconds'].default == 4*3600


@pytest.fixture
def config(tmp_path):
    path = tmp_path/'design.yml'
    path.write_text(yaml.safe_dump(dict(schema_version=1, scope='technical_smoke', model='Model1',
        noise_share=.5, policies=['toxicity', 'matched_toxicity', 'static_1bps'],
        sensitivities=['zero', 'half_at_10bps', 'tenth_at_10bps'], seeds=[1109],
        blocks=2, start_block=1, workers=1,
        baseline='abm_results/scenarios/jedc_revision_A05_benchmarks/long_13000_3000_parallel8_v1')))
    return path


def invoke(m, config, tmp_path, **kwargs):
    return m.run_campaign(config, tmp_path/'science', tmp_path/'execution', allow_technical=True,
                          sample_seconds=.02, min_available_bytes=0, min_disk_bytes=0, **kwargs)


@pytest.fixture
def isolated(config, tmp_path, monkeypatch):
    """No import of the science driver: fake inputs only exercise aborted envelopes."""
    m = api()
    fake = SimpleNamespace(ROOT=tmp_path, validate_design=lambda c: tmp_path,
        historical_inputs=lambda origin: (None, None, None, {'frozen': 'history'}),
        _producer_hashes=lambda: {'producer': 'frozen'}, plan=lambda c: list(range(9)))
    monkeypatch.setattr(m, '_driver', lambda: fake)
    return m, fake


@pytest.mark.parametrize('mode', ['deadline', 'rss', 'orphan', 'exit', 'signal'])
def test_isolated_real_children_fail_and_leave_no_live_group(isolated, config, tmp_path, monkeypatch, mode):
    m, _ = isolated
    real = m.s.supervise
    command = 'import time; time.sleep(30)'
    if mode == 'exit':
        command = 'raise SystemExit(7)'
    if mode == 'orphan':
        command = "import subprocess,sys; subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'])"
    def tiny(argv, **kwargs):
        assert argv[:4] == [sys.executable, '-E', '-m', 'scripts.analysis.elastic_demand']
        if mode == 'signal':
            # Actual SIGTERM of the supervisor while its real child is owned.
            command_text = 'import os,signal,time; time.sleep(.1); os.kill(os.getppid(),signal.SIGTERM); time.sleep(30)'
        else:
            command_text = command
        return real([sys.executable, '-E', '-c', command_text], **kwargs)
    monkeypatch.setattr(m.s, 'supervise', tiny)
    bounds = {'compute_seconds': .03} if mode == 'deadline' else {'max_rss_bytes': 1} if mode == 'rss' else {}
    with pytest.raises((RuntimeError, TimeoutError, MemoryError, KeyboardInterrupt)):
        invoke(m, config, tmp_path, **bounds)
    status = json.loads((tmp_path/'execution/compute/status.json').read_text())
    assert status['status'] == 'failed'
    assert not [p for p in m.s.owned_processes(status['child_pid']) if p['state'] not in {'Z', 'X'}]
    assert not (tmp_path/'execution/verify').exists()
    assert json.loads((tmp_path/'execution/campaign.json').read_text())['status'] == 'failed_or_interrupted'


@pytest.mark.parametrize('mode', ['config', 'producer', 'helper', 'history'])
def test_isolated_drift_stops_before_verification(isolated, config, tmp_path, monkeypatch, mode):
    m, fake = isolated
    calls = []
    def drift(*args, **kwargs):
        calls.append(args)
        if mode == 'config':
            config.write_text(config.read_text()+'\n')
        elif mode == 'producer':
            monkeypatch.setattr(fake, '_producer_hashes', lambda: {'producer': 'changed'})
        elif mode == 'history':
            monkeypatch.setattr(fake, 'historical_inputs', lambda p: (None, None, None, {'changed': True}))
        else:
            original = m.s.sha
            monkeypatch.setattr(m.s, 'sha', lambda p: 'changed' if p == Path(m.s.__file__) else original(p))
        return {'status': 'completed'}
    monkeypatch.setattr(m.s, 'supervise', drift)
    with pytest.raises(ValueError, match='drift'):
        invoke(m, config, tmp_path)
    assert len(calls) == 1


def test_isolated_environment_sanitization(isolated, config, tmp_path, monkeypatch):
    m, _ = isolated
    real = m.s.supervise
    for key in ['PYTHONPATH', 'PYTHONHOME']:
        monkeypatch.setenv(key, '/must-not-inherit')
    for key in m.THREAD_ENV:
        monkeypatch.setenv(key, '99')
    def child(argv, **kwargs):
        script = "import os; assert 'PYTHONPATH' not in os.environ and 'PYTHONHOME' not in os.environ; "
        script += f"assert all(os.environ[k]=='1' for k in {m.THREAD_ENV!r}); raise SystemExit(7)"
        return real([sys.executable, '-E', '-c', script], **kwargs)
    monkeypatch.setattr(m.s, 'supervise', child)
    with pytest.raises(RuntimeError):
        invoke(m, config, tmp_path)
    assert json.loads((tmp_path/'execution/compute/status.json').read_text())['exit_code'] == 7
    assert 'AssertionError' not in (tmp_path/'execution/compute/child.log').read_text()


def test_isolated_preflight_refuses_dispatch(isolated, config, tmp_path, monkeypatch):
    m, _ = isolated
    monkeypatch.setattr(m.s, 'resources', lambda p: dict(mem_available_bytes=0, disk_free_bytes=0))
    with pytest.raises(RuntimeError, match='resource'):
        m.run_campaign(config, tmp_path/'science', tmp_path/'execution', allow_technical=True)
    status = json.loads((tmp_path/'execution/compute/status.json').read_text())
    assert status['failure'] == 'preflight_resource_floor' and status['child_pid'] is None
    assert not (tmp_path/'science').exists()
    assert not (tmp_path/'execution/verify').exists()


def test_isolated_scope_and_disjoint_roots(isolated, config, tmp_path):
    m, _ = isolated
    with pytest.raises(ValueError, match='long'):
        m.run_campaign(config, tmp_path/'science', tmp_path/'execution')
    with pytest.raises(ValueError, match='disjoint'):
        m.run_campaign(config, tmp_path/'science', tmp_path/'science/exec', allow_technical=True)
    c = yaml.safe_load(config.read_text())
    c.update(scope='pilot_200_40_v1', blocks=200, start_block=40, workers=2)
    config.write_text(yaml.safe_dump(c))
    with pytest.raises(ValueError, match='long'):
        invoke(m, config, tmp_path)
    assert not (tmp_path/'execution').exists()


def test_real_nine_cell_compute_readonly_verify_resume_and_authentication(config, tmp_path, monkeypatch):
    """Run only after the science-driver owner hands off; never a long campaign."""
    m = api()
    result = invoke(m, config, tmp_path)
    assert result['status'] == 'completed_verified_not_economic_reviewed'
    assert result['result']['runs'] == 9 and result['result']['replica_rows'] == 108
    assert len(result['tables']) == 9
    assert result['tables']['replicas']['rows'] == 108
    status = json.loads((tmp_path/'execution/verify/status.json').read_text())
    assert status['command'][:4] == [sys.executable, '-E', '-m', 'scripts.analysis.elastic_demand']
    assert '--verify' in status['command']
    assert json.loads((tmp_path/'execution/verify/child.log').read_text()) == result['result']
    before = m.s.inventory(tmp_path/'science')
    with pytest.raises(FileExistsError):
        invoke(m, config, tmp_path)
    m.run_campaign(config, tmp_path/'science', tmp_path/'resume', resume=True,
                   allow_technical=True, sample_seconds=.02, min_available_bytes=0, min_disk_bytes=0)
    assert m.s.inventory(tmp_path/'science') == before
    real = m.s.supervise
    def forged_child_return(argv, **kwargs):
        status = real(argv, **kwargs)
        if '--verify' in argv:
            log = kwargs['output']/'child.log'
            value = json.loads(log.read_text())
            value['accounting_verified'] = False
            log.write_text(json.dumps(value))
        return status
    monkeypatch.setattr(m.s, 'supervise', forged_child_return)
    with pytest.raises(ValueError, match='Unauthenticated'):
        m.run_campaign(config, tmp_path/'science', tmp_path/'forged', resume=True,
                       allow_technical=True, sample_seconds=.02, min_available_bytes=0, min_disk_bytes=0)
    assert m.s.inventory(tmp_path/'science') == before
    def tamper(argv, **kwargs):
        status = real(argv, **kwargs)
        if '--verify' in argv:
            path = tmp_path/'science/verification.json'
            value = json.loads(path.read_text())
            value['accounting_verified'] = False
            path.write_text(json.dumps(value))
        return status
    monkeypatch.setattr(m.s, 'supervise', tamper)
    with pytest.raises(ValueError, match='Read-only'):
        m.run_campaign(config, tmp_path/'science', tmp_path/'tamper', resume=True,
                       allow_technical=True, sample_seconds=.02, min_available_bytes=0, min_disk_bytes=0)
