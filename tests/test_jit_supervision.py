"""Real bounded integration; mocked dispatch tests below are unit-only."""
import importlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import pytest
import yaml


def api():
    assert importlib.util.find_spec('scripts.analysis.supervise_jit_counterfactuals'), 'missing A07 envelope'
    return importlib.import_module('scripts.analysis.supervise_jit_counterfactuals')


def test_cli_defaults_enforce_the_documented_group_rss_cap():
    default = inspect.signature(api().run_campaign).parameters['max_rss_bytes'].default
    assert default == 6*1024**3


@pytest.fixture
def config(tmp_path):
    path = tmp_path/'design.yml'
    path.write_text(yaml.safe_dump(dict(schema_version=1, scope='technical_smoke', model='Model1',
        noise_share=.5, policies=['toxicity', 'matched_toxicity', 'static_100bps'],
        environments=['off', 'on'], seeds=[1009], blocks=4, start_block=1, workers=2,
        baseline='abm_results/scenarios/jedc_revision_A05_benchmarks/long_13000_3000_parallel8_v1')))
    return path


def invoke(m, config, tmp_path, **kw):
    return m.run_campaign(config, tmp_path/'science', tmp_path/'execution', allow_technical=True,
                          sample_seconds=.02, min_available_bytes=0, min_disk_bytes=0, **kw)


def test_real_six_cells_compute_verify_and_explicit_resume(config, tmp_path, monkeypatch):
    m = api()
    result = invoke(m, config, tmp_path)
    assert result['status'] == 'completed_verified_not_economic_reviewed'
    assert result['result']['runs'] == 6 and len(result['tables']) == 10
    assert result['tables']['replicas']['rows'] == 72
    before = m.s.inventory(tmp_path/'science')
    with pytest.raises(FileExistsError):
        invoke(m, config, tmp_path)
    m.run_campaign(config, tmp_path/'science', tmp_path/'resume', resume=True,
                   allow_technical=True, sample_seconds=.02, min_available_bytes=0, min_disk_bytes=0)
    assert before == m.s.inventory(tmp_path/'science')
    assert json.loads((tmp_path/'execution/campaign.json').read_text())['status'] == result['status']
    real = m.s.supervise
    def tamper(command, **kwargs):
        status = real(command, **kwargs)
        if '--verify' in command:
            path = tmp_path/'science/verification.json'
            path.write_text(path.read_text()+'\n')
        return status
    monkeypatch.setattr(m.s, 'supervise', tamper)
    with pytest.raises(ValueError, match='Read-only'):
        m.run_campaign(config, tmp_path/'science', tmp_path/'tamper', resume=True,
                       allow_technical=True, sample_seconds=.02, min_available_bytes=0, min_disk_bytes=0)
    assert json.loads((tmp_path/'tamper/campaign.json').read_text())['status'] == 'failed_or_interrupted'


@pytest.mark.parametrize('mode', ['failed', 'orphaned_descendants', 'config', 'source', 'helper'])
def test_unit_dispatch_failure_or_drift_never_verifies(config, tmp_path, monkeypatch, mode):
    m = api()
    calls = []
    def dispatch(*a, **k):
        calls.append(a)
        if mode == 'config':
            config.write_text(config.read_text()+'\n')
        elif mode == 'source':
            monkeypatch.setattr(m.j, '_producer_hashes', lambda: {'drift': 'changed'})
        elif mode == 'helper':
            original = m.s.sha
            monkeypatch.setattr(m.s, 'sha', lambda p: 'changed' if p == Path(m.s.__file__) else original(p))
        return dict(status='failed' if mode in ['failed', 'orphaned_descendants'] else 'completed', failure=mode)
    monkeypatch.setattr(m.s, 'supervise', dispatch)
    with pytest.raises((RuntimeError, ValueError)):
        invoke(m, config, tmp_path)
    assert len(calls) == 1
    assert json.loads((tmp_path/'execution/campaign.json').read_text())['status'] == 'failed_or_interrupted'


@pytest.mark.parametrize('bound,error', [('compute_seconds', 'TimeoutError'), ('max_rss_bytes', 'MemoryError')])
def test_real_resource_exception_preserves_reason(config, tmp_path, monkeypatch, bound, error):
    m = api()
    real = m.s.supervise
    def tiny(command, **kwargs):
        return real([sys.executable, '-c', 'import time; time.sleep(2)'], **kwargs)
    monkeypatch.setattr(m.s, 'supervise', tiny)
    with pytest.raises((TimeoutError, MemoryError)):
        invoke(m, config, tmp_path, **{bound: 1e-9 if bound == 'compute_seconds' else 1})
    record = json.loads((tmp_path/'execution/campaign.json').read_text())
    assert record['error'].startswith(error+':')
    status = json.loads((tmp_path/'execution/compute/status.json').read_text())
    assert status['status'] == 'failed' and type(status['child_pid']) is int
    assert not [p for p in m.s.owned_processes(status['child_pid']) if p['state'] not in {'Z', 'X'}]
    assert not (tmp_path/'execution/verify').exists()


def test_existing_provenance_refused_before_dispatch(config, tmp_path, monkeypatch):
    m = api()
    (tmp_path/'science').mkdir()
    with pytest.raises(FileExistsError):
        invoke(m, config, tmp_path)
    with pytest.raises((ValueError, FileNotFoundError)):
        invoke(m, config, tmp_path, resume=True)
    monkeypatch.setattr(sys, 'argv', ['supervise', '--config', str(config), '--output', str(tmp_path/'other'),
                                     '--execution', str(tmp_path/'cli')])
    with pytest.raises(ValueError, match='long'):
        m.main()
