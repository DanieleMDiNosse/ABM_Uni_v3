"""Restart/publication tests use labelled synthetic callbacks, never economic data."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest


def driver():
    return importlib.import_module('scripts.analysis.revision_campaign')


def synthetic_produce(path, params):
    (path/'raw.json').write_text(json.dumps({'seed': params['seed']}))


def synthetic_validate(path, params, job, count, start):
    assert json.loads((path/'raw.json').read_text()) == {'seed': params['seed']}
    return {'fixture': 'storage_only_not_simulation', 'seed': params['seed']}


def sample():
    return dict(split='calibration', model='Model1', q=.5, policy='toxicity', seed=24001,
                sensitivity='zero', jit='off', passive_share=.5, impact_scale=1.)


def do_cell(root, **kwargs):
    return driver().cell(root, sample(), {'seed': 24001}, 20, 1, {'test_identity': 'v1'},
                         files=('raw.json',), producer=synthetic_produce,
                         validator=synthetic_validate, **kwargs)


def inventory(path):
    return {str(p.relative_to(path)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in path.rglob('*') if p.is_file()}


def test_cell_read_and_resume_are_read_only(tmp_path):
    result = do_cell(tmp_path)
    before = inventory(tmp_path)
    def forbidden(*args):
        pytest.fail('A validated cell must not be recomputed')
    actual = driver().cell(tmp_path, sample(), {'seed': 24001}, 20, 1, {'test_identity': 'v1'},
                           files=('raw.json',), producer=forbidden, validator=synthetic_validate)
    assert actual == result
    assert do_cell(tmp_path, execute=False) == result
    assert inventory(tmp_path) == before


def test_failed_semantic_validation_never_publishes_complete(tmp_path):
    def reject(*args):
        raise ValueError('scientific audit failed')
    with pytest.raises(ValueError, match='scientific audit'):
        driver().cell(tmp_path, sample(), {'seed': 24001}, 20, 1, {'test_identity': 'v1'},
                      files=('raw.json',), producer=synthetic_produce, validator=reject)
    assert not list(tmp_path.rglob('complete.json'))
    failed_raw = list(tmp_path.rglob('raw.json'))
    assert len(failed_raw) == 1
    old = failed_raw[0].read_bytes()
    assert do_cell(tmp_path)['seed'] == 24001
    assert failed_raw[0].read_bytes() == old
    assert len(list(tmp_path.rglob('raw.json'))) == 2


def test_changed_source_during_callback_does_not_publish(tmp_path):
    state = {'test_identity': 'v1'}
    def drifting(path, params):
        synthetic_produce(path, params)
        state['test_identity'] = 'v2'
    with pytest.raises(ValueError, match='identity|drift'):
        driver().cell(tmp_path, sample(), {'seed': 24001}, 20, 1, {'test_identity': 'v1'},
                      files=('raw.json',), producer=drifting, validator=synthetic_validate,
                      identity_provider=lambda: state)
    assert not list(tmp_path.rglob('complete.json'))


def test_complete_corruption_is_rejected_not_recomputed(tmp_path):
    do_cell(tmp_path)
    raw = next(tmp_path.rglob('raw.json'))
    raw.write_text('{}')
    before = inventory(tmp_path)
    with pytest.raises(ValueError, match='hash|changed|integrity'):
        do_cell(tmp_path)
    assert inventory(tmp_path) == before


def test_marker_identity_and_path_are_not_trusted(tmp_path):
    do_cell(tmp_path)
    marker = next(tmp_path.rglob('complete.json'))
    record = json.loads(marker.read_text())
    record['attempt'] = '../escape'
    marker.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='attempt|path'):
        do_cell(tmp_path, execute=False)


def test_different_identity_cannot_reuse_cell(tmp_path):
    do_cell(tmp_path)
    with pytest.raises(ValueError, match='identity'):
        driver().cell(tmp_path, sample(), {'seed': 24001}, 20, 1, {'test_identity': 'v2'},
                      files=('raw.json',), producer=synthetic_produce, validator=synthetic_validate)


def test_symlink_cell_path_escape_rejected_before_writes(tmp_path):
    root, outside = tmp_path/'root', tmp_path/'outside'
    root.mkdir()
    outside.mkdir()
    (root/'runs').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='path|outside|escape'):
        do_cell(root)
    assert not list(outside.iterdir())


def test_marker_failure_retry_preserves_unpublished_attempt(tmp_path, monkeypatch):
    m = driver()
    original = m.atomic_json
    def fail_marker(path, value):
        if Path(path).name == 'complete.json':
            raise OSError('injected marker failure')
        return original(path, value)
    with monkeypatch.context() as patcher:
        patcher.setattr(m, 'atomic_json', fail_marker)
        with pytest.raises(OSError, match='injected'):
            do_cell(tmp_path)
    assert not list(tmp_path.rglob('complete.json'))
    do_cell(tmp_path)
    assert len(list(tmp_path.rglob('raw.json'))) == 2


def test_cell_rejects_extra_raw_artifact_path_in_marker(tmp_path):
    do_cell(tmp_path)
    marker = next(tmp_path.rglob('complete.json'))
    record = json.loads(marker.read_text())
    record['hashes']['../fake'] = '0'*64
    marker.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='artifact|hash'):
        do_cell(tmp_path, execute=False)


def square(value):
    return value*value


@pytest.mark.parametrize('workers', [1, 2, 12, 24, 32])
def test_parallel_collector_preserves_exact_input_order(workers):
    assert driver().map_jobs(square, list(range(32)), workers) == [x*x for x in range(32)]


@pytest.mark.parametrize('workers', [True, 0, -1, 33, 1.5])
def test_parallel_collector_rejects_invalid_worker_count(workers):
    with pytest.raises(ValueError, match='workers'):
        driver().map_jobs(square, [1], workers)


def test_initialize_manifest_failure_does_not_poison_retry(tmp_path, monkeypatch):
    m = driver()
    root = tmp_path/'campaign'
    original = m.atomic_json
    identity = {'files': {}, 'storage_fixture_only': True}
    def fail(path, value):
        if Path(path).name == 'manifest.json':
            raise OSError('injected manifest failure')
        return original(path, value)
    with monkeypatch.context() as patcher:
        patcher.setattr(m, 'atomic_json', fail)
        with pytest.raises(OSError, match='injected'):
            m.initialize(root, {}, {}, 20, identity)
    assert not root.exists()
    m.initialize(root, {}, {}, 20, identity)
    assert json.loads((root/'manifest.json').read_text())['identity'] == identity


def test_guard_long_execution_is_explicit_and_precedes_output_creation(tmp_path):
    for scope in ('long_13000_3000_v1', 'long_13000_3000_v2_24w', 'long_13000_3000_v2_32w'):
        with pytest.raises(PermissionError, match='long|lung'):
            driver().guard_execution({'scope': scope}, allow_long=False)
    assert not list(tmp_path.iterdir())
    driver().guard_execution({'scope': 'technical_smoke'}, allow_long=False)


def test_freeze_immutable_when_content_changes(tmp_path):
    m = driver()
    target = tmp_path/'freeze.json'
    m.immutable_json(target, {'calibration': 'first'})
    before = inventory(tmp_path)
    m.immutable_json(target, {'calibration': 'first'})
    assert inventory(tmp_path) == before
    with pytest.raises(ValueError, match='immutable|changed|freeze'):
        m.immutable_json(target, {'calibration': 'second'})
    assert inventory(tmp_path) == before


def test_campaign_exposes_preflight_run_and_read_only_verify():
    m = driver()
    assert callable(getattr(m, 'preflight', None)), 'Missing read-only preflight'
    assert callable(getattr(m, 'run', None)), 'Missing versioned campaign execution'
    assert callable(getattr(m, 'verify', None)), 'Missing read-only campaign verification'


def test_single_thread_environment_is_scoped(monkeypatch):
    import os
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '7')
    monkeypatch.delenv('NUMBA_NUM_THREADS', raising=False)
    with driver().single_thread_environment():
        assert all(os.environ[key] == '1' for key in driver().THREAD_VARIABLES)
    assert os.environ['OPENBLAS_NUM_THREADS'] == '7'
    assert 'NUMBA_NUM_THREADS' not in os.environ


@pytest.mark.parametrize('field', ['calibration_verified', 'evaluation_unique_expected',
                                   'total_unique_expected', 'frozen_before_evaluation'])
def test_complete_receipt_requires_all_declared_facts(field):
    expected = {'state': 'complete_requested_stage', 'calibration_verified': 36,
                'evaluation_unique_expected': 690, 'total_unique_expected': 726,
                'frozen_before_evaluation': True}
    assert driver().check_completion(expected, expected) == expected
    wrong = expected | {field: None}
    with pytest.raises(ValueError, match='receipt'):
        driver().check_completion(wrong, expected)
    missing = dict(expected)
    del missing[field]
    with pytest.raises(ValueError, match='receipt'):
        driver().check_completion(missing, expected)
