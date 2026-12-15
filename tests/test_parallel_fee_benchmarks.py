"""Parallel orchestration preserves the A05 scientific contract and old evidence."""
import importlib
import json
import shutil

import pytest

from scripts.analysis import benchmark_fees as b


def module():
    return importlib.import_module('scripts.analysis.parallel_fee_benchmarks')


def design():
    return dict(schema_version=1, scope='pilot', information_scope='separate_onchain_and_oracle',
                source_scenario='configs/scenarios/jedc_revision_A05_benchmark_pilot.yml',
                models=['Model1', 'Model0'], dynamic_policies=['volatility_dex', 'toxicity'],
                static_bps=[1, 30], calibration_seeds=[910, 911], evaluation_seeds=[920],
                blocks=4, start_block=1, selection='mean_ordinary_H_y')


def state(root):
    return {str(p.relative_to(root)): (b._hash(p), p.stat().st_mtime_ns)
            for p in root.rglob('*') if p.is_file()}


def test_parallel_api_exists():
    assert callable(module().run_parallel)
    assert callable(module().verify_parallel)


@pytest.fixture(scope='module')
def serial(tmp_path_factory):
    path = tmp_path_factory.mktemp('parallel_serial')/'serial'
    b.run_benchmark(design(), path)
    return path


@pytest.mark.parametrize('workers', [True, 0, 9, 1.5])
def test_worker_count_is_explicit_and_bounded(tmp_path, workers):
    with pytest.raises(ValueError):
        module().run_parallel(design(), tmp_path/'bad', workers=workers)
    assert not (tmp_path/'bad').exists()


def test_process_pool_exactly_matches_serial_and_verify_is_readonly(tmp_path, serial):
    p = module()
    out = tmp_path/'parallel'
    result = p.run_parallel(design(), out, workers=2)
    assert result['runs_verified'] == 28
    for name in ['replicas.csv', 'summary.csv', 'paired.csv', 'benchmarks_frozen.json', 'evaluation_plan.json']:
        assert (serial/name).read_bytes() == (out/name).read_bytes(), name
    for marker in serial.glob('runs/*/*/*/seed*/complete.json'):
        home = marker.parent
        target = out/home.relative_to(serial)
        first = json.loads(marker.read_text())
        second = json.loads((target/'complete.json').read_text())
        left, right = home/first['attempt'], target/second['attempt']
        for name in ['native.json', 'ledger.json']:
            assert b._hash(left/name) == b._hash(right/name)
        a = json.loads((left/'rng_receipt.json').read_text())
        z = json.loads((right/'rng_receipt.json').read_text())
        # Only the absolute operational output path is intentionally relocatable.
        assert b._json({k: v for k, v in a.items() if k != 'receipt_path'}) == b._json(
            {k: v for k, v in z.items() if k != 'receipt_path'})
    jobs = list((out/'parallel_jobs').rglob('*.json'))
    assert len(jobs) == 28
    observed = [json.loads(f.read_text()) for f in jobs]
    assert len({j['pid'] for j in observed if j['split'] == 'calibration'}) == 2
    assert all(j['status'] == 'validated' for j in observed)
    assert all(j['evaluation_lock_sha256'] for j in observed if j['split'] == 'evaluation')
    before = state(out)
    assert p.verify_parallel(out, design(), workers=2)['runs_verified'] == 28
    assert state(out) == before
    with pytest.raises(FileExistsError):
        p.run_parallel(design(), out, workers=2)


def test_migration_reuses_all_native_evidence_without_mutating_original(tmp_path, serial):
    p = module()
    out = tmp_path/'migrated'
    original = state(serial)
    p.run_parallel(design(), out, workers=2, import_from=serial)
    assert state(serial) == original
    accepted = [json.loads(f.read_text()) for f in (out/'parallel_jobs').rglob('*.json')]
    assert len(accepted) == 28 and all(j['origin'] == 'imported' for j in accepted)
    for home in serial.glob('runs/*/*/*/seed*'):
        target = out/home.relative_to(serial)
        done = json.loads((home/'complete.json').read_text())
        assert json.loads((target/'complete.json').read_text()) == done
        for rel, digest in done['hashes'].items():
            assert b._hash(target/rel) == digest
    assert (serial/'replicas.csv').read_bytes() == (out/'replicas.csv').read_bytes()
    before = state(out/'runs')
    p.run_parallel(design(), out, workers=2, resume=True)
    assert state(out/'runs') == before


@pytest.mark.parametrize('attack', ['missing_hash', 'wrong_config', 'raw_corruption'])
def test_bad_import_fails_closed_without_fallback_simulation(tmp_path, serial, attack):
    source = tmp_path/'source'
    shutil.copytree(serial, source)
    home = next(source.glob('runs/calibration/*/*/seed*'))
    done = json.loads((home/'complete.json').read_text())
    raw = home/done['attempt']/'effective_config.json'
    if attack == 'missing_hash':
        done['hashes'].pop(next(iter(done['hashes'])))
    elif attack == 'wrong_config':
        params = json.loads(raw.read_text())
        params['N_LP'] += 1
        raw.write_text(json.dumps(params))
        done['hashes'][str(raw.relative_to(home))] = b._hash(raw)
    else:
        raw.write_text(raw.read_text()+' ')
    (home/'complete.json').write_text(json.dumps(done))
    out = tmp_path/'rejected'
    with pytest.raises(ValueError):
        module().run_parallel(design(), out, workers=2, import_from=source)
    assert not (out/'parallel_verification.json').exists()
    # A checkpoint never permits a corrupt import to be silently recomputed.
    if (out/home.relative_to(source)).exists():
        assert len(list((out/home.relative_to(source)).glob('attempt*'))) <= 1


def test_changed_design_rejected_before_import(tmp_path, serial):
    changed = design() | dict(blocks=6)
    with pytest.raises(ValueError):
        module().run_parallel(changed, tmp_path/'bad', workers=2, import_from=serial)
    assert not (tmp_path/'bad').exists()


def test_exclusive_writer_and_missing_evaluation_lock(tmp_path, serial):
    p = module()
    out = tmp_path/'exclusive'
    with p.exclusive_writer(out):
        with pytest.raises(BlockingIOError):
            p.run_parallel(design(), out, workers=2)
    migrated = tmp_path/'locks'
    p.run_parallel(design(), migrated, workers=2, import_from=serial)
    (migrated/'evaluation_plan.json').unlink()
    with pytest.raises(ValueError):
        p.run_parallel(design(), migrated, workers=2, resume=True)
    assert not (migrated/'evaluation_plan.json').exists()


def test_orchestration_archive_tampering_rejected(tmp_path, serial):
    p = module()
    out = tmp_path/'tampered'
    p.run_parallel(design(), out, workers=2, import_from=serial)
    archive = out/'orchestration_snapshot/parallel_fee_benchmarks.py'
    archive.write_text(archive.read_text()+'\n# changed\n')
    with pytest.raises(ValueError):
        p.verify_parallel(out, design(), workers=2)
