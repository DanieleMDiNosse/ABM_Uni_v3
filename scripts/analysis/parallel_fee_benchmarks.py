"""Parallel A05 execution envelope over the unchanged two-stage scientific runner.

Each process owns one complete trajectory and its accounting validation. The
parent alone freezes calibration benchmarks before dispatching evaluation.
The original 15-source manifest remains valid; this module has a separately
required, hash-bound execution envelope and a parallel read-only verifier.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import multiprocessing
import os
import resource
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

import yaml

from scripts.analysis import benchmark_fees as b

FILES = ('effective_config.json', 'native.json', 'ledger.json', 'rng_receipt.json')
WORKER_AS_LIMIT = 4 * 1024**3


def _workers(value):
    if type(value) is not int or not 1 <= value <= 8:
        raise ValueError('Require integer workers in [1,8]')


@contextmanager
def exclusive_writer(output):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent/f'.{output.name}.parallel.lock').open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _catalog(origin, c):
    """Freeze raw import candidates; scientific acceptance happens in workers."""
    if origin is None:
        return None, {}
    origin = Path(origin).resolve()
    m = json.loads((origin/'manifest.json').read_text())
    if b._json(m['design']) != b._json(c):
        raise ValueError('Import scientific design mismatch')
    b._check_manifest(origin, m, c)
    if any(b._hash(b.ROOT/k) != v for k, v in m['source_hashes'].items()):
        raise ValueError('Import simulation producers differ from current code')
    entries = {}
    for marker in sorted(origin.glob('runs/*/*/*/seed*/complete.json')):
        rel = marker.parent.relative_to(origin)
        _, split, model, policy, seed_label = rel.parts
        policies = set(b._policies(c)) | {'matched_'+p for p in c['dynamic_policies']}
        if (split not in ['calibration', 'evaluation'] or model not in c['models']
                or policy not in policies or seed_label not in {f'seed{s}' for s in c[split+'_seeds']}
                or (split == 'calibration' and policy not in b._policies(c))):
            raise ValueError('Unexpected imported job identity')
        done = json.loads(marker.read_text())
        attempt = done['attempt']
        if not isinstance(attempt, str) or Path(attempt).name != attempt or attempt in ['.', '..']:
            raise ValueError('Unsafe imported attempt path')
        if set(done['hashes']) != {f'{attempt}/{f}' for f in FILES}:
            raise ValueError('Incomplete imported evidence hash set')
        for name in FILES:
            b._inside(marker.parent, f'{attempt}/{name}')
        entries[str(rel)] = dict(marker_sha256=b._hash(marker), complete=done)
    return str(origin), entries


def _envelope(root, c, workers, *, current=False):
    m = json.loads((root/'parallel_execution.json').read_text())
    if (m.get('schema_version') != 1 or m.get('workers') != workers
            or type(m.get('workers')) is not int or b._json(m['design']) != b._json(c)
            or m.get('barrier') != 'all_calibration_validated_then_freeze_then_evaluation'
            or m.get('scientific_manifest_sha256') != b._hash(root/'manifest.json')):
        raise ValueError('Parallel execution identity mismatch')
    source = root/'orchestration_snapshot/parallel_fee_benchmarks.py'
    if (not source.is_file() or b._hash(source) != m['orchestrator_sha256']
            or (current and b._hash(Path(__file__)) != m['orchestrator_sha256'])):
        raise ValueError('Parallel orchestration source mismatch')
    if m['import_source'] is not None:
        archived = root/'orchestration_snapshot/import_manifest.json'
        if b._hash(archived) != m['import_manifest_sha256']:
            raise ValueError('Imported producer manifest mismatch')
    return m


def _initialize(root, c, workers, origin):
    source = b.validate_design(c)
    b.load_simulation_parameters(source, b.simulate)
    origin, entries = _catalog(origin, c)
    frozen = {k: b._hash(b.ROOT/k) for k in sorted(b._sources(c))}
    stage = Path(tempfile.mkdtemp(prefix=f'.{root.name}.init-', dir=root.parent))
    try:
        for rel in frozen:
            target = stage/'source_snapshot'/rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((b.ROOT/rel).read_bytes())
        (stage/'design.yml').write_text(yaml.safe_dump(c, sort_keys=False))
        b._write(stage/'manifest.json', dict(design=c, source_hashes=frozen, python=sys.version,
                 numpy=b.np.__version__, git_head=subprocess.check_output(
                     ['git', '-C', str(b.ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                 calibration_plan={m: list(b._policies(c)) for m in c['models']},
                 evaluation_plan_rule=b.EVALUATION_RULE, selection_before_evaluation=True))
        archive = stage/'orchestration_snapshot'
        archive.mkdir()
        (archive/'parallel_fee_benchmarks.py').write_bytes(Path(__file__).read_bytes())
        import_sha = None
        if origin is not None:
            (archive/'import_manifest.json').write_bytes((Path(origin)/'manifest.json').read_bytes())
            import_sha = b._hash(archive/'import_manifest.json')
        b._write(stage/'parallel_execution.json', dict(schema_version=1, design=c, workers=workers,
                 worker_address_space_bytes=WORKER_AS_LIMIT, multiprocessing_start='spawn',
                 barrier='all_calibration_validated_then_freeze_then_evaluation',
                 scientific_manifest_sha256=b._hash(stage/'manifest.json'),
                 orchestrator_sha256=b._hash(archive/'parallel_fee_benchmarks.py'),
                 import_source=origin, import_manifest_sha256=import_sha, import_candidates=entries))
        if any(b._hash(b.ROOT/k) != v or b._hash(stage/'source_snapshot'/k) != v for k, v in frozen.items()):
            raise ValueError('Source drift during initialization')
        b._check_manifest(stage, json.loads((stage/'manifest.json').read_text()), c)
        _envelope(stage, c, workers, current=True)
        stage.rename(root)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def _import_candidate(root, home, envelope):
    rel = str(home.relative_to(root))
    if rel not in envelope['import_candidates']:
        return False
    origin = Path(envelope['import_source'])
    if b._hash(origin/'manifest.json') != envelope['import_manifest_sha256']:
        raise ValueError('Original import manifest changed')
    old = b._inside(origin, rel)
    entry = envelope['import_candidates'][rel]
    if b._hash(old/'complete.json') != entry['marker_sha256']:
        raise ValueError('Import checkpoint changed after preflight')
    done = entry['complete']
    home.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.import-', dir=home.parent))
    try:
        for name, digest in done['hashes'].items():
            source = b._inside(old, name)
            if b._hash(source) != digest:
                raise ValueError('Imported raw evidence hash mismatch')
            target = stage/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if b._hash(target) != digest:
                raise ValueError('Imported evidence copy mismatch')
        if b._hash(old/'complete.json') != entry['marker_sha256']:
            raise ValueError('Import checkpoint changed during copy')
        b._write(stage/'complete.json', done)
        stage.rename(home)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return True


def _worker_init():
    for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[name] = '1'
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = WORKER_AS_LIMIT if hard == resource.RLIM_INFINITY else min(WORKER_AS_LIMIT, hard)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))


def _job(args):
    root, c, base, seeds, split, model, policy, seed, overrides, execute, workers = args
    root = Path(root)
    envelope = _envelope(root, c, workers, current=execute)
    b._check_manifest(root, json.loads((root/'manifest.json').read_text()), c)
    home = b._run_path(root, split, model, policy, seed)
    journal = root/'parallel_jobs'/split/model/policy/f'seed{seed}.json'
    lock_sha = None
    if split == 'evaluation':
        lock = root/'evaluation_plan.json'
        frozen = root/'benchmarks_frozen.json'
        if not lock.is_file() or not frozen.is_file():
            raise ValueError('Evaluation dispatch requires frozen calibration locks')
        if json.loads(lock.read_text())[model][policy] != overrides:
            raise ValueError('Evaluation job differs from calibration lock')
        lock_sha = b._hash(lock)
    origin = 'checkpoint' if (home/'complete.json').is_file() else 'computed'
    if execute:
        journal.parent.mkdir(parents=True, exist_ok=True)
        b._write(journal, dict(status='running', split=split, model=model, policy=policy,
                              seed=seed, pid=os.getpid(), origin=origin))
        if not (home/'complete.json').exists() and _import_candidate(root, home, envelope):
            origin = 'imported'
    reader = b._execute if execute else b._read_run
    rows, receipt = reader(root, c, base, seeds, split, model, policy, seed, overrides)
    _envelope(root, c, workers, current=execute)
    if execute:
        producers = json.loads((root/'manifest.json').read_text())['source_hashes']
        if any(b._hash(b.ROOT/k) != v for k, v in producers.items()):
            raise ValueError('Simulation source changed during worker')
        b._write(journal, dict(status='validated', split=split, model=model, policy=policy,
                              seed=seed, pid=os.getpid(), origin=origin,
                              evaluation_lock_sha256=lock_sha))
    return rows, receipt, model, seed


def _collect(root, c, base, seeds, split, frozen, execute, workers):
    jobs = [(str(root), c, base, seeds, split, m, p, s, overrides, execute, workers)
            for m in c['models'] for p, overrides in b._policies(c, frozen, m).items()
            for s in c[split+'_seeds']]
    result = {}
    receipts = defaultdict(list)
    # Bound in-flight work: a failed job must not leave an entire queued batch running.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=_worker_init) as pool:
        pending = {}
        iterator = iter(enumerate(jobs))
        def submit_next():
            item = next(iterator, None)
            if item is not None:
                i, job = item
                pending[pool.submit(_job, job)] = i
        for _ in range(min(workers, len(jobs))):
            submit_next()
        try:
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    i = pending.pop(future)
                    result[i] = future.result()
                    if execute:
                        print(f'[parallel {split}] validated {len(result)}/{len(jobs)} jobs', flush=True)
                    submit_next()
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    rows = []
    for i in range(len(jobs)):
        new, receipt, model, seed = result[i]
        rows.extend(new)
        receipts[model, seed].append(receipt)
    b._check_coupling(receipts)
    return rows


@contextmanager
def _parallel_collector(workers):
    original = b._collect
    def collect(root, c, base, seeds, split, frozen=None, execute=False):
        return _collect(root, c, base, seeds, split, frozen, execute, workers)
    b._collect = collect
    try:
        yield
    finally:
        b._collect = original


def verify_parallel(output, expected_design=None, *, workers=8):
    _workers(workers)
    root = Path(output).resolve()
    c = json.loads((root/'manifest.json').read_text())['design']
    if expected_design is not None and b._json(c) != b._json(expected_design):
        raise ValueError('Parallel expected design mismatch')
    with (root.parent/f'.{root.name}.parallel.lock').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        _envelope(root, c, workers)
        with _parallel_collector(workers):
            result = b.verify_benchmark(root, c)
        _envelope(root, c, workers)
    return result | dict(workers=workers, parallel_provenance_verified=True)


def run_parallel(c, output, *, workers=8, resume=False, import_from=None):
    _workers(workers)
    b.validate_design(c)
    root = Path(output).resolve()
    if import_from is not None:
        source = Path(import_from).resolve()
        if source == root or source in root.parents or root in source.parents:
            raise ValueError('Import and destination must be disjoint')
    with exclusive_writer(root):
        if root.exists() and not resume:
            raise FileExistsError(root)
        if not root.exists():
            _initialize(root, c, workers, import_from)
        envelope = _envelope(root, c, workers, current=True)
        if import_from is not None and str(Path(import_from).resolve()) != envelope['import_source']:
            raise ValueError('Resume import identity mismatch')
        with _parallel_collector(workers):
            result = b.run_benchmark(c, root, resume=True)
        _envelope(root, c, workers, current=True)
        result = result | dict(workers=workers, parallel_provenance_verified=True)
        b._write(root/'parallel_verification.json', result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--import-from', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    c = yaml.safe_load(args.config.read_text())
    result = (verify_parallel(args.output, c, workers=args.workers) if args.verify else
              run_parallel(c, args.output, workers=args.workers, resume=args.resume, import_from=args.import_from))
    print(b._json(result))


if __name__ == '__main__':
    main()
