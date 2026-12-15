"""Versioned revision campaign: two calibration seeds, ten evaluation seeds.

Legacy campaign entry points and their pinned historical guards stay unchanged.
A cell is published by one atomic receipt over a stable attempt path, only after
raw integrity and semantic verification. Failed attempts remain as evidence.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import shutil
import tempfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
THREAD_VARIABLES = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                    'NUMBA_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')


def canonical(value):
    def path_only(obj):
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f'Not a JSON value: {type(obj).__name__}')
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False, default=path_only)+'\n'


def digest(value):
    compact = json.dumps(json.loads(canonical(value)), sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(compact.encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inside(root, relative):
    root = Path(root).resolve()
    result = (root/relative).resolve()
    if root not in result.parents:
        raise ValueError('Artifact path outside root')
    return result


def atomic_json(path, value):
    """Replace one JSON atomically; no claim of a multi-file transaction."""
    path = Path(path)
    handle, name = tempfile.mkstemp(prefix='.'+path.name+'-', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(handle, 'w') as stream:
            stream.write(canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def cell(root, job, params, seed_count, start, identity, *, execute=True,
         files=None, producer=None, validator=None, identity_provider=None):
    """Compute once or read/revalidate an exact compatible cell without writes.

    The campaign coordinator holds the exclusive root lock for writes. Attempts
    are never renamed: receipt/config path witnesses therefore remain truthful
    after publication. A missing marker is restartable; a corrupt marker is not.
    Synthetic callbacks are supported solely for storage fault-injection tests.
    """
    if files is None or producer is None or validator is None:
        from scripts.analysis import revision_evidence as evidence
        files = evidence.FILES if files is None else files
        producer = evidence.produce if producer is None else producer
        validator = evidence.validate if validator is None else validator
    root = Path(root).resolve()
    home = inside(root, Path('runs')/digest(job))
    marker = inside(root, home.relative_to(root)/'complete.json')
    identity_provider = (lambda: identity) if identity_provider is None else identity_provider
    expected = dict(job=job, parameters=params, seed_count=seed_count, start_block=start,
                    producer_identity=identity)
    expected_digest = digest(expected)

    def unchanged():
        if canonical(identity_provider()) != canonical(identity):
            raise ValueError('Producer identity drift during cell')

    unchanged()
    if marker.exists():
        done = json.loads(marker.read_text())
        if (set(done) != {'identity_sha256', 'attempt', 'hashes'}
                or done['identity_sha256'] != expected_digest):
            raise ValueError('Cell identity mismatch')
        label = done['attempt']
        if (not isinstance(label, str) or not label.startswith('attempt-')
                or Path(label).name != label or label in ['.', '..']):
            raise ValueError('Unsafe attempt path')
        attempt = inside(home, label)
        if set(done['hashes']) != set(files):
            raise ValueError('Cell artifact hash set mismatch')
        for name in files:
            if sha(inside(attempt, name)) != done['hashes'][name]:
                raise ValueError('Raw artifact hash changed')
        result = validator(attempt, params | {'results_root': str(attempt/'simulation')},
                           job, seed_count, start)
        unchanged()
        return result
    if not execute:
        raise FileNotFoundError(f'Unpublished cell: {job}')
    home.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix='attempt-', dir=home))
    effective = params | {'results_root': str(attempt/'simulation')}
    producer(attempt, effective)
    unchanged()
    result = validator(attempt, effective, job, seed_count, start)
    hashes = {name: sha(inside(attempt, name)) for name in files}
    unchanged()
    atomic_json(marker, dict(identity_sha256=expected_digest, attempt=attempt.name, hashes=hashes))
    return result


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if canonical(json.loads(path.read_text())) != canonical(value):
            raise ValueError('Immutable freeze changed')
        return
    atomic_json(path, value)


def guard_execution(c, *, allow_long=False):
    if c['scope'] in {'long_13000_3000_v1', 'long_13000_3000_v2_24w', 'long_13000_3000_v2_32w'} and not allow_long:
        raise PermissionError('Long execution requires explicit --allow-long authorization')


@contextmanager
def single_thread_environment():
    previous = {key: os.environ.get(key) for key in THREAD_VARIABLES}
    os.environ.update({key: '1' for key in THREAD_VARIABLES})
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def map_jobs(callback, jobs, workers):
    """One spawn pool, bounded in-flight work and deterministic collection order."""
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError('Require integer workers in [1,32]')
    if workers == 1:
        return [callback(job) for job in jobs]
    result = {}
    with single_thread_environment(), ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        pending = {}
        iterator = iter(enumerate(jobs))
        def submit_next():
            item = next(iterator, None)
            if item is not None:
                index, job = item
                pending[pool.submit(callback, job)] = index
        for _ in range(min(workers, len(jobs))):
            submit_next()
        try:
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    index = pending.pop(future)
                    result[index] = future.result()
                    submit_next()
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    return [result[index] for index in range(len(jobs))]


def initialize(root, c, base, seed_count, identity):
    """Publish the initial identity and source snapshot in one directory rename."""
    import yaml
    root = Path(root).resolve()
    if root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.'+root.name+'.init-', dir=root.parent))
    try:
        for rel, expected_sha in identity['files'].items():
            source = inside(ROOT, rel)
            target = inside(stage, Path('source_snapshot')/rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if sha(target) != expected_sha or sha(source) != expected_sha:
                raise ValueError('Source identity drift during initialization')
        (stage/'design.yml').write_text(yaml.safe_dump(c, sort_keys=False))
        atomic_json(stage/'manifest.json', dict(contract='revision_feller_v1', design=c,
                    base_parameters=base, seed_count=seed_count, identity=identity))
        stage.rename(root)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def producer_identity(c):
    import importlib.metadata
    import subprocess
    import sys
    paths = set(ROOT.glob('core/*.py')) | set(ROOT.glob('scripts/*.py'))
    paths |= set(ROOT.glob('scripts/analysis/*.py'))
    paths |= {inside(ROOT, c['source_scenario']), ROOT/'pyproject.toml'}
    return dict(files={str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)},
                design_sha256=digest(c), python=sys.version,
                packages={name: importlib.metadata.version(name) for name in
                          ['numpy', 'scipy', 'pandas', 'PyYAML', 'numba', 'plotly']},
                git_head=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                                                 text=True).strip())


def seed_inventory(c):
    """Read historical declarations; exempt only this explicit protocol/source."""
    import yaml
    wanted = set(c['calibration_seeds']+c['evaluation_seeds'])
    def declared(obj):
        found = set()
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key == 'seed' or key == 'seeds' or key.endswith('_seeds'):
                    found.update(x for x in (value if isinstance(value, list) else [value]) if type(x) is int)
                else:
                    found.update(declared(value))
        elif isinstance(obj, list):
            for item in obj:
                found.update(declared(item))
        return found
    paths = set(ROOT.glob('configs/**/*.yml')) | set(ROOT.glob('configs/**/*.yaml'))
    paths |= set(ROOT.glob('abm_results/**/manifest.json'))
    inventory = {}
    for path in sorted(paths):
        relative = str(path.relative_to(ROOT))
        if ('source_snapshot' in path.parts or 'deployments' in path.parts
                or relative == c['source_scenario']):
            continue
        value = yaml.safe_load(path.read_text())
        if isinstance(value, dict) and value.get('contract') in ('revision_feller_v1', 'feller_supplemental_v1'):
            continue
        if wanted & declared(value):
            raise ValueError('Seed overlap with historical declaration: '+relative)
        inventory[relative] = sha(path)
    return inventory


def preflight(c, output):
    """Read-only design/source/seed checks; matching remains unresolved here."""
    from scripts.analysis import revision_design as design
    design.validate_design(c)
    base, count = design.load_base(c)
    if Path(output).exists():
        raise FileExistsError(output)
    calibration = design.calibration_jobs(c)
    return dict(contract=design.CONTRACT, scope=c['scope'], workers=c['workers'],
                calibration_runs=len(calibration), evaluation_unique_runs=690,
                total_unique_runs=len(calibration)+690, memberships=len(calibration)+970,
                calibration_jobs=calibration, seed_count=count,
                feller_ratio=2*base['cex_heston_kappa']*base['cex_heston_theta']/base['cex_heston_sigma_v']**2,
                pending='matched_fees_and_static_selection_require_all_calibration',
                identity=producer_identity(c), seed_inventory=seed_inventory(c),
                validation_only_no_writes=True)


def context(root, expected=None):
    import yaml

    from scripts.analysis import revision_design as design
    root = Path(root).resolve()
    m = json.loads((root/'manifest.json').read_text())
    c = m['design']
    design.validate_design(c)
    if m.get('contract') != design.CONTRACT or (expected is not None and canonical(c) != canonical(expected)):
        raise ValueError('Campaign design identity changed')
    if yaml.safe_load((root/'design.yml').read_text()) != c or m['identity'] != producer_identity(c):
        raise ValueError('Campaign source/config/environment identity changed')
    for rel, expected_sha in m['identity']['files'].items():
        if sha(inside(root, Path('source_snapshot')/rel)) != expected_sha:
            raise ValueError('Source snapshot changed: '+rel)
    base, count = design.load_base(c)
    if canonical(base) != canonical(m['base_parameters']) or count != m['seed_count']:
        raise ValueError('Resolved base parameters or population changed')
    return c, base, count, m['identity']


@contextmanager
def campaign_lock(root, *, write):
    import fcntl
    root = Path(root).resolve()
    if write:
        root.parent.mkdir(parents=True, exist_ok=True)
    lock_path = root.parent/('.'+root.name+'.revision.lock')
    with lock_path.open('a+' if write else 'r') as stream:
        fcntl.flock(stream, (fcntl.LOCK_EX if write else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _compact(result):
    """Keep block signals reconstructible in raw data, not in parent RAM."""
    from scripts.analysis import signal_diagnostics as signal
    result = dict(result)
    blocks = result.pop('signal', [])
    if blocks:
        y = [r['lvr_flow_residual_y'] for r in blocks]
        result['signal_correlations'] = [dict(signal=kind, **signal.compute_correlation_pair(
            [r[key] for r in blocks], y)) for kind, key in
            [('raw_gap_lvr', 'raw_gap_log'), ('excess_gap_lvr', 'excess_gap_log')]]
        result['signal_bins'] = signal.compute_binned_profile(blocks)
    else:
        result['signal_correlations'], result['signal_bins'] = [], []
    return result


def _worker(payload):
    from scripts.analysis import revision_design as design
    root, c, base, count, job, frozen, identity, execute = payload
    params = design.parameters(c, base, job, frozen)
    result = cell(root, job, params, count, c['start_block'], identity, execute=execute,
                  identity_provider=lambda: producer_identity(c))
    return dict(job=job, result=_compact(result))


def collect(root, c, base, count, jobs, frozen, identity, *, execute, max_new_runs=None):
    """Existing complete cells are always revalidated, even with a run budget."""
    chosen, new_count = [], 0
    for job in jobs:
        exists = inside(root, Path('runs')/digest(job)/'complete.json').is_file()
        if exists or not execute or max_new_runs is None or new_count < max_new_runs:
            chosen.append(job)
            new_count += int(not exists)
    payloads = [(str(root), c, base, count, job, frozen, identity, execute) for job in chosen]
    result = map_jobs(_worker, payloads, c['workers'])
    if [item['job'] for item in result] != chosen:
        raise ValueError('Collector membership/order drift')
    return result, new_count


def calibration_freeze(root, c, records, identity, *, execute):
    from scripts.analysis import benchmark_fees as b
    from scripts.analysis import revision_design as design
    expected = design.calibration_jobs(c)
    if len(records) != len(expected) or {digest(r['job']) for r in records} != {digest(j) for j in expected}:
        raise ValueError('Incomplete calibration cannot freeze or dispatch evaluation')
    rows = [row | {'split': 'calibration'} for item in records for row in item['result']['rows']
            if row['estimator'] == 'analysis_window' and row['cohort'] == 'ordinary']
    frozen = b.freeze_benchmarks(design.calibration_design(c), rows)
    lock = dict(contract=design.CONTRACT, identity_sha256=digest(identity),
                calibration_markers={digest(job): sha(inside(root, Path('runs')/digest(job)/'complete.json'))
                                     for job in expected}, benchmarks_sha256=digest(frozen))
    for name, value in [('benchmarks_frozen.json', frozen), ('calibration_lock.json', lock)]:
        path = root/name
        if execute:
            immutable_json(path, value)
        elif json.loads(path.read_text()) != value:
            raise ValueError('Frozen calibration identity or benchmarks changed')
    return frozen


def _assert_membership(root, allowed):
    found = {p.parent.name for p in root.glob('runs/*/complete.json')}
    if not found <= {digest(job) for job in allowed}:
        raise ValueError('Unexpected completed cell outside campaign matrix')


def _coupling(records):
    """Check only guaranteed primitive domains, never equality of endogenous prices."""
    from collections import defaultdict
    groups, markets = defaultdict(list), defaultdict(list)
    for item in records:
        job, receipt = item['job'], item['result']['receipt']
        groups[job['seed'], job['model'], job['q'], job['passive_share']].append(receipt)
        markets[job['seed']].append(receipt['domains'].get('market'))
    for values in markets.values():
        if any(value != values[0] for value in values):
            raise ValueError('Primitive market RNG coupling mismatch')
    for values in groups.values():
        for i, first in enumerate(values):
            for other in values[i+1:]:
                shared = set(first['shared_exogenous_domains']) & set(other['shared_exogenous_domains'])
                if any(first['domains'].get(key) != other['domains'].get(key) for key in shared):
                    raise ValueError('Shared primitive RNG coupling mismatch')


def _phases(stage, memberships):
    if stage == 'all':
        return list(memberships)
    if stage not in memberships:
        raise ValueError('Unknown campaign stage: '+stage)
    return [stage]


def completion_receipt(c, stage, calibration, memberships, completed_reports):
    from scripts.analysis import revision_design as design
    complete = stage == 'calibration' or set(completed_reports)-{'A05-C'} == set(_phases(stage, memberships))
    unique = len(design.unique_jobs(memberships))
    return dict(state='complete_requested_stage' if complete else 'partial_evaluation',
                stage=stage, scope=c['scope'], workers=c['workers'],
                calibration_verified=len(calibration), evaluation_unique_expected=unique,
                total_unique_expected=len(calibration)+unique, completed_reports=list(completed_reports),
                frozen_before_evaluation=True)


def check_completion(actual, expected):
    if canonical(actual) != canonical(expected):
        raise ValueError('Completion receipt mismatch')
    return actual


def run(c, output, *, stage='all', resume=False, max_new_runs=None, allow_long=False):
    from scripts.analysis import revision_design as design
    from scripts.analysis import revision_reports as reports
    design.validate_design(c)
    guard_execution(c, allow_long=allow_long)
    if max_new_runs is not None and (type(max_new_runs) is not int or max_new_runs < 0):
        raise ValueError('Require nonnegative integer max_new_runs')
    if stage not in ['all', 'calibration', 'A05-E', 'A06a', 'A06b', 'A07', 'A08', 'A09', 'A12']:
        raise ValueError('Unknown campaign stage')
    root = Path(output).resolve()
    with campaign_lock(root, write=True):
        if root.exists() and not resume:
            raise FileExistsError(root)
        if not root.exists():
            preflight(c, root)
            base, count = design.load_base(c)
            initialize(root, c, base, count, producer_identity(c))
        _, base, count, identity = context(root, c)
        calibration = design.calibration_jobs(c)
        if stage not in ['calibration', 'all'] and not (root/'calibration_lock.json').is_file():
            raise ValueError('Evaluation requires frozen, complete calibration')
        records, spent = collect(root, c, base, count, calibration, None, identity,
                                 execute=stage in ['calibration', 'all'], max_new_runs=max_new_runs)
        if len(records) != len(calibration):
            progress = dict(state='partial_calibration_no_freeze', verified=len(records),
                            expected=len(calibration), scope=c['scope'])
            atomic_json(root/'progress.json', progress)
            return progress
        frozen = calibration_freeze(root, c, records, identity, execute=True)
        memberships = design.evaluation_memberships(c, frozen)
        all_jobs = calibration+design.unique_jobs(memberships)
        _assert_membership(root, all_jobs)
        report_records = {'A05-C': records}
        if stage != 'calibration':
            selected = _phases(stage, memberships)
            jobs = design.unique_jobs({name: memberships[name] for name in selected})
            remaining = None if max_new_runs is None else max(0, max_new_runs-spent)
            evaluated, _ = collect(root, c, base, count, jobs, frozen, identity,
                                    execute=True, max_new_runs=remaining)
            index = {digest(item['job']): item for item in evaluated}
            for name in selected:
                if all(digest(job) in index for job in memberships[name]):
                    report_records[name] = [index[digest(job)] for job in memberships[name]]
        _coupling([item for values in report_records.values() for item in values])
        for name, values in report_records.items():
            reports.publish(root, name, values, c, frozen, execute=True)
        context(root, c)
        state = completion_receipt(c, stage, records, memberships, report_records)
        immutable = root/('completion_'+stage+'.json')
        if state['state'] == 'complete_requested_stage':
            immutable_json(immutable, state)
        return state


def verify(output, expected=None, *, stage='all'):
    from scripts.analysis import revision_design as design
    from scripts.analysis import revision_reports as reports
    root = Path(output).resolve()
    with campaign_lock(root, write=False):
        c, base, count, identity = context(root, expected)
        calibration = design.calibration_jobs(c)
        records, _ = collect(root, c, base, count, calibration, None, identity, execute=False)
        frozen = calibration_freeze(root, c, records, identity, execute=False)
        memberships = design.evaluation_memberships(c, frozen)
        _assert_membership(root, calibration+design.unique_jobs(memberships))
        checked = {'A05-C': records}
        if stage != 'calibration':
            selected = _phases(stage, memberships)
            jobs = design.unique_jobs({name: memberships[name] for name in selected})
            evaluated, _ = collect(root, c, base, count, jobs, frozen, identity, execute=False)
            index = {digest(item['job']): item for item in evaluated}
            checked |= {name: [index[digest(job)] for job in memberships[name]] for name in selected}
        _coupling([item for values in checked.values() for item in values])
        for name, values in checked.items():
            reports.publish(root, name, values, c, frozen, execute=False)
        context(root, c)
        result = json.loads((root/('completion_'+stage+'.json')).read_text())
        return check_completion(result, completion_receipt(c, stage, records, memberships, checked))


def main():
    import argparse

    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', default='all', choices=['all', 'calibration', 'A05-E', 'A06a',
                        'A06b', 'A07', 'A08', 'A09', 'A12'])
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--validate-only', action='store_true')
    action.add_argument('--verify', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-new-runs', type=int)
    parser.add_argument('--allow-long', action='store_true')
    args = parser.parse_args()
    if (args.validate_only or args.verify) and (args.resume or args.max_new_runs is not None or args.allow_long):
        parser.error('Read-only actions cannot be combined with execution flags')
    c = yaml.safe_load(args.config.read_text())
    if args.validate_only:
        result = preflight(c, args.output)
    elif args.verify:
        result = verify(args.output, c, stage=args.stage)
    else:
        result = run(c, args.output, stage=args.stage, resume=args.resume,
                     max_new_runs=args.max_new_runs, allow_long=args.allow_long)
    print(canonical(result), end='')


if __name__ == '__main__':
    main()
