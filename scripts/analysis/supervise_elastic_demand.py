"""A06b authorized long compute -> read-only verify; no retry/economic promotion.

CLI never accepts the historical T200 pilot. Explicit API-only technical opt-in
permits the old nine-cell T2..8 smoke. Telemetry stays outside scientific outputs.
RSS is sampled owned-group RSS, not a kernel-enforced hard memory limit.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path

from scripts.analysis import supervise_demand_mix as s

THREAD_ENV = ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMBA_NUM_THREADS', 'NUMEXPR_NUM_THREADS']
TABLES = ['replicas', 'summary', 'paired_policy', 'paired_sensitivity', 'paired_advantage',
          'arrival_funnel', 'taker_flows', 'maker_by_taker', 'demand_diagnostics']


def _driver():
    from scripts.analysis import elastic_demand
    return elastic_demand


def run_campaign(config_path, output, execution, resume=False, *, allow_technical=False,
                 sample_seconds=15., min_available_bytes=2*1024**3, min_disk_bytes=20*1024**3,
                 compute_seconds=8*3600, verify_seconds=4*3600, max_rss_bytes=8*1024**3):
    """Supervise each phase once, freezing identities; resume needs a new execution root."""
    e = _driver()
    config_path, output, execution = map(lambda p: Path(p).resolve(), (config_path, output, execution))
    # Importing YAML independently also permits isolated envelope tests without science imports.
    import yaml
    c = yaml.safe_load(config_path.read_text())
    origin = e.validate_design(c)
    jobs = e.plan(c)
    long = c['scope'] == 'long_13000_3000_v1'
    technical = (allow_technical and c['scope'] == 'technical_smoke' and len(jobs) == 9
                 and 2 <= c['blocks'] <= 8 and c['start_block'] == 1 and c['seeds'] == [1109]
                 and c['workers'] in [1, 2])
    if not ((long and (c['blocks'], c['start_block'], c['workers']) == (13000, 3000, 10)
             and c['seeds'] == [1201, 1202, 1203] and len(jobs) == 21) or technical):
        raise ValueError('Supervisor requires exact authorized long design; technical API opt-in only')
    if output == execution or output in execution.parents or execution in output.parents:
        raise ValueError('Science and execution roots must be disjoint')
    if (sample_seconds <= 0 or compute_seconds <= 0 or verify_seconds <= 0
            or min_available_bytes < 0 or min_disk_bytes < 0
            or (max_rss_bytes is not None and max_rss_bytes <= 0)):
        raise ValueError('Invalid resource bounds')
    if execution.exists() or (output.exists() and not resume):
        raise FileExistsError(execution if execution.exists() else output)
    evidence = e.historical_inputs(origin)[3]
    producers = e._producer_hashes()
    if resume:
        if not output.exists():
            raise FileNotFoundError(output)
        e._context(output, c)
    helpers = {str(Path(p).resolve()): s.sha(Path(p)) for p in [__file__, s.__file__]}
    config_hash = s.sha(config_path)
    execution.mkdir(parents=True, exist_ok=False)
    for source, target in [(config_path, 'config_snapshot.yml'), (__file__, 'supervisor_snapshot.py'),
                           (s.__file__, 'helper_snapshot.py')]:
        shutil.copyfile(source, execution/target)
    record: dict = dict(status='running', design=c, config_sha256=config_hash, source_hashes=producers,
        supervisor_hashes=helpers, historical=evidence, output=str(output), resume=resume,
        executable=sys.executable, python=sys.version, expected_jobs=len(jobs),
        bounds=dict(sample_seconds=sample_seconds, min_available_bytes=min_available_bytes,
                    min_disk_bytes=min_disk_bytes, compute_seconds=compute_seconds,
                    verify_seconds=verify_seconds, max_rss_bytes=max_rss_bytes))
    s.atomic_json(execution/'campaign.json', record)

    def identity():
        if (s.sha(config_path) != config_hash or e._producer_hashes() != producers
                or any(s.sha(Path(p)) != digest for p, digest in helpers.items())
                or e.historical_inputs(origin)[3] != evidence):
            raise ValueError('Config, producer, supervisor/helper or historical drift')

    def phase(name, extra, seconds):
        identity()
        started, first = time.monotonic(), True
        def probe():
            nonlocal first
            if not first and time.monotonic()-started > seconds:
                raise TimeoutError(name+' phase deadline exceeded')
            first = False
            status_path = execution/name/'status.json'
            if max_rss_bytes is not None and status_path.exists():
                pid = json.loads(status_path.read_text()).get('child_pid')
                if type(pid) is int and sum(p['rss_bytes'] for p in s.owned_processes(pid)) > max_rss_bytes:
                    raise MemoryError(name+' aggregate owned-group RSS limit exceeded')
            return s.resources(e.ROOT)
        # The shared helper sanitizes PYTHONPATH/HOME and caps four libraries;
        # set all five here as well, restoring the caller's environment on failure.
        previous_env = {key: os.environ.get(key) for key in THREAD_ENV}
        try:
            os.environ.update({key: '1' for key in THREAD_ENV})
            result = s.supervise([sys.executable, '-E', '-m', 'scripts.analysis.elastic_demand',
                '--config', str(config_path), '--output', str(output)]+extra,
                cwd=e.ROOT, output=execution/name, sample_seconds=sample_seconds,
                min_available_bytes=min_available_bytes, min_disk_bytes=min_disk_bytes,
                resource_probe=probe)
        finally:
            for key, value in previous_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        record[name] = result
        s.atomic_json(execution/'campaign.json', record)
        if result['status'] != 'completed':
            raise RuntimeError(name+' failed: '+str(result.get('failure')))
        identity()

    def interrupted(signum, frame):
        raise KeyboardInterrupt('Supervisor signal '+str(signum))

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        identity()
        phase('compute', ['--resume'] if resume else [], compute_seconds)
        before = s.inventory(output)
        verification_hash = s.sha(output/'verification.json')
        phase('verify', ['--verify'], verify_seconds)
        if before != s.inventory(output):
            raise ValueError('Read-only verification changed scientific bundle hash/mtime')
        result = json.loads((output/'verification.json').read_text())
        # The read-only child actually calls e.verify; authenticate its returned
        # JSON, not just its exit code or the compute-produced record.
        verified = json.loads((execution/'verify/child.log').read_text())
        e._context(output, c)
        e._matrix(output, c)
        for job in jobs:
            marker = json.loads((e._home(output, job)/'complete.json').read_text())
            if marker['job'] != job or marker['source_hashes'] != producers or marker['contract'] != e.CONTRACT:
                raise ValueError('Final cell identity mismatch')
        if (result != verified or result['contract'] != e.CONTRACT or result['scope'] != c['scope']
                or result['runs'] != len(jobs) or result['replica_rows'] != len(jobs)*12
                or result.get('long_campaign_run') is not long
                or any(result.get(k) is not True for k in ['no_refit', 'accounting_verified',
                    'source_and_controls_verified', 'static_1bps_invariant',
                    'common_market_smart_arrivals_lp_counts_initial_draws'])
                or s.sha(output/'verification.json') != verification_hash):
            raise ValueError('Unauthenticated verification record')
        tables = {}
        # e.verify reconstructs and compares every row; do not transplant A07's
        # summary cardinalities into the deduplicated A06b long design.
        for name in TABLES:
            path = output/(name+'.csv')
            with path.open() as stream:
                count = sum(1 for _ in csv.DictReader(stream))
            tables[name] = dict(rows=count, sha256=s.sha(path))
        if tables['replicas']['rows'] != result['replica_rows']:
            raise ValueError('Final replica table row count mismatch')
        identity()
        record.update(status='completed_verified_not_economic_reviewed', result=result, tables=tables,
            verification_sha256=verification_hash, manifest_sha256=s.sha(output/'manifest.json'),
            readonly_unchanged_files=len(before), finished_time=time.time())
        s.atomic_json(execution/'campaign.json', record)
        return record
    except BaseException as exc:
        record.update(status='failed_or_interrupted', error=type(exc).__name__+': '+str(exc),
                      finished_time=time.time())
        s.atomic_json(execution/'campaign.json', record)
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['config', 'output', 'execution']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run_campaign(args.config, args.output, args.execution, args.resume), indent=2))


if __name__ == '__main__':
    main()
