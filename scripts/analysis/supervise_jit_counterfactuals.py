"""Persistent A07 compute -> read-only verify, no retry or economic promotion.

CLI accepts only the separately authorized long design. Tests may explicitly use
run_campaign(..., allow_technical=True) for 2..16 blocks, never the T200 pilot.
Telemetry/snapshots live outside science. Atomic records are not power-loss guarantees.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import signal
import sys
import time
from pathlib import Path

from scripts.analysis import jit_counterfactuals as j
from scripts.analysis import supervise_demand_mix as s

ROOT = j.ROOT


def run_campaign(config_path, output, execution, resume=False, *, allow_technical=False,
                 sample_seconds=15., min_available_bytes=2*1024**3, min_disk_bytes=20*1024**3,
                 compute_seconds=8*3600, verify_seconds=4*3600, max_rss_bytes=6*1024**3):
    """Freeze identities, supervise once per phase; explicit resume needs a new execution root.

    RSS is sampled aggregate owned-group RSS (not a hard kernel limit); the
    default cap is 6 GiB. Deadlines include phase startup and polling delay.
    """
    config_path, output, execution = map(lambda p: Path(p).resolve(), (config_path, output, execution))
    c = j.yaml.safe_load(config_path.read_text())
    origin = j.validate_design(c)
    if c['scope'] != 'long_13000_3000_v1' and not (allow_technical and c['scope'] == 'technical_smoke'):
        raise ValueError('Supervisor requires authorized long design; technical API opt-in only')
    if output == execution or output in execution.parents or execution in output.parents:
        raise ValueError('Science and execution roots must be disjoint')
    if (sample_seconds <= 0 or compute_seconds <= 0 or verify_seconds <= 0
            or min_available_bytes < 0 or min_disk_bytes < 0
            or (max_rss_bytes is not None and max_rss_bytes <= 0)):
        raise ValueError('Invalid resource bounds')
    if execution.exists() or (output.exists() and not resume):
        raise FileExistsError(execution if execution.exists() else output)
    evidence = j.historical_inputs(origin)[3]
    producers = j._producer_hashes()
    if resume:
        if not output.exists():
            raise FileNotFoundError(output)
        j._context(output, c)  # Authenticate existing provenance before a second dispatch.
    helpers = {str(Path(p).resolve()): s.sha(Path(p)) for p in [__file__, s.__file__]}
    config_hash = s.sha(config_path)
    execution.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config_path, execution/'config_snapshot.yml')
    shutil.copyfile(__file__, execution/'supervisor_snapshot.py')
    shutil.copyfile(s.__file__, execution/'helper_snapshot.py')
    record: dict = dict(status='running', design=c, config_sha256=config_hash, source_hashes=producers,
                  supervisor_hashes=helpers, historical=evidence, output=str(output), resume=resume,
                  executable=sys.executable, python=sys.version, expected_jobs=len(j.plan(c)),
                  bounds=dict(sample_seconds=sample_seconds, min_available_bytes=min_available_bytes,
                              min_disk_bytes=min_disk_bytes, compute_seconds=compute_seconds,
                              verify_seconds=verify_seconds, max_rss_bytes=max_rss_bytes))
    s.atomic_json(execution/'campaign.json', record)

    def identity():
        if (s.sha(config_path) != config_hash or j._producer_hashes() != producers
                or any(s.sha(Path(p)) != digest for p, digest in helpers.items())):
            raise ValueError('Config, producer or supervisor/helper drift')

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
            return s.resources(ROOT)
        result = s.supervise([sys.executable, '-m', 'scripts.analysis.jit_counterfactuals',
                             '--config', str(config_path), '--output', str(output)]+extra,
                            cwd=ROOT, output=execution/name, sample_seconds=sample_seconds,
                            min_available_bytes=min_available_bytes, min_disk_bytes=min_disk_bytes,
                            resource_probe=probe)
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
        jobs = j.plan(c)
        j._matrix(output, c)
        for job in jobs:
            marker = json.loads((j._home(output, job)/'complete.json').read_text())
            if marker['job'] != job or marker['source_hashes'] != producers or marker['contract'] != j.CONTRACT:
                raise ValueError('Final cell identity mismatch')
        if (result['contract'] != j.CONTRACT or result['runs'] != len(jobs)
                or result['replica_rows'] != len(jobs)*12
                or any(result.get(k) is not True for k in ['no_refit', 'accounting_verified',
                       'source_and_controls_verified', 'cross_environment_exogenous_coupling'])
                or s.sha(output/'verification.json') != verification_hash):
            raise ValueError('Unauthenticated verification record')
        n = len(jobs)
        funnel_rows = sum(len(json.loads((j._home(output, job)/'funnel.json').read_text())) for job in jobs)
        expected = dict(replicas=n*12, summary=360, paired_policy=240, paired_jit=180,
                        erosion_replicas=12*len(c['seeds']), erosion_summary=12,
                        arrival_funnel=funnel_rows, taker_flows=n*6, maker_by_taker=n*24, jit_support=n)
        tables = {}
        for name, count in expected.items():
            path = output/(name+'.csv')
            with path.open() as stream:
                actual = sum(1 for _ in csv.DictReader(stream))
            if actual != count:
                raise ValueError('Final table row count mismatch: '+name)
            tables[name] = dict(rows=actual, sha256=s.sha(path))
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
