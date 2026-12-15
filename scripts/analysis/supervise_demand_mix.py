"""Persistent A06 compute -> read-only verify envelope with resource telemetry.

Telemetry is outside scientific bundles. A resource floor stops the owned child
process group, preserves attempts and never promotes partial work to verified.
No automatic retry or wall-time extrapolation is used as a completion criterion.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix+'.pending')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def resources(cwd):
    values = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        if key in {'MemAvailable', 'SwapTotal', 'SwapFree'}:
            values[key] = int(value.split()[0])*1024
    return dict(mem_available_bytes=values['MemAvailable'],
                swap_used_bytes=values['SwapTotal']-values['SwapFree'],
                disk_free_bytes=shutil.disk_usage(cwd).free)


def owned_processes(group):
    """Sample only the supervised group; sampled high-water totals are lower bounds."""
    result = []
    for directory in Path('/proc').iterdir():
        if not directory.name.isdigit():
            continue
        try:
            fields = (directory/'stat').read_text().split(') ', 1)[1].split()
            if int(fields[2]) != group:
                continue
            status = {}
            for line in (directory/'status').read_text().splitlines():
                key, value = line.split(':', 1)
                if key in {'VmRSS', 'VmHWM'}:
                    status[key] = int(value.split()[0])*1024
            result.append(dict(pid=int(directory.name), state=fields[0],
                               cpu_ticks=int(fields[11])+int(fields[12]),
                               rss_bytes=status.get('VmRSS', 0), hwm_bytes=status.get('VmHWM', 0)))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return result


def stop_group(child):
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    # The coordinator can exit before its workers: always reap the owned group.
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait(timeout=5)


def supervise(command, *, cwd, output, sample_seconds=15., min_available_bytes=1536*1024**2,
              min_disk_bytes=10*1024**3, resource_probe=None):
    """Run one real child, sample resources, preserve exit/logs, refuse reused output."""
    output, cwd = Path(output), Path(cwd)
    output.mkdir(parents=True, exist_ok=False)
    probe = resource_probe or (lambda: resources(cwd))
    initial = probe()
    if (initial['mem_available_bytes'] < min_available_bytes
            or initial['disk_free_bytes'] < min_disk_bytes):
        atomic_json(output/'status.json', dict(status='failed', failure='preflight_resource_floor',
                                               initial_resources=initial, child_pid=None))
        raise RuntimeError('Insufficient resource headroom before dispatch')
    start = time.monotonic()
    env = {k: v for k, v in os.environ.items() if k not in {'PYTHONPATH', 'PYTHONHOME'}}
    env.update({key: '1' for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                                   'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']})
    failure, peak = None, 0
    with (output/'child.log').open('x') as log, (output/'samples.jsonl').open('x') as samples:
        child = subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        base = dict(command=command, child_pid=child.pid, supervisor_pid=os.getpid(),
                    start_time=time.time(), min_available_bytes=min_available_bytes,
                    min_disk_bytes=min_disk_bytes)
        try:
            while True:
                current = probe()
                processes = owned_processes(child.pid)
                peak = max(peak, sum(row['rss_bytes'] for row in processes))
                sample = dict(elapsed_seconds=time.monotonic()-start, **current, processes=processes)
                samples.write(json.dumps(sample)+'\n')
                samples.flush()
                atomic_json(output/'status.json', base | dict(status='running', latest_sample=sample,
                                                              sampled_peak_group_rss_bytes=peak))
                if child.poll() is not None:
                    break
                if current['mem_available_bytes'] < min_available_bytes:
                    failure = 'available_memory_floor'
                elif current['disk_free_bytes'] < min_disk_bytes:
                    failure = 'disk_free_floor'
                if failure:
                    stop_group(child)
                    break
                time.sleep(sample_seconds)
        except BaseException:
            failure = 'supervisor_interrupted'
            stop_group(child)
            raise
        finally:
            if child.poll() is None:
                stop_group(child)
            # A reaped coordinator is not proof its process group is quiescent.
            # Allow brief normal teardown; live descendants then fail the stage.
            deadline = time.monotonic()+.5
            while True:
                live = [row for row in owned_processes(child.pid) if row['state'] not in {'Z', 'X'}]
                if not live or time.monotonic() >= deadline:
                    break
                time.sleep(.01)
            if live:
                failure = failure or 'orphaned_descendants'
                stop_group(child)
            result = base | dict(status='completed' if child.returncode == 0 and not failure else 'failed',
                                 exit_code=child.returncode, failure=failure,
                                 elapsed_seconds=time.monotonic()-start,
                                 sampled_peak_group_rss_bytes=peak)
            atomic_json(output/'status.json', result)
    return result


def inventory(root):
    return {str(path.relative_to(root)): (sha(path), path.stat().st_mtime_ns)
            for path in root.rglob('*') if path.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execution', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    from scripts.analysis import demand_mix as d
    config = d.yaml.safe_load(args.config.read_text())
    origin = d.validate_design(config)
    frozen, _, _ = d.baseline_inputs(origin)
    output, execution = args.output.resolve(), args.execution.resolve()
    if output.exists() and not args.resume:
        raise FileExistsError(output)
    execution.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, execution/'config_snapshot.yml')
    shutil.copyfile(__file__, execution/'supervisor_snapshot.py')
    hashes = {key: sha(ROOT/key) for key in sorted(d._sources(config))}
    identity = dict(design=config, source_hashes=hashes, config_sha256=sha(args.config),
                    launcher_sha256=sha(Path(__file__)),
                    python=sys.version, executable=sys.executable, numpy=d.b.np.__version__,
                    git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    expected_jobs=len(d.plan(config, frozen)), output=str(output),
                    starting_resources=resources(ROOT), status='running', resume=args.resume)
    atomic_json(execution/'campaign.json', identity)
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt('Supervisor terminated')
    signal.signal(signal.SIGTERM, interrupted)
    command = ['/usr/bin/time', '-v', sys.executable, '-m', 'scripts.analysis.demand_mix',
               '--config', str(args.config.resolve()), '--output', str(output)]
    try:
        compute = supervise(command+(['--resume'] if args.resume else []), cwd=ROOT,
                            output=execution/'compute')
        if compute['status'] != 'completed':
            raise RuntimeError('Compute failed; inspect compute/status.json and child.log')
        before = inventory(output)
        verification = supervise(command+['--verify'], cwd=ROOT, output=execution/'verify')
        if verification['status'] != 'completed':
            raise RuntimeError('Read-only verification failed')
        if before != inventory(output):
            raise ValueError('Verification changed scientific bundle')
        if (sha(args.config) != identity['config_sha256']
                or sha(Path(__file__)) != identity['launcher_sha256']
                or any(sha(ROOT/key) != value for key, value in hashes.items())):
            raise ValueError('Config or source drift during campaign')
        markers = sorted(output.glob('runs/*/*/*/seed*/complete.json'))
        if len(markers) != identity['expected_jobs']:
            raise ValueError('Incomplete final matrix')
        tables = {}
        for name in ['replicas', 'summary', 'paired_policy', 'paired_mix', 'arrival_funnel', 'taker_flows']:
            path = output/(name+'.csv')
            with path.open() as stream:
                count = sum(1 for _ in csv.DictReader(stream))
            tables[name] = dict(rows=count, sha256=sha(path))
        result = json.loads((output/'verification.json').read_text())
        identity.update(status='completed_verified_not_reviewed', result=result, tables=tables,
                        manifest_sha256=sha(output/'manifest.json'), readonly_unchanged_files=len(before),
                        compute=compute, verify=verification, finished_time=time.time())
        atomic_json(execution/'campaign.json', identity)
        print(json.dumps(identity, indent=2), flush=True)
    except BaseException as exc:
        identity.update(status='failed_or_interrupted', error=type(exc).__name__+': '+str(exc),
                        finished_time=time.time())
        atomic_json(execution/'campaign.json', identity)
        raise


if __name__ == '__main__':
    main()
