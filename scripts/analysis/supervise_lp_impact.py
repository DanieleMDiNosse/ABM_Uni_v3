"""Authorized long A08 then A09: sequential compute and independent read-only verify.

CLI: python -m scripts.analysis.supervise_lp_impact --execution NEW_ROOT
No resume, retry, economic promotion, or scientific execution on import.
Resource caps are sampled owned-process-group RSS, not kernel hard limits.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

import yaml

from scripts.analysis import supervise_demand_mix as s
from scripts.analysis import supervise_elastic_demand as elastic

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = dict(A08='configs/experiments/jedc_A08_lp_composition_long_v1.yml',
               A09='configs/experiments/jedc_A09_impact_long_v1.yml')
OUTPUTS = dict(A08='abm_results/scenarios/jedc_revision_A08_lp_composition/long_13000_3000_10workers_v1',
               A09='abm_results/scenarios/jedc_revision_A09_impact/long_13000_3000_10workers_v1')
MODULES = dict(A08='lp_composition', A09='impact_ablation')
TABLES = dict(A08=['replicas.csv','summary.csv','paired.csv','arrival_funnel.csv','initial_conditions.csv'],
              A09=['replicas.csv','summary.csv','paired.csv','arrival_funnel.csv','initial_conditions.csv',
                   'per_seed_differences.csv','price_differences.csv'])


def _drivers():
    from scripts.analysis import lp_composition, impact_ablation
    return lp_composition, impact_ablation


def _command(name, config, output, verify):
    return ['nice', '-n', '10', sys.executable, '-E', '-m',
            'scripts.analysis.'+MODULES[name], '--config', str(config), '--output', str(output)] + (
                ['--verify'] if verify else [])


def _freeze(execution, campaigns, helpers):
    """Freeze both preflights/configs and the separate supervisor closure before dispatch."""
    for name, campaign in campaigns.items():
        home = execution/name
        home.mkdir()
        shutil.copyfile(campaign['config'], home/'config_snapshot.yml')
        s.atomic_json(home/'preflight.json', campaign['preflight'])
        for rel, digest in campaign['preflight']['source_hashes'].items():
            source = ROOT/rel
            target = home/'source_snapshot'/rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if s.sha(target) != digest:
                raise ValueError('Producer drift during supervisor snapshot')
    for path, digest in helpers.items():
        target = execution/'supervisor_snapshot'/Path(path).name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, target)
        if s.sha(target) != digest:
            raise ValueError('Supervisor drift during snapshot')


def _audit(name, driver, campaign, verification_log):
    """Authenticate final matrix and actual tables after native read-only verifier exits zero."""
    output = Path(campaign['output'])
    c, pre = campaign['design'], campaign['preflight']
    manifest = json.loads((output/'manifest.json').read_text())
    for key, expected in [('design',c), ('source_hashes',pre['source_hashes']),
                          ('historical',pre['historical']), ('jobs',pre['jobs']), ('frozen',pre['frozen'])]:
        if manifest[key] != expected:
            raise ValueError('Final manifest identity mismatch: '+key)
    for directory, hashes in [('source_snapshot',pre['source_hashes']),
                              ('historical',pre['historical']['artifact_hashes'])]:
        for rel, digest in hashes.items():
            if s.sha(output/directory/rel) != digest:
                raise ValueError('Final snapshot mismatch: '+rel)
    wanted = {driver._home(output,job)/'complete.json' for job in pre['jobs']}
    if set(output.glob('runs/**/complete.json')) != wanted:
        raise ValueError('Final matrix mismatch')
    result = json.loads((output/'verification.json').read_text())
    if (json.loads(verification_log.read_text()) != result or result['contract'] != driver.CONTRACT
            or result['runs'] != pre['runs'] or result['scope'] != c['scope']+'_not_economic_closure'
            or any(result.get(key) is not True for key in ['no_refit','accounting_verified'])):
        raise ValueError('Unauthenticated native verification')
    tables = {}
    for name in TABLES[name]:
        path = output/name
        with path.open() as stream:
            count = sum(1 for _ in csv.DictReader(stream))
        tables[name] = dict(rows=count, sha256=s.sha(path))
    return dict(result=result, tables=tables, actual_jobs=len(wanted),
                manifest_sha256=s.sha(output/'manifest.json'),
                verification_sha256=s.sha(output/'verification.json'))


def run_campaign(execution, *, sample_seconds=15., min_available_bytes=2*1024**3,
                 min_disk_bytes=20*1024**3, max_rss_bytes=7*1024**3,
                 compute_seconds=None, verify_seconds=6*3600):
    """Validate both complete designs before any launch; supervise four serial stages."""
    compute_seconds = dict(A08=12*3600, A09=8*3600) if compute_seconds is None else compute_seconds
    if (set(compute_seconds) != {'A08','A09'} or any(v<=0 for v in compute_seconds.values())
            or min(sample_seconds,verify_seconds,max_rss_bytes)<=0
            or min(min_available_bytes,min_disk_bytes)<0):
        raise ValueError('Invalid resource bounds')
    execution = Path(execution).resolve()
    outputs = {name:(ROOT/path).resolve() for name,path in OUTPUTS.items()}
    roots = [execution,*outputs.values()]
    for index, root in enumerate(roots):
        if root.exists():
            raise FileExistsError(root)
        if any(root == other or root in other.parents or other in root.parents for other in roots[index+1:]):
            raise ValueError('Execution and scientific roots must be disjoint')
    campaigns = {}
    drivers = dict(zip(CONFIGS,_drivers()))
    for name in CONFIGS:
        config = (ROOT/CONFIGS[name]).resolve()
        c = yaml.safe_load(config.read_text())
        driver = drivers[name]
        driver.validate_design(c)
        jobs = driver.plan(c)
        seeds = [1501,1502,1503] if name=='A08' else [1601,1602,1603]
        expected = 30 if name=='A08' else 12
        if (c['scope'] != 'long_13000_3000_v1' or c['seeds'] != seeds
                or (c['blocks'],c['start_block'],c['workers']) != (13000,3000,10)
                or len(jobs) != expected or len({json.dumps(j,sort_keys=True) for j in jobs}) != expected):
            raise ValueError('Require exact authorized long '+name+' matrix')
        pre = driver.preflight(c,outputs[name])
        if pre['jobs'] != jobs or pre['runs'] != expected or pre['source_hashes'] != driver.source_hashes():
            raise ValueError('Preflight matrix/source mismatch')
        campaigns[name] = dict(config=str(config), config_sha256=s.sha(config), design=c,
                               output=str(outputs[name]), preflight=pre, status='pending')
    initial = s.resources(ROOT)
    if initial['mem_available_bytes'] < min_available_bytes or initial['disk_free_bytes'] < min_disk_bytes:
        raise RuntimeError('Insufficient resource headroom before dispatch')
    helpers = {str(Path(path).resolve()):s.sha(Path(path)) for path in [__file__,s.__file__,elastic.__file__]}
    record = dict(status='running', expected_jobs=42, campaigns=campaigns, supervisor_hashes=helpers,
                  starting_resources=initial, executable=sys.executable, python=sys.version,
                  bounds=dict(compute_seconds=compute_seconds,verify_seconds=verify_seconds,
                              sample_seconds=sample_seconds,min_available_bytes=min_available_bytes,
                              min_disk_bytes=min_disk_bytes,max_rss_bytes=max_rss_bytes))
    execution.mkdir(parents=True,exist_ok=False)

    def identity():
        # Check ALL queued campaigns on EVERY launch, not only the active producer.
        for name, campaign in campaigns.items():
            pre = campaign['preflight']
            if (s.sha(Path(campaign['config'])) != campaign['config_sha256']
                    or drivers[name].source_hashes() != pre['source_hashes']
                    or any(s.sha(ROOT/rel) != digest for rel,digest in pre['source_hashes'].items())
                    or any(s.sha(ROOT/rel) != digest for rel,digest in pre['historical']['artifact_hashes'].items())):
                raise ValueError('Config, producer or historical drift: '+name)
        if any(s.sha(Path(path)) != digest for path,digest in helpers.items()):
            raise ValueError('Supervisor/helper drift')

    def phase(name, verify):
        identity()
        stage = 'verify' if verify else 'compute'
        seconds = verify_seconds if verify else compute_seconds[name]
        stage_root = execution/name/stage
        started = time.monotonic()
        def probe():
            if time.monotonic()-started > seconds:
                raise TimeoutError(name+' '+stage+' phase deadline exceeded')
            status = stage_root/'status.json'
            if status.exists():
                pid = json.loads(status.read_text()).get('child_pid')
                if type(pid) is int and sum(p['rss_bytes'] for p in s.owned_processes(pid)) > max_rss_bytes:
                    raise MemoryError(name+' '+stage+' aggregate owned-group RSS limit exceeded')
            return s.resources(ROOT)
        campaign = campaigns[name]
        campaign['status'] = stage
        s.atomic_json(execution/'campaign.json',record)
        previous_env = {key:os.environ.get(key) for key in elastic.THREAD_ENV}
        try:
            os.environ.update({key:'1' for key in elastic.THREAD_ENV})
            result = s.supervise(_command(name,Path(campaign['config']),outputs[name],verify),
                cwd=ROOT, output=stage_root, sample_seconds=sample_seconds,
                min_available_bytes=min_available_bytes,min_disk_bytes=min_disk_bytes,resource_probe=probe)
        finally:
            for key,value in previous_env.items():
                if value is None:
                    os.environ.pop(key,None)
                else:
                    os.environ[key] = value
        campaign[stage] = result
        s.atomic_json(execution/'campaign.json',record)
        if result['status'] != 'completed':
            raise RuntimeError(name+' '+stage+' failed: '+str(result.get('failure')))
        identity()

    def interrupted(signum, frame):
        raise KeyboardInterrupt('Supervisor signal '+str(signum))

    previous = signal.signal(signal.SIGTERM,interrupted)
    try:
        _freeze(execution,campaigns,helpers)
        identity()
        s.atomic_json(execution/'campaign.json',record)
        for name in CONFIGS:
            phase(name,False)  # native runner already performs its internal verifier
            before = s.inventory(outputs[name])
            phase(name,True)  # separate time budget, no total-campaign timeout
            if before != s.inventory(outputs[name]):
                raise ValueError('Read-only verification changed scientific bundle hash/mtime')
            campaigns[name].update(_audit(name,drivers[name],campaigns[name],execution/name/'verify/child.log'))
            campaigns[name].update(status='completed_verified_not_economic_reviewed',readonly_unchanged_files=len(before))
            identity()
            s.atomic_json(execution/'campaign.json',record)
        record.update(status='completed_verified_not_economic_reviewed',finished_time=time.time())
        s.atomic_json(execution/'campaign.json',record)
        return record
    except BaseException as exc:
        record.update(status='failed_or_interrupted',error=type(exc).__name__+': '+str(exc),finished_time=time.time())
        s.atomic_json(execution/'campaign.json',record)
        raise
    finally:
        signal.signal(signal.SIGTERM,previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execution',required=True,type=Path)
    args = parser.parse_args()
    print(json.dumps(run_campaign(args.execution),indent=2))


if __name__ == '__main__':
    main()
