"""P1 12-worker resource commissioning and process-group supervision.

Implements the plan's bounded 36-trajectory commissioning phase (12 fixed
profiles on technical seeds 23001-23012: 24 runs at T40 for 1w vs 12w
equivalence + controlled-interruption resume, and 12 runs at T1500/start300 at
12 workers for memory, wall-time, and disk telemetry).

Reuses revision_design, revision_evidence, and revision_campaign primitives
without mutating any frozen P0 driver or legacy campaign guard. Commissioning
trajectories are technical resource checks, never economic evidence or linear
extrapolations to T13000.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from copy import deepcopy
from pathlib import Path

import yaml

from scripts.analysis import benchmark_fees as b
from scripts.analysis import revision_campaign as campaign
from scripts.analysis import revision_design as design
from scripts.analysis import revision_evidence as evidence
from scripts.analysis.demand_mix import mix_rates

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = 'revision_feller_p1_commissioning_v1'
COMMISSIONING_SEEDS = list(range(23001, 23013))
MAX_BLOCKS = 1500
DEFAULT_SCENARIO = 'configs/scenarios/jedc_revision_feller_v1.yml'
FIELDS = {'schema_version', 'contract', 'source_scenario', 'blocks', 'start_block', 'workers', 'seeds'}
RSS_CAVEAT = 'summed_group_rss_may_double_count_shared_pages_not_pss_and_sampled_lower_bound'

PROFILE_SPECS = (
    dict(profile_id='p01_model0_toxicity', model='Model0', policy='toxicity', q=0.5,
         sensitivity='zero', jit='off', passive_share=1.0, impact_scale=1.0,
         commissioning_only_not_estimated_matched=False),
    dict(profile_id='p02_model1_toxicity', model='Model1', policy='toxicity', q=0.5,
         sensitivity='zero', jit='off', passive_share=0.5, impact_scale=1.0,
         commissioning_only_not_estimated_matched=False),
    dict(profile_id='p03_model1_volatility_dex', model='Model1', policy='volatility_dex', q=0.5,
         sensitivity='zero', jit='off', passive_share=0.5, impact_scale=1.0,
         commissioning_only_not_estimated_matched=False),
    dict(profile_id='p04_model1_volatility_cex', model='Model1', policy='volatility_cex', q=0.5,
         sensitivity='zero', jit='off', passive_share=0.5, impact_scale=1.0,
         commissioning_only_not_estimated_matched=False),
    dict(profile_id='p05_model1_static_1bps', model='Model1', policy='static_1bps', q=0.5,
         sensitivity='zero', jit='off', passive_share=0.5, impact_scale=1.0,
         commissioning_only_not_estimated_matched=False),
    dict(profile_id='p06_model1_static_100bps', model='Model1', policy='static_100bps', q=0.5,
         sensitivity='zero', jit='off', passive_share=0.5, impact_scale=1.0,
         commissioning_only_not_estimated_matched=False),
    dict(profile_id='p07_model1_jit_toxicity', model='Model1', policy='toxicity', q=0.5,
         sensitivity='zero', jit='on', passive_share=0.5, impact_scale=1.0,
         commissioning_only_not_estimated_matched=False),
    dict(profile_id='p08_model1_jit_static_5bps', model='Model1', policy='static_5bps', q=0.5,
         sensitivity='zero', jit='on', passive_share=0.5, impact_scale=1.0,
         commissioning_only_not_estimated_matched=True),
    dict(profile_id='p09_model1_elastic_moderate_toxicity', model='Model1', policy='toxicity', q=0.5,
         sensitivity='moderate', jit='off', passive_share=0.5, impact_scale=1.0,
         commissioning_only_not_estimated_matched=False),
    dict(profile_id='p10_model1_elastic_strong_toxicity', model='Model1', policy='toxicity', q=0.5,
         sensitivity='strong', jit='off', passive_share=0.5, impact_scale=1.0,
         commissioning_only_not_estimated_matched=False),
    dict(profile_id='p11_model1_active80_toxicity', model='Model1', policy='toxicity', q=0.5,
         sensitivity='zero', jit='off', passive_share=0.2, impact_scale=1.0,
         commissioning_only_not_estimated_matched=False),
    dict(profile_id='p12_model1_impact0_toxicity', model='Model1', policy='toxicity', q=0.5,
         sensitivity='zero', jit='off', passive_share=0.5, impact_scale=0.0,
         commissioning_only_not_estimated_matched=False),
)


def make_config(*, blocks, start_block, workers, seeds=None, source_scenario=DEFAULT_SCENARIO):
    return dict(
        schema_version=1,
        contract=CONTRACT,
        source_scenario=source_scenario,
        blocks=blocks,
        start_block=start_block,
        workers=workers,
        seeds=list(COMMISSIONING_SEEDS if seeds is None else seeds),
    )


def validate_config(c) -> Path:
    """Validate bounded commissioning config and forbid production seeds/horizons."""
    if (not isinstance(c, dict) or set(c) != FIELDS or type(c['schema_version']) is not int
            or c['schema_version'] != 1 or c['contract'] != CONTRACT):
        raise ValueError('Require exact P1 commissioning schema fields')
    for key in ('blocks', 'start_block', 'workers'):
        if type(c[key]) is not int:
            raise ValueError('Require integer commissioning field: ' + key)
    if not 2 <= c['blocks'] <= MAX_BLOCKS:
        raise ValueError(f'Commissioning blocks must lie in [2, {MAX_BLOCKS}]')
    if not 1 <= c['start_block'] < c['blocks']:
        raise ValueError('Commissioning start_block must lie in [1, blocks)')
    if not 1 <= c['workers'] <= 12:
        raise ValueError('Commissioning workers must lie in [1, 12]')
    seeds = c['seeds']
    if (not isinstance(seeds, list) or len(seeds) != len(PROFILE_SPECS)
            or any(type(s) is not int or s < 0 for s in seeds)
            or len(set(seeds)) != len(PROFILE_SPECS)):
        raise ValueError('Require 12 unique nonnegative integer commissioning seeds')
    forbidden = set(design.CALIBRATION_SEEDS + design.EVALUATION_SEEDS)
    if set(seeds) & forbidden:
        raise ValueError('Commissioning seeds must be disjoint from production seeds')
    scenario = design._scenario(c)
    _, base = design.load_simulation_parameters(scenario, design.simulate)
    design._check_base(base)
    return scenario


def load_commissioning_base(c):
    """Resolve effective simulation parameters and literal bootstrap seed LP count."""
    scenario = validate_config(c)
    _, base = design.load_simulation_parameters(scenario, design.simulate)
    adapter = dict(
        schema_version=1,
        contract=design.CONTRACT,
        scope='technical_smoke',
        source_scenario=c['source_scenario'],
        models=list(design.MODELS),
        dynamic_policies=list(design.DYNAMICS),
        static_bps=list(design.STATIC_BPS),
        calibration_seeds=[990001, 990002],
        evaluation_seeds=list(range(990101, 990111)),
        blocks=2,
        start_block=1,
        workers=1,
    )
    _, seed_count = design.load_base(adapter)
    return base, seed_count


def commissioning_profiles(c):
    """Return the exact 12 P1 commissioning profiles with canonical job specs."""
    validate_config(c)
    profiles = []
    for spec, seed in zip(PROFILE_SPECS, c['seeds']):
        if spec['sensitivity'] != 'zero' and spec['policy'] == 'static_100bps':
            raise ValueError('A06b commissioning profile must not use static_100bps')
        job = dict(
            split='commissioning',
            model=spec['model'],
            q=spec['q'],
            policy=spec['policy'],
            seed=seed,
            sensitivity=spec['sensitivity'],
            jit=spec['jit'],
            passive_share=spec['passive_share'],
            impact_scale=spec['impact_scale'],
        )
        profiles.append(dict(
            profile_id=spec['profile_id'],
            job=job,
            job_id=campaign.digest(job),
            commissioning_only_not_estimated_matched=spec['commissioning_only_not_estimated_matched'],
        ))
    return profiles


def commissioning_parameters(c, base, job):
    """Build complete simulate inputs matching revision_design.parameters semantics."""
    validate_config(c)
    if job['seed'] not in c['seeds']:
        raise ValueError('Job seed outside commissioning seed list')
    policy = job['policy']
    if policy.startswith('static_'):
        overrides = b.static_overrides(int(policy[7:-3]))
    else:
        overrides = dict(fee_mode=policy)
    overrides.update(
        config_name='jedc_revision_feller_p1_commissioning',
        record_keys=list(design.NATIVE),
        passive_lp_share=job['passive_share'],
        external_impact_scale=job['impact_scale'],
        noise_fee_kappa=design.SENSITIVITIES[job['sensitivity']],
        p_jit=1.0 if job['jit'] == 'on' else 0.0,
        N_jit=3 if job['jit'] == 'on' else 0,
        liquidity_perc_jit=0.9,
        jit_flash_loan_fee=0.0001,
        flash_loan_fee=0.0001,
    )
    result = b._run_params(deepcopy(base) | mix_rates(job['q'], 0.32), c, job['model'], job['seed'], overrides)
    result.pop('results_root', None)
    return result


def commissioning_seed_inventory(c):
    """Ensure commissioning seeds do not collide with historical configs/manifests."""
    wanted = set(c['seeds'])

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
    checked = {}
    for path in sorted(paths):
        relative = str(path.relative_to(ROOT))
        if ('source_snapshot' in path.parts or 'deployments' in path.parts
                or relative == c['source_scenario']):
            continue
        value = yaml.safe_load(path.read_text())
        if isinstance(value, dict) and value.get('contract') in {design.CONTRACT, CONTRACT}:
            continue
        if wanted & declared(value):
            raise ValueError('Commissioning seed overlap with historical declaration: ' + relative)
        checked[relative] = campaign.sha(path)
    return checked


def assert_disjoint_roots(output_root, telemetry_root):
    out = Path(output_root).resolve()
    tel = Path(telemetry_root).resolve()
    if out == tel or out in tel.parents or tel in out.parents:
        raise ValueError('Scientific output root and telemetry root must be strictly disjoint')


def _initialize_bundle(root, c, base, seed_count, identity):
    root = Path(root).resolve()
    if root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.' + root.name + '.init-', dir=root.parent))
    try:
        for rel, expected_sha in identity['files'].items():
            source = campaign.inside(ROOT, rel)
            target = campaign.inside(stage, Path('source_snapshot') / rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if campaign.sha(target) != expected_sha or campaign.sha(source) != expected_sha:
                raise ValueError('Source identity drift during commissioning initialization')
        (stage / 'design.yml').write_text(yaml.safe_dump(c, sort_keys=False))
        campaign.atomic_json(
            stage / 'manifest.json',
            dict(contract=CONTRACT, design=c, base_parameters=base, seed_count=seed_count, identity=identity),
        )
        stage.rename(root)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def _bundle_context(root, expected=None):
    root = Path(root).resolve()
    m = json.loads((root / 'manifest.json').read_text())
    c = m['design']
    validate_config(c)
    if (m.get('contract') != CONTRACT
            or (expected is not None and campaign.canonical(c) != campaign.canonical(expected))):
        raise ValueError('Commissioning design identity changed')
    if yaml.safe_load((root / 'design.yml').read_text()) != c or m['identity'] != campaign.producer_identity(c):
        raise ValueError('Commissioning source/config/environment identity changed')
    for rel, expected_sha in m['identity']['files'].items():
        if campaign.sha(campaign.inside(root, Path('source_snapshot') / rel)) != expected_sha:
            raise ValueError('Commissioning source snapshot changed: ' + rel)
    base, count = load_commissioning_base(c)
    if campaign.canonical(base) != campaign.canonical(m['base_parameters']) or count != m['seed_count']:
        raise ValueError('Resolved commissioning base parameters or population changed')
    return c, base, count, m['identity']


def _worker(payload):
    root, c, base, count, job, identity, execute = payload
    t0 = time.monotonic()
    params = commissioning_parameters(c, base, job)
    result = campaign.cell(
        root,
        job,
        params,
        count,
        c['start_block'],
        identity,
        execute=execute,
        identity_provider=lambda: campaign.producer_identity(c),
    )
    elapsed = time.monotonic() - t0
    return dict(job=job, job_id=campaign.digest(job), result=campaign._compact(result), worker_seconds=elapsed)


def _completion_receipt(c, profiles):
    return dict(
        state='complete_commissioning_bundle',
        contract=CONTRACT,
        blocks=c['blocks'],
        start_block=c['start_block'],
        workers=c['workers'],
        profiles_completed=len(profiles),
        job_ids=[p['job_id'] for p in profiles],
    )


def run_bundle(c, output, *, resume=False, max_new_runs=None, reverse_order=False):
    """Execute or resume one 12-profile commissioning bundle."""
    validate_config(c)
    if max_new_runs is not None and (type(max_new_runs) is not int or max_new_runs < 0):
        raise ValueError('Require nonnegative integer max_new_runs')
    root = Path(output).resolve()
    with campaign.campaign_lock(root, write=True):
        if root.exists() and not resume:
            raise FileExistsError(root)
        if not root.exists():
            commissioning_seed_inventory(c)
            base, count = load_commissioning_base(c)
            _initialize_bundle(root, c, base, count, campaign.producer_identity(c))
        _, base, count, identity = _bundle_context(root, c)
        profiles = commissioning_profiles(c)
        ordered = list(reversed(profiles)) if reverse_order else list(profiles)
        chosen, new_count = [], 0
        for profile in ordered:
            exists = campaign.inside(root, Path('runs') / profile['job_id'] / 'complete.json').is_file()
            if exists or max_new_runs is None or new_count < max_new_runs:
                chosen.append(profile)
                new_count += int(not exists)
        payloads = [(str(root), c, base, count, p['job'], identity, True) for p in chosen]
        records = campaign.map_jobs(_worker, payloads, c['workers'])
        if [r['job_id'] for r in records] != [p['job_id'] for p in chosen]:
            raise ValueError('Commissioning collector membership/order drift')
        campaign._assert_membership(root, [p['job'] for p in profiles])
        if len(records) != len(profiles):
            progress = dict(
                state='partial_commissioning',
                contract=CONTRACT,
                verified=len(records),
                expected=len(profiles),
                blocks=c['blocks'],
                start_block=c['start_block'],
                workers=c['workers'],
            )
            campaign.atomic_json(root / 'progress.json', progress)
            return progress
        _bundle_context(root, c)
        receipt = _completion_receipt(c, profiles)
        campaign.immutable_json(root / 'completion.json', receipt)
        return receipt


def verify_bundle(output, expected=None):
    """Read-only verification of a completed 12-profile commissioning bundle."""
    root = Path(output).resolve()
    with campaign.campaign_lock(root, write=False):
        c, base, count, identity = _bundle_context(root, expected)
        profiles = commissioning_profiles(c)
        campaign._assert_membership(root, [p['job'] for p in profiles])
        payloads = [(str(root), c, base, count, p['job'], identity, False) for p in profiles]
        records = campaign.map_jobs(_worker, payloads, c['workers'])
        if [r['job_id'] for r in records] != [p['job_id'] for p in profiles]:
            raise ValueError('Verification membership/order drift')
        _bundle_context(root, c)
        actual = json.loads((root / 'completion.json').read_text())
        expected_receipt = _completion_receipt(c, profiles)
        campaign.check_completion(actual, expected_receipt)
        return actual, records


def _normalized_raw_payload(bundle_root, job_id):
    home = campaign.inside(bundle_root, Path('runs') / job_id)
    done = json.loads((home / 'complete.json').read_text())
    attempt = campaign.inside(home, done['attempt'])
    raw = {name: json.loads(campaign.inside(attempt, name).read_text()) for name in evidence.FILES}
    eff = dict(raw['effective_config.json'])
    if not isinstance(eff.pop('results_root', None), str):
        raise ValueError('Missing results_root in effective_config.json')
    rec = dict(raw['rng_receipt.json'])
    if rec.pop('receipt_path', None) != str((attempt / 'rng_receipt.json').resolve()):
        raise ValueError('Receipt path witness mismatch during comparison')
    return {
        'effective_config': eff,
        'native': raw['native.json'],
        'ledger': raw['ledger.json'],
        'rng_receipt': rec,
        'funnel': raw['funnel.json'],
        'draws': raw['draws.json'],
    }


def _normalized_validated(record):
    res = deepcopy(record['result'])
    res['receipt'].pop('receipt_path', None)
    return dict(job=record['job'], result=res)


def compare_bundles(first_root, second_root):
    """Compare two verified commissioning bundles for exact scientific equivalence."""
    first_root, second_root = Path(first_root).resolve(), Path(second_root).resolve()
    r1, rec1 = verify_bundle(first_root)
    r2, rec2 = verify_bundle(second_root)
    if r1['job_ids'] != r2['job_ids']:
        raise ValueError('Commissioning bundle job ID sets differ')
    by_id1 = {item['job_id']: item for item in rec1}
    by_id2 = {item['job_id']: item for item in rec2}
    digests = {}
    for job_id in r1['job_ids']:
        raw1 = _normalized_raw_payload(first_root, job_id)
        raw2 = _normalized_raw_payload(second_root, job_id)
        for key in raw1:
            if campaign.canonical(raw1[key]) != campaign.canonical(raw2[key]):
                raise ValueError(f'Raw artifact mismatch for {job_id}: {key}')
        val1 = _normalized_validated(by_id1[job_id])
        val2 = _normalized_validated(by_id2[job_id])
        if campaign.canonical(val1) != campaign.canonical(val2):
            raise ValueError(f'Validated result mismatch for {job_id}')
        digests[job_id] = campaign.digest(dict(raw=raw1, validated=val1))
    return dict(
        equal=True,
        first_root=str(first_root),
        second_root=str(second_root),
        first_workers=r1['workers'],
        second_workers=r2['workers'],
        blocks=r1['blocks'],
        start_block=r1['start_block'],
        profiles_compared=len(digests),
        normalized_profile_digests=digests,
    )


def inventory(root):
    root = Path(root).resolve()
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): (campaign.sha(p), p.stat().st_mtime_ns)
        for p in sorted(root.rglob('*'))
        if p.is_file()
    }


def logical_bytes(root):
    root = Path(root)
    if not root.exists():
        return 0
    return sum(p.stat().st_size for p in root.rglob('*') if p.is_file())


def disk_breakdown(bundle_root):
    """Measure per-profile logical byte footprint separated by raw artifact type."""
    bundle_root = Path(bundle_root).resolve()
    c, _, _, _ = _bundle_context(bundle_root)
    rows = []
    for profile in commissioning_profiles(c):
        job_id = profile['job_id']
        home = campaign.inside(bundle_root, Path('runs') / job_id)
        done = json.loads((home / 'complete.json').read_text())
        attempt = campaign.inside(home, done['attempt'])
        sizes = {name: campaign.inside(attempt, name).stat().st_size for name in evidence.FILES}
        sim_bytes = logical_bytes(attempt / 'simulation')
        total = logical_bytes(home)
        rows.append(dict(
            profile_id=profile['profile_id'],
            job_id=job_id,
            seed=profile['job']['seed'],
            model=profile['job']['model'],
            policy=profile['job']['policy'],
            jit=profile['job']['jit'],
            sensitivity=profile['job']['sensitivity'],
            passive_share=profile['job']['passive_share'],
            impact_scale=profile['job']['impact_scale'],
            commissioning_only_not_estimated_matched=profile['commissioning_only_not_estimated_matched'],
            effective_config_bytes=sizes['effective_config.json'],
            native_bytes=sizes['native.json'],
            ledger_bytes=sizes['ledger.json'],
            rng_receipt_bytes=sizes['rng_receipt.json'],
            funnel_bytes=sizes['funnel.json'],
            draws_bytes=sizes['draws.json'],
            recorder_extra_bytes=sizes['funnel.json'] + sizes['draws.json'],
            simulation_dir_bytes=sim_bytes,
            complete_marker_bytes=(home / 'complete.json').stat().st_size,
            total_cell_bytes=total,
        ))
    return rows


def resources(cwd):
    values = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        if key in {'MemAvailable', 'SwapTotal', 'SwapFree'}:
            values[key] = int(value.split()[0]) * 1024
    return dict(
        mem_available_bytes=values['MemAvailable'],
        swap_used_bytes=values['SwapTotal'] - values['SwapFree'],
        disk_free_bytes=shutil.disk_usage(cwd).free,
    )


def owned_processes(group):
    """Sample only the supervised process group; summed RSS is not PSS."""
    result = []
    for directory in Path('/proc').iterdir():
        if not directory.name.isdigit():
            continue
        try:
            fields = (directory / 'stat').read_text().split(') ', 1)[1].split()
            if int(fields[2]) != group:
                continue
            status = {}
            for line in (directory / 'status').read_text().splitlines():
                key, value = line.split(':', 1)
                if key in {'VmRSS', 'VmHWM'}:
                    status[key] = int(value.split()[0]) * 1024
            result.append(dict(
                pid=int(directory.name),
                state=fields[0],
                cpu_ticks=int(fields[11]) + int(fields[12]),
                rss_bytes=status.get('VmRSS', 0),
                hwm_bytes=status.get('VmHWM', 0),
            ))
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
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def supervise(
    command,
    *,
    cwd,
    output,
    sample_seconds=2.0,
    min_available_bytes=2 * 1024**3,
    min_disk_bytes=20 * 1024**3,
    max_wall_seconds=7200.0,
    monitor_dir=None,
    resource_probe=None,
):
    """Run one child CLI in an owned process group with memory/disk/wall guards."""
    output, cwd = Path(output), Path(cwd)
    output.mkdir(parents=True, exist_ok=False)
    probe = resource_probe or (lambda: resources(cwd))
    initial = probe()
    thread_env = {key: '1' for key in campaign.THREAD_VARIABLES}
    if (initial['mem_available_bytes'] < min_available_bytes
            or initial['disk_free_bytes'] < min_disk_bytes):
        campaign.atomic_json(
            output / 'status.json',
            dict(
                status='failed',
                failure='preflight_resource_floor',
                initial_resources=initial,
                child_pid=None,
                min_available_bytes=min_available_bytes,
                min_disk_bytes=min_disk_bytes,
                max_wall_seconds=max_wall_seconds,
                rss_caveat=RSS_CAVEAT,
                thread_env=thread_env,
            ),
        )
        raise RuntimeError('Insufficient resource headroom before dispatch')

    start = time.monotonic()
    env = {k: v for k, v in os.environ.items() if k not in {'PYTHONPATH', 'PYTHONHOME'}}
    env.update(thread_env)
    env['PYTHONNOUSERSITE'] = '1'
    env['MPLBACKEND'] = 'Agg'

    failure = None
    peak_sum_rss = 0
    peak_proc_rss = 0
    peak_proc_hwm = 0
    max_procs = 0
    min_avail = initial['mem_available_bytes']
    max_swap = initial['swap_used_bytes']
    min_disk = initial['disk_free_bytes']
    bytes_start = logical_bytes(monitor_dir) if monitor_dir is not None else None
    samples_count = 0

    with (output / 'child.log').open('x') as log, (output / 'samples.jsonl').open('x') as samples:
        child = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        base = dict(
            command=command,
            child_pid=child.pid,
            supervisor_pid=os.getpid(),
            start_time=time.time(),
            sample_seconds=sample_seconds,
            min_available_bytes=min_available_bytes,
            min_disk_bytes=min_disk_bytes,
            max_wall_seconds=max_wall_seconds,
            rss_caveat=RSS_CAVEAT,
            thread_env=thread_env,
            output_logical_bytes_start=bytes_start,
        )
        try:
            while True:
                elapsed = time.monotonic() - start
                current = probe()
                processes = owned_processes(child.pid)
                sum_rss = sum(row['rss_bytes'] for row in processes)
                proc_rss = max((row['rss_bytes'] for row in processes), default=0)
                proc_hwm = max((row['hwm_bytes'] for row in processes), default=0)
                peak_sum_rss = max(peak_sum_rss, sum_rss)
                peak_proc_rss = max(peak_proc_rss, proc_rss)
                peak_proc_hwm = max(peak_proc_hwm, proc_hwm)
                max_procs = max(max_procs, len(processes))
                min_avail = min(min_avail, current['mem_available_bytes'])
                max_swap = max(max_swap, current['swap_used_bytes'])
                min_disk = min(min_disk, current['disk_free_bytes'])
                samples_count += 1
                sample = dict(
                    elapsed_seconds=elapsed,
                    **current,
                    summed_group_rss_bytes=sum_rss,
                    max_single_process_rss_bytes=proc_rss,
                    max_single_process_hwm_bytes=proc_hwm,
                    group_process_count=len(processes),
                    processes=processes,
                )
                samples.write(json.dumps(sample) + '\n')
                samples.flush()
                campaign.atomic_json(
                    output / 'status.json',
                    base | dict(
                        status='running',
                        latest_sample=sample,
                        sampled_peak_summed_group_rss_bytes=peak_sum_rss,
                        sampled_peak_single_process_rss_bytes=peak_proc_rss,
                        sampled_peak_single_process_hwm_bytes=peak_proc_hwm,
                        max_observed_group_processes=max_procs,
                    ),
                )
                if child.poll() is not None:
                    break
                if current['mem_available_bytes'] < min_available_bytes:
                    failure = 'available_memory_floor'
                elif current['disk_free_bytes'] < min_disk_bytes:
                    failure = 'disk_free_floor'
                elif max_wall_seconds is not None and elapsed >= max_wall_seconds:
                    failure = 'wall_time_limit'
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
            deadline = time.monotonic() + 0.5
            while True:
                live = [row for row in owned_processes(child.pid) if row['state'] not in {'Z', 'X'}]
                if not live or time.monotonic() >= deadline:
                    break
                time.sleep(0.01)
            if live:
                failure = failure or 'orphaned_descendants'
                stop_group(child)
                live = [row for row in owned_processes(child.pid) if row['state'] not in {'Z', 'X'}]
            bytes_end = logical_bytes(monitor_dir) if monitor_dir is not None else None
            result = base | dict(
                status='completed' if child.returncode == 0 and not failure else 'failed',
                exit_code=child.returncode,
                failure=failure,
                elapsed_seconds=time.monotonic() - start,
                samples_count=samples_count,
                sampled_peak_summed_group_rss_bytes=peak_sum_rss,
                sampled_peak_single_process_rss_bytes=peak_proc_rss,
                sampled_peak_single_process_hwm_bytes=peak_proc_hwm,
                max_observed_group_processes=max_procs,
                min_observed_mem_available_bytes=min_avail,
                max_observed_swap_used_bytes=max_swap,
                min_observed_disk_free_bytes=min_disk,
                output_logical_bytes_end=bytes_end,
                output_logical_bytes_delta=(
                    None if bytes_start is None or bytes_end is None else bytes_end - bytes_start
                ),
                live_descendants_after_stop=len(live),
            )
            campaign.atomic_json(output / 'status.json', result)
    return result


def _write_config_file(path, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def _bundle_cli(subcmd, config_path, bundle_root, extra=None):
    cmd = [
        sys.executable,
        '-m',
        'scripts.analysis.revision_commissioning',
        subcmd,
        '--config',
        str(Path(config_path).resolve()),
        '--output',
        str(Path(bundle_root).resolve()),
    ]
    if extra:
        cmd.extend(extra)
    return cmd


def _completed_cell_inventory(bundle_root):
    bundle_root = Path(bundle_root).resolve()
    result = {}
    for marker in sorted(bundle_root.glob('runs/*/complete.json')):
        cell_dir = marker.parent
        for f in sorted(cell_dir.rglob('*')):
            if f.is_file():
                result[str(f.relative_to(bundle_root))] = (campaign.sha(f), f.stat().st_mtime_ns)
    return result


def run_p1_suite(
    *,
    output_root,
    telemetry_root,
    t40_blocks=40,
    t40_start=10,
    t1500_blocks=1500,
    t1500_start=300,
    workers=12,
    seeds=None,
    source_scenario=DEFAULT_SCENARIO,
    sample_seconds=2.0,
    min_available_bytes=2 * 1024**3,
    min_disk_bytes=20 * 1024**3,
    max_wall_seconds=7200.0,
):
    """Run the complete P1 36-trajectory commissioning suite under supervision."""
    output_root = Path(output_root).resolve()
    telemetry_root = Path(telemetry_root).resolve()
    assert_disjoint_roots(output_root, telemetry_root)
    if output_root.exists():
        raise FileExistsError(output_root)
    if telemetry_root.exists():
        raise FileExistsError(telemetry_root)

    cfg_t40_w1 = make_config(
        blocks=t40_blocks, start_block=t40_start, workers=1, seeds=seeds, source_scenario=source_scenario
    )
    cfg_t40_w12 = make_config(
        blocks=t40_blocks, start_block=t40_start, workers=workers, seeds=seeds, source_scenario=source_scenario
    )
    cfg_t1500_w12 = make_config(
        blocks=t1500_blocks, start_block=t1500_start, workers=workers, seeds=seeds, source_scenario=source_scenario
    )
    for cfg in (cfg_t40_w1, cfg_t40_w12, cfg_t1500_w12):
        validate_config(cfg)
    commissioning_seed_inventory(cfg_t40_w1)

    telemetry_root.mkdir(parents=True, exist_ok=False)
    output_root.mkdir(parents=True, exist_ok=False)
    configs_dir = telemetry_root / 'configs'
    p_t40_w1 = _write_config_file(configs_dir / 't40_w1.yml', cfg_t40_w1)
    p_t40_w12 = _write_config_file(configs_dir / 't40_w12.yml', cfg_t40_w12)
    p_t1500_w12 = _write_config_file(configs_dir / 't1500_w12.yml', cfg_t1500_w12)

    bundles = output_root / 'bundles'
    b_t40_w1 = bundles / 't40_w1'
    b_t40_w12 = bundles / 't40_w12'
    b_t1500_w12 = bundles / 't1500_w12'

    identity = campaign.producer_identity(cfg_t1500_w12)
    suite_meta = dict(
        contract=CONTRACT,
        status='running',
        output_root=str(output_root),
        telemetry_root=str(telemetry_root),
        t40_blocks=t40_blocks,
        t40_start=t40_start,
        t1500_blocks=t1500_blocks,
        t1500_start=t1500_start,
        workers=workers,
        seeds=cfg_t40_w1['seeds'],
        starting_resources=resources(output_root),
        producer_identity=identity,
    )
    campaign.atomic_json(telemetry_root / 'suite_identity.json', suite_meta)

    sup_kwargs = dict(
        cwd=ROOT,
        sample_seconds=sample_seconds,
        min_available_bytes=min_available_bytes,
        min_disk_bytes=min_disk_bytes,
        max_wall_seconds=max_wall_seconds,
    )

    def require_ok(res, label):
        if res['status'] != 'completed':
            raise RuntimeError(f'Supervised step failed ({label}): {res.get("failure") or res.get("exit_code")}')
        return res

    # 1. T40 serial (1 worker): compute + read-only verify
    t40_w1_compute = require_ok(
        supervise(_bundle_cli('run', p_t40_w1, b_t40_w1), output=telemetry_root / 't40_w1_compute',
                  monitor_dir=b_t40_w1, **sup_kwargs),
        't40_w1_compute',
    )
    inv_t40_w1_before = inventory(b_t40_w1)
    t40_w1_verify = require_ok(
        supervise(_bundle_cli('verify', p_t40_w1, b_t40_w1), output=telemetry_root / 't40_w1_verify',
                  monitor_dir=b_t40_w1, **sup_kwargs),
        't40_w1_verify',
    )
    if inventory(b_t40_w1) != inv_t40_w1_before:
        raise ValueError('T40 serial read-only verify mutated scientific bundle')
    t40_w1_verify['readonly_unchanged'] = True

    # 2. T40 parallel (12 workers): controlled interruption at 6/12 -> resume -> read-only verify
    t40_w12_part1 = require_ok(
        supervise(_bundle_cli('run', p_t40_w12, b_t40_w12, ['--max-new-runs', '6']),
                  output=telemetry_root / 't40_w12_part1', monitor_dir=b_t40_w12, **sup_kwargs),
        't40_w12_part1',
    )
    if (b_t40_w12 / 'completion.json').exists():
        raise ValueError('Partial T40 parallel run unexpectedly published completion.json')
    part1_markers = sorted(b_t40_w12.glob('runs/*/complete.json'))
    if len(part1_markers) != 6:
        raise ValueError(f'Expected 6 completed cells in controlled interruption, got {len(part1_markers)}')
    part1_cells_inv = _completed_cell_inventory(b_t40_w12)

    t40_w12_resume = require_ok(
        supervise(_bundle_cli('run', p_t40_w12, b_t40_w12, ['--resume']),
                  output=telemetry_root / 't40_w12_resume', monitor_dir=b_t40_w12, **sup_kwargs),
        't40_w12_resume',
    )
    after_resume_inv = inventory(b_t40_w12)
    for rel, stamp in part1_cells_inv.items():
        if after_resume_inv.get(rel) != stamp:
            raise ValueError('Resume altered already-verified cell artifact: ' + rel)
    final_markers = sorted(b_t40_w12.glob('runs/*/complete.json'))
    if len(final_markers) != 12:
        raise ValueError(f'Expected 12 completed cells after resume, got {len(final_markers)}')

    inv_t40_w12_before = inventory(b_t40_w12)
    t40_w12_verify = require_ok(
        supervise(_bundle_cli('verify', p_t40_w12, b_t40_w12), output=telemetry_root / 't40_w12_verify',
                  monitor_dir=b_t40_w12, **sup_kwargs),
        't40_w12_verify',
    )
    if inventory(b_t40_w12) != inv_t40_w12_before:
        raise ValueError('T40 parallel read-only verify mutated scientific bundle')
    t40_w12_verify['readonly_unchanged'] = True

    # 3. Exact 1w vs 12w equivalence on T40
    equivalence = compare_bundles(b_t40_w1, b_t40_w12)

    # 4. T1500 / start300 resource run (12 workers): compute -> separate verify -> resume no-op
    t1500_compute = require_ok(
        supervise(_bundle_cli('run', p_t1500_w12, b_t1500_w12), output=telemetry_root / 't1500_w12_compute',
                  monitor_dir=b_t1500_w12, **sup_kwargs),
        't1500_w12_compute',
    )
    inv_t1500_before = inventory(b_t1500_w12)
    t1500_verify = require_ok(
        supervise(_bundle_cli('verify', p_t1500_w12, b_t1500_w12), output=telemetry_root / 't1500_w12_verify',
                  monitor_dir=b_t1500_w12, **sup_kwargs),
        't1500_w12_verify',
    )
    if inventory(b_t1500_w12) != inv_t1500_before:
        raise ValueError('T1500 read-only verify mutated scientific bundle')
    t1500_verify['readonly_unchanged'] = True

    t1500_resume_noop = require_ok(
        supervise(_bundle_cli('run', p_t1500_w12, b_t1500_w12, ['--resume', '--max-new-runs', '0']),
                  output=telemetry_root / 't1500_w12_resume_noop', monitor_dir=b_t1500_w12, **sup_kwargs),
        't1500_w12_resume_noop',
    )
    if inventory(b_t1500_w12) != inv_t1500_before:
        raise ValueError('T1500 resume no-op mutated scientific bundle')
    t1500_resume_noop['readonly_unchanged'] = True

    # 5. Disk footprint & recorder cost breakdown on T1500
    profile_rows = disk_breakdown(b_t1500_w12)
    csv_path = telemetry_root / 'profile_resources.csv'
    with csv_path.open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(profile_rows[0]))
        writer.writeheader()
        writer.writerows(profile_rows)

    total_t1500_cell_bytes = sum(r['total_cell_bytes'] for r in profile_rows)
    max_profile = max(profile_rows, key=lambda r: r['total_cell_bytes'])
    total_recorder_extra = sum(r['recorder_extra_bytes'] for r in profile_rows)

    report = dict(
        status='completed_verified',
        contract=CONTRACT,
        output_root=str(output_root),
        telemetry_root=str(telemetry_root),
        total_commissioning_trajectories=36,
        t40_config=cfg_t40_w12,
        t1500_config=cfg_t1500_w12,
        t40_serial_compute=t40_w1_compute,
        t40_serial_verify=t40_w1_verify,
        t40_parallel_part1=t40_w12_part1,
        t40_parallel_resume=dict(
            status=t40_w12_resume['status'],
            elapsed_seconds=t40_w12_resume['elapsed_seconds'],
            part1_completed=len(part1_markers),
            reused_unchanged_cells=len(part1_markers),
            final_completed=len(final_markers),
        ),
        t40_parallel_verify=t40_w12_verify,
        t40_serial_vs_parallel=equivalence,
        t1500_compute=t1500_compute,
        t1500_verify=t1500_verify,
        t1500_resume_noop=t1500_resume_noop,
        t1500_disk_summary=dict(
            bundle_logical_bytes=logical_bytes(b_t1500_w12),
            sum_profile_cell_bytes=total_t1500_cell_bytes,
            mean_profile_cell_bytes=total_t1500_cell_bytes / len(profile_rows),
            max_profile_id=max_profile['profile_id'],
            max_profile_cell_bytes=max_profile['total_cell_bytes'],
            sum_recorder_extra_bytes=total_recorder_extra,
            recorder_extra_share_of_cells=(
                total_recorder_extra / total_t1500_cell_bytes if total_t1500_cell_bytes else None
            ),
            profile_resources_csv=str(csv_path),
            profile_resources_csv_sha256=campaign.sha(csv_path),
        ),
        ending_resources=resources(output_root),
        limits=dict(
            not_economic_evidence=True,
            no_linear_extrapolation_to_T13000=True,
            p2_long_horizon_probe_still_required=True,
            static_5bps_is_commissioning_only_not_estimated_matched=True,
            rss_caveat=RSS_CAVEAT,
        ),
    )
    campaign.atomic_json(telemetry_root / 'commissioning_report.json', report)
    suite_meta['status'] = 'completed_verified'
    campaign.atomic_json(telemetry_root / 'suite_identity.json', suite_meta)
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    p_run = sub.add_parser('run', help='Run or resume one 12-profile commissioning bundle')
    p_run.add_argument('--config', type=Path, required=True)
    p_run.add_argument('--output', type=Path, required=True)
    p_run.add_argument('--resume', action='store_true')
    p_run.add_argument('--max-new-runs', type=int)
    p_run.add_argument('--reverse-order', action='store_true')

    p_verify = sub.add_parser('verify', help='Read-only verify one commissioning bundle')
    p_verify.add_argument('--config', type=Path, required=True)
    p_verify.add_argument('--output', type=Path, required=True)

    p_cmp = sub.add_parser('compare', help='Verify exact equivalence of two commissioning bundles')
    p_cmp.add_argument('--first', type=Path, required=True)
    p_cmp.add_argument('--second', type=Path, required=True)

    p_suite = sub.add_parser('suite', help='Run the supervised 36-trajectory P1 commissioning suite')
    p_suite.add_argument('--output', type=Path, required=True)
    p_suite.add_argument('--telemetry', type=Path, required=True)
    p_suite.add_argument('--t40-blocks', type=int, default=40)
    p_suite.add_argument('--t40-start', type=int, default=10)
    p_suite.add_argument('--t1500-blocks', type=int, default=1500)
    p_suite.add_argument('--t1500-start', type=int, default=300)
    p_suite.add_argument('--workers', type=int, default=12)
    p_suite.add_argument('--sample-seconds', type=float, default=2.0)
    p_suite.add_argument('--min-available-gib', type=float, default=2.0)
    p_suite.add_argument('--min-disk-gib', type=float, default=20.0)
    p_suite.add_argument('--max-wall-seconds', type=float, default=7200.0)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == 'run':
        c = yaml.safe_load(args.config.read_text())
        res = run_bundle(c, args.output, resume=args.resume, max_new_runs=args.max_new_runs,
                         reverse_order=args.reverse_order)
    elif args.command == 'verify':
        c = yaml.safe_load(args.config.read_text())
        res, _ = verify_bundle(args.output, c)
    elif args.command == 'compare':
        res = compare_bundles(args.first, args.second)
    elif args.command == 'suite':
        res = run_p1_suite(
            output_root=args.output,
            telemetry_root=args.telemetry,
            t40_blocks=args.t40_blocks,
            t40_start=args.t40_start,
            t1500_blocks=args.t1500_blocks,
            t1500_start=args.t1500_start,
            workers=args.workers,
            sample_seconds=args.sample_seconds,
            min_available_bytes=int(args.min_available_gib * 1024**3),
            min_disk_bytes=int(args.min_disk_gib * 1024**3),
            max_wall_seconds=args.max_wall_seconds,
        )
    else:
        raise AssertionError('Unexpected command')
    print(campaign.canonical(res), end='')


if __name__ == '__main__':
    main()
