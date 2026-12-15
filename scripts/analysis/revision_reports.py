"""Deterministic, seed-level tables for the versioned Feller revision campaign.

All values are token1-valued unless explicitly dimensionless. Temporal bands
remain within-replica diagnostics. Undefined ratios/correlations remain null.
"""
from __future__ import annotations

import csv
import io
import math
import shutil
import tempfile
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from scripts.analysis import benchmark_fees as b

FACTORS = ('model', 'q', 'policy', 'sensitivity', 'jit', 'passive_share', 'impact_scale', 'cohort')
METRICS = tuple(b.METRICS)+('mean_fee',)


def _primary(rows):
    return [r for r in rows if r['estimator'] == 'analysis_window']


def _groups(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in fields)].append(row)
    return groups


def _seed_map(rows, seeds):
    result = {r['seed']: r for r in rows}
    if len(result) != len(rows) or set(result) != set(seeds):
        raise ValueError('Missing/duplicate replica seed population')
    return result


def replica_statistics(rows, seeds):
    result = []
    for key, picked in sorted(_groups(_primary(rows), FACTORS).items()):
        mapping = _seed_map(picked, seeds)
        for metric in METRICS:
            stat = b._stats([mapping[seed][metric] for seed in seeds])
            result.append(dict(zip(FACTORS, key)) | dict(metric=metric, **stat,
                MCSE=stat['SD']/math.sqrt(stat['n']) if stat['SD'] is not None else None))
    return result


def paired_statistics(rows, seeds, axis, first, second):
    fields = tuple(k for k in FACTORS if k != axis)
    chosen = [r for r in _primary(rows) if r[axis] in [first, second]]
    result = []
    for key, picked in sorted(_groups(chosen, fields).items()):
        index = {value: _seed_map([r for r in picked if r[axis] == value], seeds) for value in [first, second]}
        for metric in METRICS:
            differences = [index[second][seed][metric]-index[first][seed][metric]
                           if index[second][seed][metric] is not None and index[first][seed][metric] is not None
                           else None for seed in seeds]
            stat = b._stats(differences)
            result.append(dict(zip(fields, key)) | dict(axis=axis, first=first, second=second,
                contrast=f'{second}_minus_{first}', metric=metric, n=stat['n'],
                available_pairs=stat['available'], status=stat['status'], ddof=1,
                mean_difference=stat['mean'], SD_difference=stat['SD'],
                MCSE_difference=stat['SD']/math.sqrt(stat['n']) if stat['SD'] is not None else None))
    return result


def interaction_statistics(rows, seeds, axis, first, second, policy, reference):
    """(policy-reference) at second minus (policy-reference) at first, per seed."""
    fields = tuple(k for k in FACTORS if k not in [axis, 'policy'])
    chosen = [r for r in _primary(rows) if r[axis] in [first, second] and r['policy'] in [policy, reference]]
    result = []
    for key, picked in sorted(_groups(chosen, fields).items()):
        index = {(value, p): _seed_map([r for r in picked if r[axis] == value and r['policy'] == p], seeds)
                 for value in [first, second] for p in [policy, reference]}
        for metric in METRICS:
            differences = []
            for seed in seeds:
                a, ar, z, zr = [index[v, p][seed][metric] for v, p in
                                [(first, policy), (first, reference), (second, policy), (second, reference)]]
                differences.append((z-zr)-(a-ar) if all(v is not None for v in [a, ar, z, zr]) else None)
            stat = b._stats(differences)
            result.append(dict(zip(fields, key)) | dict(axis=axis, first=first, second=second,
                policy=policy, reference=reference, contrast='paired_difference_in_differences',
                metric=metric, n=stat['n'], available_pairs=stat['available'], status=stat['status'], ddof=1,
                mean_difference=stat['mean'], SD_difference=stat['SD'],
                MCSE_difference=stat['SD']/math.sqrt(stat['n']) if stat['SD'] is not None else None))
    return result


def _comparable(rows, axes, levels):
    fields = tuple(k for k in FACTORS if k not in axes)
    return [r for picked in _groups(_primary(rows), fields).values()
            if set(tuple(r[k] for k in axes) for r in picked) >= set(levels) for r in picked]


def contrast_tables(rows, seeds, stage):
    paired, interactions = [], []
    policies = sorted({r['policy'] for r in rows})
    for policy in [p for p in policies if p in b.INFO and p != 'static']:
        references = [p for p in policies if p.startswith('static_') or p == 'matched_'+policy]
        for reference in references:
            selected = _comparable(rows, ['policy'], [(policy,), (reference,)])
            paired.extend(paired_statistics(selected, seeds, 'policy', reference, policy))
    axis = {'A06a': 'q', 'A06b': 'sensitivity', 'A07': 'jit', 'A08': 'passive_share',
            'A09': 'impact_scale'}.get(stage)
    if axis is not None:
        levels = sorted({r[axis] for r in rows})
        for first, second in combinations(levels, 2):
            selected = _comparable(rows, [axis], [(first,), (second,)])
            paired.extend(paired_statistics(selected, seeds, axis, first, second))
            for reference in ['matched_toxicity']+[p for p in policies if p.startswith('static_')]:
                if reference not in policies or 'toxicity' not in policies:
                    continue
                needed = [(value, policy) for value in [first, second] for policy in ['toxicity', reference]]
                selected = _comparable(rows, [axis, 'policy'], needed)
                interactions.extend(interaction_statistics(selected, seeds, axis, first, second,
                                                          'toxicity', reference))
    return paired, interactions


def build_tables(stage, records, c, frozen):
    from scripts.analysis import revision_campaign as campaign
    from scripts.analysis import revision_design as design
    expected = (design.calibration_jobs(c) if stage == 'A05-C' else
                design.evaluation_memberships(c, frozen)[stage])
    actual = [campaign.digest(item['job']) for item in records]
    if len(actual) != len(expected) or set(actual) != {campaign.digest(job) for job in expected}:
        raise ValueError('Report exact cell membership mismatch')
    tables = {key: [] for key in ['replicas', 'payers', 'makers', 'diagnostics', 'initial',
                                  'signal_correlations', 'signal_bins']}
    tables['membership'] = []
    for item in records:
        job, result = item['job'], item['result']
        tag = job | dict(stage=stage, canonical_run_id=campaign.digest(job))
        tables['membership'].append(tag)
        for key in tables:
            if key == 'membership':
                continue
            value = result['rows' if key == 'replicas' else key]
            values = [value] if isinstance(value, dict) else value
            tables[key].extend(row | tag for row in values)
    seeds = c['calibration_seeds'] if stage == 'A05-C' else c['evaluation_seeds']
    tables['summary'] = replica_statistics(tables['replicas'], seeds)
    tables['paired'], tables['interactions'] = contrast_tables(tables['replicas'], seeds, stage)
    return tables


def csv_bytes(rows):
    stream = io.StringIO(newline='')
    fields = sorted({key for row in rows for key in row}) or ['stage']
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def publish(root, stage, records, c, frozen, *, execute):
    """Publish complete family tables atomically, or verify bytes without writes."""
    import json

    from scripts.analysis import revision_campaign as campaign
    root = Path(root).resolve()
    tables = build_tables(stage, records, c, frozen)
    payloads = {name+'.csv': csv_bytes(rows) for name, rows in tables.items()}
    manifest = dict(contract='revision_feller_v1', scope=c['scope'], stage=stage,
        campaign_manifest_sha256=campaign.sha(root/'manifest.json'),
        cell_markers={campaign.digest(item['job']): campaign.sha(campaign.inside(root,
            Path('runs')/campaign.digest(item['job'])/'complete.json')) for item in records},
        table_hashes={name: campaign.hashlib.sha256(data).hexdigest() for name, data in payloads.items()})
    home = campaign.inside(root, Path('reports')/stage)
    if home.exists() or not execute:
        if json.loads((home/'complete.json').read_text()) != manifest:
            raise ValueError('Report manifest or membership changed')
        if {p.name for p in home.iterdir()} != set(payloads) | {'complete.json'}:
            raise ValueError('Unexpected report artifact set')
        for name, data in payloads.items():
            if campaign.inside(home, name).read_bytes() != data:
                raise ValueError('Report table changed: '+name)
        return
    home.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.'+stage+'-', dir=home.parent))
    try:
        for name, data in payloads.items():
            (staging/name).write_bytes(data)
        campaign.atomic_json(staging/'complete.json', manifest)
        staging.rename(home)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
