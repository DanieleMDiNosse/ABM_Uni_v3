"""Pure A07 JIT contrasts: seed is the replication unit, never block or LP.

All output uses analysis_window; lifetime_final is validated but not pooled.
H_y and its contrasts are token1-valued. E_y = G_off - G_on measures erosion
of toxicity's price-gap advantage against each frozen static reference, not
an isolated timing/fee effect. This module does not run or write experiments.
"""
from __future__ import annotations

import math
from itertools import product
from numbers import Real

from scripts.analysis import benchmark_fees as b

METRICS = ('H_y', 'fee_flow_y', 'lvr_flow_residual_y', 'flash_cost_y',
           'gross_input_value_y', 'smart_dex_share', 'mean_fee',
           'fee_share_total_event_flow', 'mint_count', 'burn_count')
COHORTS = ('active', 'passive', 'ordinary', 'seed', 'jit', 'all_lp')
POLICIES = ('toxicity', 'matched_toxicity', 'static_100bps')
JIT_STATES = ('off', 'on')
ESTIMATORS = ('lifetime_final', 'analysis_window')


def _validate(rows, seeds):
    """Require exactly six cells per seed/cohort/estimator before aggregation."""
    seeds = list(seeds)
    if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Require nonempty unique integer seeds')
    expected = set(product(COHORTS, ESTIMATORS, POLICIES, JIT_STATES, seeds))
    indexed = {}
    for row in rows:
        try:
            if row['model'] != 'Model1' or isinstance(row['q'], bool) or row['q'] != .5:
                raise ValueError('A07 requires Model1 and q=0.5')
            if type(row['seed']) is not int:
                raise ValueError('Replica seed must be an integer')
            key = tuple(row[k] for k in ('cohort', 'estimator', 'policy', 'jit', 'seed'))
            if key not in expected:
                raise ValueError(f'Unexpected matrix cell: {key}')
            if key in indexed:
                raise ValueError(f'Duplicate matrix cell: {key}')
            for metric in METRICS:
                value = row[metric]
                if value is not None and (isinstance(value, bool) or not isinstance(value, Real)
                                          or not math.isfinite(value)):
                    raise ValueError(f'{metric} must be finite numeric or None: {key}')
            indexed[key] = row
        except (KeyError, TypeError) as exc:
            raise ValueError('Malformed A07 row or missing required field') from exc
    if set(indexed) != expected:
        raise ValueError(f'Missing matrix cells: {len(expected - set(indexed))}')
    return indexed, sorted(seeds)


def _stats(values):
    """Preserve declared n and nullable statistics; reuse benchmark ddof=1."""
    stat = b._stats(values)
    return stat | dict(MCSE=stat['SD'] / math.sqrt(stat['n']) if stat['SD'] is not None else None)


def _difference(first, second):
    return first - second if first is not None and second is not None else None


def _paired(values):
    stat = _stats(values)
    return dict(n=stat['n'], available_pairs=stat['available'], status=stat['status'], ddof=1,
                mean_difference=stat['mean'], SD_difference=stat['SD'], MCSE_difference=stat['MCSE'])


def tables(rows, seeds):
    """Return deterministic ``[(filename, list[dict]), ...]`` without I/O.

    Input must contain all six COHORTS and both ESTIMATORS for the exact
    three-policy x two-JIT x declared-seed matrix, including nullable metric
    keys in METRICS. Extra fields are ignored. Missing rows/keys are errors;
    explicit None values propagate without complete-case selection.

    summary.csv is long-form metric mean/SD/MCSE. paired_policy.csv records
    toxicity minus reference within JIT state; paired_jit.csv records on minus
    off within policy, with *_difference statistics. erosion_replicas.csv
    contains G_off/G_on/E_y for each seed/reference/cohort. erosion_summary.csv
    contains mean_G_off, mean_G_on, mean_E_y/SD_E_y/MCSE_E_y and erosion_fraction
    (ratio of means, not mean of ratios), plus its explicit reason. SD uses
    ddof=1; SD and MCSE are None at n=1. All cohorts remain separate.
    """
    indexed, seeds = _validate(rows, seeds)
    summary, paired_policy, paired_jit, erosion_replicas, erosion_summary = [], [], [], [], []
    for cohort in COHORTS:
        base = dict(model='Model1', q=.5, cohort=cohort, estimator='analysis_window')

        def values(policy, jit, metric):
            return [indexed[(cohort, 'analysis_window', policy, jit, seed)][metric] for seed in seeds]

        for policy, jit, metric in product(POLICIES, JIT_STATES, METRICS):
            summary.append(base | dict(policy=policy, jit=jit, metric=metric)
                           | _stats(values(policy, jit, metric)))
        for reference, jit, metric in product(POLICIES[1:], JIT_STATES, METRICS):
            differences = [_difference(a, r) for a, r in zip(
                values('toxicity', jit, metric), values(reference, jit, metric))]
            paired_policy.append(base | dict(dynamic='toxicity', reference=reference, jit=jit, metric=metric)
                                 | _paired(differences))
        for policy, metric in product(POLICIES, METRICS):
            differences = [_difference(on, off) for on, off in zip(
                values(policy, 'on', metric), values(policy, 'off', metric))]
            paired_jit.append(base | dict(policy=policy, first_jit='off', second_jit='on', metric=metric)
                              | _paired(differences))
        for reference in POLICIES[1:]:
            gaps = {jit: [_difference(a, r) for a, r in zip(values('toxicity', jit, 'H_y'),
                    values(reference, jit, 'H_y'))] for jit in JIT_STATES}
            erosion = [_difference(off, on) for off, on in zip(gaps['off'], gaps['on'])]
            for seed, off, on, e in zip(seeds, gaps['off'], gaps['on'], erosion):
                erosion_replicas.append(base | dict(reference=reference, seed=seed, G_off=off, G_on=on, E_y=e))
            off_stat, on_stat, e_stat = _stats(gaps['off']), _stats(gaps['on']), _stats(erosion)
            ratio = None
            if e_stat['mean'] is None or off_stat['mean'] is None:
                reason = 'missing_replica_value'
            elif off_stat['mean'] <= 0:
                reason = 'nonpositive_mean_G_off'
            else:
                ratio = e_stat['mean'] / off_stat['mean']
                if not math.isfinite(ratio):
                    raise ValueError('Erosion fraction must be finite')
                reason = 'defined'
            erosion_summary.append(base | dict(reference=reference, n=e_stat['n'],
                available=e_stat['available'], status=e_stat['status'], ddof=1,
                available_G_off=off_stat['available'], available_G_on=on_stat['available'],
                mean_G_off=off_stat['mean'], mean_G_on=on_stat['mean'],
                mean_E_y=e_stat['mean'], SD_E_y=e_stat['SD'], MCSE_E_y=e_stat['MCSE'],
                erosion_fraction=ratio, erosion_fraction_reason=reason))
    return [('summary.csv', summary), ('paired_policy.csv', paired_policy),
            ('paired_jit.csv', paired_jit), ('erosion_replicas.csv', erosion_replicas),
            ('erosion_summary.csv', erosion_summary)]
