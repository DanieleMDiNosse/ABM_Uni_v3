"""Opt-in linear accounting audit; no ledger, model, or RNG mutations.

Chronological transfer and financing lists permit running prefix sums. Every
key retains input addition order, including ties. Unordered inputs fall back to
the original quadratic audit to preserve arbitrary-order floating semantics.
Malformed inputs also defer to that audit for its exact first failure/message.
Python 3.12+ uses a different float sum algorithm, so conservatively falls back.
"""
from __future__ import annotations

import math
import sys
from collections import defaultdict

from core.accounting import ATOL, COHORTS, RTOL, TAKERS, _close
from core.accounting import verify_accounting as _legacy_verify


def verify_accounting(data):
    """Return the original audit result, with linear visits on canonical lists.

    Exceptional unordered/malformed inputs retain the legacy audit's cost.
    """
    if sys.version_info >= (3, 12):
        return _legacy_verify(data)
    try:
        chronological = True
        for name in ('transfers', 'financing'):
            previous = -math.inf
            for row in data[name]:
                if row['block'] < previous:
                    chronological = False
                    break
                previous = row['block']
        if chronological:
            return _verify_indexed(data)
    except (KeyError, TypeError, ValueError, OverflowError):
        # Index construction must not reorder legacy diagnostics on bad input.
        pass
    return _legacy_verify(data)


def _verify_indexed(data):
    """Check original-token conservation, endpoint identities and full cohort coverage."""
    if data.get('schema_version') != 1:
        raise ValueError('Unsupported accounting schema')
    n = data['completed_blocks']
    if type(n) is not int or n < 1:
        raise ValueError('Accounting requires at least one completed block')
    snapshots = {(r['block'], r['cohort']): r for r in data['snapshots']}
    expected = {(b, c) for b in range(-1, n) for c in COHORTS}
    if set(snapshots) != expected or len(snapshots) != len(data['snapshots']):
        raise ValueError('Missing/duplicate accounting snapshot')
    paid_keys = [(r['block'], r['taker']) for r in data['paid']]
    transfer_keys = [(r['block'], r['taker'], r['cohort']) for r in data['transfers']]
    if len(set(paid_keys)) != len(paid_keys) or len(set(transfer_keys)) != len(transfer_keys):
        raise ValueError('Duplicate fee identity')
    segment_totals = defaultdict(int)
    for segment in data['segments']:
        if (segment['block'] not in range(n) or segment['taker'] not in TAKERS
                or segment['token'] not in ['x', 'y'] or not math.isfinite(segment['fee']) or segment['fee'] < 0):
            raise ValueError('Invalid segment identity')
        _close(segment['bucket_L'], segment['active_L'], 'position bucket/active liquidity')
        segment_totals[segment['block'], segment['taker'], segment['token']] += segment['fee']
    for event in data['financing']:
        if event['block'] not in range(n) or event['principal_value_y'] <= 0 or event['rate'] < 0:
            raise ValueError('Invalid financing event')
        _close(event['principal_value_y']*event['rate'], event['cost_y'], 'flash financing cost')
    for event in data['activity']:
        if (event['block'] not in range(n) or event['cohort'] not in COHORTS
                or event['kind'] not in ['mint', 'burn']):
            raise ValueError('Invalid LP activity identity')
    for row in data['paid']+data['transfers']:
        if row['block'] not in range(n) or row['taker'] not in TAKERS:
            raise ValueError('Invalid fee event identity')
        if 'cohort' in row and row['cohort'] not in COHORTS:
            raise ValueError('Invalid recipient cohort')
        for key in ['fees0', 'fees1', 'fee_flow_y']:
            if not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError('Invalid fee amount')
    expected_paid = defaultdict(lambda: dict(fees0=0., fees1=0., fee_flow_y=0., gross_input0=0.,
                                            gross_input1=0., gross_input_value_y=0., pool_swaps=0))
    for event in data['swaps']:
        if event['block'] not in range(n) or event['taker'] not in TAKERS or event['token'] not in ['x', 'y']:
            raise ValueError('Invalid swap event identity')
        if (not all(math.isfinite(event[k]) for k in ['gross_input', 'm', 'fee_rate'])
                or event['gross_input'] <= 0 or event['m'] <= 0 or not 0 <= event['fee_rate'] < 1):
            raise ValueError('Invalid gross input or swap price/fee')
        row = expected_paid[event['block'], event['taker']]
        is_x = event['token'] == 'x'
        value = event['gross_input']*event['m'] if is_x else event['gross_input']
        row['gross_input0' if is_x else 'gross_input1'] += event['gross_input']
        row['gross_input_value_y'] += value
        row['fees0' if is_x else 'fees1'] += event['gross_input']*event['fee_rate']
        row['fee_flow_y'] += value*event['fee_rate']
        row['pool_swaps'] += 1
    for p in data['paid']:
        expected_row = expected_paid[p['block'], p['taker']]
        for field, value in expected_row.items():
            _close(p[field], value, 'gross swap/charged fee '+field)
        for token, field in [('x', 'fees0'), ('y', 'fees1')]:
            segment_sum = segment_totals[p['block'], p['taker'], token]
            _close(p[field], segment_sum, 'segment fee total '+field)
    if set(expected_paid)-set(paid_keys):
        raise ValueError('Missing charged swap aggregate')
    fields = ('fees0', 'fees1', 'fee_flow_y')
    paid_totals = defaultdict(lambda: [0, 0, 0])
    transfer_totals = defaultdict(lambda: [0, 0, 0])
    by_cohort = defaultdict(list)
    for row in data['paid']:
        totals = paid_totals[row['block'], row['taker']]
        for i, field in enumerate(fields):
            totals[i] += row[field]
    for row in data['transfers']:
        totals = transfer_totals[row['block'], row['taker']]
        for i, field in enumerate(fields):
            totals[i] += row[field]
        by_cohort[row['cohort']].append(row)
    financing = iter(data['financing'])
    next_finance = next(financing, None)
    financed_prefix = {}
    financed = 0
    for b in range(-1, n):
        while next_finance is not None and next_finance['block'] <= b:
            financed += next_finance['cost_y']
            next_finance = next(financing, None)
        financed_prefix[b] = financed
    for b, taker in set(paid_keys) | {(b, t) for b, t, _ in transfer_keys}:
        for i, field in enumerate(fields):
            _close(paid_totals[b, taker][i], transfer_totals[b, taker][i], 'paid/allocated '+field)
    for c in COHORTS:
        initial = snapshots[-1, c]
        transfers = iter(by_cohort[c])
        next_transfer = next(transfers, None)
        credits = [0, 0, 0]
        for b in range(-1, n):
            row = snapshots[b, c]
            if (not all(math.isfinite(v) for k, v in row.items() if k not in ['cohort'])
                    or row['m'] <= 0 or row['agents'] < 0 or row['agents'] != int(row['agents'])):
                raise ValueError('Invalid snapshot domain')
            _close(row['agents'], initial['agents'], 'fixed cohort population')
            while next_transfer is not None and next_transfer['block'] <= b:
                for i, field in enumerate(fields):
                    credits[i] += next_transfer[field]
                next_transfer = next(transfers, None)
            for i, field in enumerate(fields):
                _close(row[field]-initial[field], credits[i], 'cumulative recipient '+field)
            _close(row['fee_mtm_y'], row['fees0']*row['m']+row['fees1'], 'fee MTM')
            _close(row['H_y'], row['wealth_y']-row['benchmark_y'], 'hedged wealth')
            _close(row['unhedged_y'], row['wealth_y']-row['capital_initial_y'], 'unhedged wealth')
            _close(row['H_y'], row['unhedged_y']-row['benchmark_pnl_y'], 'hedge decomposition')
            _close(row['capital_initial_y'], initial['capital_initial_y'], 'initial capital')
            financed = financed_prefix[b] if c == 'jit' else 0.
            _close(row['flash_cost_y'], financed, 'snapshot/financing events')
    return dict(blocks=n, atomic_cohorts=list(COHORTS), token_conservation=True,
                valuation_identities=True, atol=ATOL, rtol=RTOL)

