"""Opt-in A04 accounting ledger. Token amounts precede token1 valuation.

No random draws, trading decisions, rebalancing or wallet mutations occur here.
MTM fee counters value all historical tokens at the endpoint; event-valued fee
flows use the CEX mid at accrual. Neither residual is an independent LVR estimator.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from core.agents import lp_wealth_y

COHORTS = ('active', 'passive', 'seed', 'jit')
TAKERS = ('smart', 'noise', 'arb')
ATOL = 1e-8  # token units or token1 value; roundoff tolerance, never a ratio floor
RTOL = 1e-9


def cohort_of(lp):
    if getattr(lp, 'is_jiter', False):
        return 'jit'
    if lp.is_seed:
        return 'seed'
    if lp.is_passive:
        return 'passive'
    if lp.is_active_narrow:
        return 'active'
    raise ValueError('Unclassified LP in accounting ledger')


def _close(a, b, label):
    if not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a, b, abs_tol=ATOL, rel_tol=RTOL):
        raise ValueError(f'Accounting reconciliation failed ({label}): {a!r} vs {b!r}')


class AccountingLedger:
    """Passive recorder, aggregated by block/taker/recipient to bound trace size."""

    def __init__(self, *, seed, block_time):
        self.seed, self.block_time = int(seed), int(block_time)
        self.block, self.taker = -1, None
        self.paid = {}
        self.transfers = {}
        self.swaps = []
        self.segments = []
        self.financing = []
        self.activity = []
        self.flow = defaultdict(float)
        self.snapshots = []

    def context(self, block, taker):
        self.block, self.taker = int(block), taker

    def segment(self, token, fee, active_L, bucket_L):
        self.segments.append(dict(block=self.block, taker=self.taker, token=token,
                                  fee=fee, active_L=active_L, bucket_L=bucket_L))

    def action(self, lp, kind):
        self.activity.append(dict(block=self.block, cohort=cohort_of(lp), kind=kind))

    def finance(self, principal_value_y, rate, cost_y):
        self.financing.append(dict(block=self.block, principal_value_y=principal_value_y,
                                   rate=rate, cost_y=cost_y))

    def _paid(self):
        if self.taker not in TAKERS or self.block < 0:
            raise ValueError('Swap fee outside an identified taker context')
        return self.paid.setdefault((self.block, self.taker), dict(
            block=self.block, taker=self.taker, fees0=0., fees1=0., fee_flow_y=0.,
            gross_input0=0., gross_input1=0., gross_input_value_y=0., pool_swaps=0))

    def fee(self, token, amount, m):
        row = self._paid()
        if token not in ['x', 'y'] or not math.isfinite(amount) or amount < 0:
            raise ValueError('Invalid token fee')
        row['fees0' if token == 'x' else 'fees1'] += amount
        row['fee_flow_y'] += amount*m if token == 'x' else amount

    def credit(self, lp, token, amount, m):
        cohort = cohort_of(lp)
        key = (self.block, self.taker, cohort)
        row = self.transfers.setdefault(key, dict(block=self.block, taker=self.taker, cohort=cohort,
                                                  fees0=0., fees1=0., fee_flow_y=0.))
        row['fees0' if token == 'x' else 'fees1'] += amount
        value = amount*m if token == 'x' else amount
        row['fee_flow_y'] += value
        self.flow[cohort] += value

    def swap(self, token, used_input, m, fee_rate):
        if used_input <= 0:
            return
        row = self._paid()
        row['gross_input0' if token == 'x' else 'gross_input1'] += used_input
        row['gross_input_value_y'] += used_input*m if token == 'x' else used_input
        row['pool_swaps'] += 1
        self.swaps.append(dict(block=self.block, taker=self.taker, token=token,
                               gross_input=used_input, m=m, fee_rate=fee_rate))

    def snapshot(self, block, LPs, S, m):
        fields = ('agents', 'capital_initial_y', 'wealth_y', 'benchmark_y', 'benchmark_pnl_y',
                  'fees0', 'fees1', 'fee_mtm_y', 'flash_cost_y')
        rows: dict[str, dict[str, Any]] = {
            c: dict(block=block, cohort=c, m=m, **{f: 0. for f in fields}) for c in COHORTS}
        for lp in LPs:
            c, rb = cohort_of(lp), lp.rebalancer
            if not rb.initialized:
                raise ValueError('Accounting snapshot before rebalancer initialization')
            row = rows[c]
            row['agents'] += 1
            row['capital_initial_y'] += rb.initial_lp_value_y
            row['wealth_y'] += lp_wealth_y(lp, S, m)
            row['benchmark_y'] += rb.initial_rebal_value_y+rb.cumulative_R
            row['benchmark_pnl_y'] += rb.cumulative_R
            row['fees0'] += lp.fees0_earned
            row['fees1'] += lp.fees1_earned
            row['fee_mtm_y'] += lp.fees0_earned*m+lp.fees1_earned
            row['flash_cost_y'] += float(getattr(lp, 'flash_fees_paid_y', 0.))
        for c, row in rows.items():
            row['H_y'] = row['wealth_y']-row['benchmark_y']
            row['unhedged_y'] = row['wealth_y']-row['capital_initial_y']
            row['fee_flow_y'] = self.flow[c]
            self.snapshots.append(row)

    def data(self):
        return dict(schema_version=1, seed=self.seed, block_time=self.block_time,
                    completed_blocks=max(row['block'] for row in self.snapshots)+1,
                    valuation='token1; CEX mid; event accrual flow and cumulative-token endpoint MTM distinct',
                    snapshots=self.snapshots, paid=list(self.paid.values()),
                    transfers=list(self.transfers.values()), swaps=self.swaps, segments=self.segments,
                    financing=self.financing, activity=self.activity)

    def publish(self, root):
        data = self.data()
        verify_accounting(data)
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        raw = (json.dumps(data, indent=2, allow_nan=False)+'\n').encode()
        for i in range(1, 1000000):
            path = root/f'accounting_{i}.json'
            try:
                with path.open('xb') as h:
                    h.write(raw)
                return dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest(), schema_version=1)
            except FileExistsError:
                continue
        raise FileExistsError('Accounting output names exhausted')


def verify_accounting(data):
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
    for segment in data['segments']:
        if (segment['block'] not in range(n) or segment['taker'] not in TAKERS
                or segment['token'] not in ['x', 'y'] or not math.isfinite(segment['fee']) or segment['fee'] < 0):
            raise ValueError('Invalid segment identity')
        _close(segment['bucket_L'], segment['active_L'], 'position bucket/active liquidity')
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
            segment_sum = sum(s['fee'] for s in data['segments']
                              if (s['block'], s['taker'], s['token']) == (p['block'], p['taker'], token))
            _close(p[field], segment_sum, 'segment fee total '+field)
    if set(expected_paid)-set(paid_keys):
        raise ValueError('Missing charged swap aggregate')
    for b, taker in set(paid_keys) | {(b, t) for b, t, _ in transfer_keys}:
        for field in ['fees0', 'fees1', 'fee_flow_y']:
            paid = sum(r[field] for r in data['paid'] if (r['block'], r['taker']) == (b, taker))
            received = sum(r[field] for r in data['transfers'] if (r['block'], r['taker']) == (b, taker))
            _close(paid, received, 'paid/allocated '+field)
    for c in COHORTS:
        initial = snapshots[-1, c]
        for b in range(-1, n):
            row = snapshots[b, c]
            if (not all(math.isfinite(v) for k, v in row.items() if k not in ['cohort'])
                    or row['m'] <= 0 or row['agents'] < 0 or row['agents'] != int(row['agents'])):
                raise ValueError('Invalid snapshot domain')
            _close(row['agents'], initial['agents'], 'fixed cohort population')
            for field in ['fees0', 'fees1', 'fee_flow_y']:
                credits = sum(r[field] for r in data['transfers'] if r['cohort'] == c and r['block'] <= b)
                _close(row[field]-initial[field], credits, 'cumulative recipient '+field)
            _close(row['fee_mtm_y'], row['fees0']*row['m']+row['fees1'], 'fee MTM')
            _close(row['H_y'], row['wealth_y']-row['benchmark_y'], 'hedged wealth')
            _close(row['unhedged_y'], row['wealth_y']-row['capital_initial_y'], 'unhedged wealth')
            _close(row['H_y'], row['unhedged_y']-row['benchmark_pnl_y'], 'hedge decomposition')
            _close(row['capital_initial_y'], initial['capital_initial_y'], 'initial capital')
            financed = sum(e['cost_y'] for e in data['financing'] if e['block'] <= b) if c == 'jit' else 0.
            _close(row['flash_cost_y'], financed, 'snapshot/financing events')
    return dict(blocks=n, atomic_cohorts=list(COHORTS), token_conservation=True,
                valuation_identities=True, atol=ATOL, rtol=RTOL)


def summarize_window(data, start, end):
    """Return endpoint differences for [start,end) blocks, never sliced cumulative levels.

    H=delta wealth-delta benchmark; initial capital is the run's original capital,
    not a renamed cumulative investment. JIT zero initial capital yields null ratio.
    """
    verify_accounting(data)
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= data['completed_blocks']:
        raise ValueError('Invalid accounting block window')
    by = {(r['block'], r['cohort']): r for r in data['snapshots']}
    rows = []
    for c in COHORTS:
        a, b = by[start-1, c], by[end-1, c]
        row: dict[str, Any] = dict(cohort=c, start_block=start, end_block_exclusive=end,
                   start_seconds=start*data['block_time'], end_seconds=end*data['block_time'],
                   agents=b['agents'], capital_initial_y=b['capital_initial_y'],
                   wealth_start_y=a['wealth_y'], wealth_end_y=b['wealth_y'])
        for field in ['H_y', 'unhedged_y', 'benchmark_pnl_y', 'fees0', 'fees1', 'fee_flow_y', 'flash_cost_y']:
            row[field] = b[field]-a[field]
        row['fee_mtm_change_y'] = b['fee_mtm_y']-a['fee_mtm_y']
        row['fees_window_marked_at_end_y'] = row['fees0']*b['m']+row['fees1']
        credits = [r for r in data['transfers'] if r['cohort'] == c and start <= r['block'] < end]
        row['fee_block_close_flow_y'] = sum(r['fees0']*by[r['block'], c]['m']+r['fees1'] for r in credits)
        for kind in ['mint', 'burn']:
            row[kind+'_count'] = sum(e['kind'] == kind and e['cohort'] == c and start <= e['block'] < end
                                     for e in data['activity'])
        row['lvr_mtm_residual_y'] = row['fee_mtm_change_y']-row['H_y']-row['flash_cost_y']
        row['lvr_flow_residual_y'] = row['fee_flow_y']-row['H_y']-row['flash_cost_y']
        rows.append(row)
    dimensions = {'cohort', 'start_block', 'end_block_exclusive', 'start_seconds', 'end_seconds'}
    for label, members in [('ordinary', ['active', 'passive']), ('all_lp', list(COHORTS))]:
        row = {k: v for k, v in rows[0].items() if k in dimensions}
        row['cohort'] = label
        for k in rows[0]:
            if k not in dimensions:
                row[k] = sum(r[k] for r in rows if r['cohort'] in members)
        rows.append(row)
    for row in rows:
        cap = row['capital_initial_y']
        row['hedged_return_on_initial_capital'] = row['H_y']/cap if cap > 0 else None
    return rows


def replica_rows(data, start=0):
    """Both lifetime levels and true [start,T) window changes, explicitly labelled."""
    end = data['completed_blocks']
    full = summarize_window(data, 0, end)
    final = {r['cohort']: r for r in full}
    result = []
    for estimator, rows in [('lifetime_final', full), ('analysis_window', summarize_window(data, start, end))]:
        total_flow = next(r['fee_flow_y'] for r in rows if r['cohort'] == 'all_lp')
        for row in rows:
            row = row | dict(seed=data['seed'], estimator=estimator, numeraire='token1',
                             H_lifetime_final_y=final[row['cohort']]['H_y'],
                             fee_mtm_lifetime_final_y=final[row['cohort']]['fee_mtm_change_y'])
            row['fee_share_total_event_flow'] = row['fee_flow_y']/total_flow if total_flow > 0 else None
            row['lvr_block_close_residual_y'] = row['fee_block_close_flow_y']-row['H_y']-row['flash_cost_y']
            result.append(row)
    return result


def write_replica_csv(path, rows):
    """Create a non-overwriting, machine-readable table; null ratios stay empty."""
    with Path(path).open('x', newline='') as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
