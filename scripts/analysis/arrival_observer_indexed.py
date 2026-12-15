"""Opt-in A06 observer: original A03 semantics with indexed block draw totals.

The frozen A03 observer remains the independent oracle. Draw ordering, original
Poisson values, profiling boundaries and hooks are unchanged; each draw updates
one keyed total rather than scanning the retained draw history at each block.
"""
from __future__ import annotations

import inspect
import sys
from collections import defaultdict
from unittest.mock import patch

import numpy as np

from core.randomness import IndexedRandomness
from scripts.analysis.audit_arrivals import LEGACY_VARIABLES, RATES
from scripts.run import simulate


class _DrawLog(list):
    """Retain every draw in order and its O(1) per-block/domain running count."""

    def __init__(self):
        super().__init__()
        self.totals = defaultdict(int)

    def append(self, row):
        super().append(row)
        self.totals[row['block'], row['domain']] += row['value']


def observe_simulation(params):
    """Return native output, original Poisson draws and per-block funnel counts.

    Fail closed if the five legacy call sites drift. Hooks are restored on errors.
    LP legacy missing draws remain absent, never replaced by synthetic zero draws.
    """
    if sys.getprofile() is not None:
        raise RuntimeError('A03 observer requires an unprofiled single-process caller')
    source, first = inspect.getsourcelines(simulate)
    sites = {}
    for variable, domain in LEGACY_VARIABLES.items():
        lines = [first+i for i, line in enumerate(source) if 'np.random.poisson('+variable+')' in line]
        if len(lines) != 1:
            raise ValueError('Poisson instrumentation call-site drift: '+domain)
        sites[lines[0]] = domain
    draws, blocks, pending = _DrawLog(), {}, {}
    poisson, indexed_draw = np.random.poisson, IndexedRandomness.draw

    def observed_poisson(mean, *args, **kwargs):
        current = inspect.currentframe()
        if current is None or current.f_back is None:
            raise RuntimeError('Python frame support is required for A03')
        frame = current.f_back
        value = poisson(mean, *args, **kwargs)
        if frame.f_code is simulate.__code__:
            domain = sites.get(frame.f_lineno)
            if domain is None or args or kwargs:
                raise ValueError('Unexpected production Poisson call')
            loc = frame.f_locals
            draws.append(dict(domain=domain, block=loc['t'],
                              second=loc['t']*loc['block_time']+loc['k'] if domain.endswith('arrivals') else None,
                              mean=float(mean), value=int(value)))
        return value

    def observed_indexed(self, domain, key, distribution, *args, **kwargs):
        value = indexed_draw(self, domain, key, distribution, *args, **kwargs)
        if domain in RATES:
            if distribution != 'poisson' or len(args) != 1 or kwargs:
                raise ValueError('Unexpected indexed arrival signature')
            second = int(key[0]) if domain.endswith('arrivals') else None
            block = int(key[0])//params['block_time'] if second is not None else int(key[0])
            draws.append(dict(domain=domain, block=block,
                              second=second, mean=float(args[0]), value=int(value)))
        return value

    def profile(frame, event, _arg):
        if frame.f_code.co_filename != simulate.__code__.co_filename:
            return
        name = frame.f_code.co_name
        if name == 'execute_mempool_orders' and event == 'call':
            loc = frame.f_back.f_locals
            t = loc['t']
            lps = {lp.id: lp for lp in loc['LPs']}
            due = [loc['LPs'][i] for i in loc['due']]
            row = dict(block=t, passive_burn_slots=sum(len(lp.positions) for lp in due if lp.is_passive),
                       narrow_candidates=sum(not lp.is_passive for lp in due),
                       passive_candidates=sum(bool(lp.is_passive) for lp in due))
            for cohort in ['narrow_mint', 'passive_mint', 'passive_burn', 'active_burn', 'recenter']:
                row[cohort+'_queued'] = row[cohort+'_exec'] = 0
            for role in ['smart', 'noise']:
                row[role+'_arrivals'] = draws.totals[t, role+'_arrivals']
                row[role+'_queued'] = sum(o.get('type') == 'swap' and o.get('agent') == role
                                          for o in loc['mempool_orders'])
            for o in loc['mempool_orders']:
                typ = o['type']
                if typ in ['lp_mint', 'lp_burn']:
                    passive = lps[o['lp_id']].is_passive
                    cohort = ('passive_' if passive else ('narrow_' if typ == 'lp_mint' else 'active_'))+typ[3:]
                    row[cohort+'_queued'] += 1
                elif typ == 'lp_recenter':
                    row['recenter_queued'] += 1
            blocks[t] = row
        elif name == '_exec_one' and event in ['call', 'return']:
            loc = frame.f_locals
            o = loc['o']
            if o['type'] not in ['lp_mint', 'lp_burn', 'lp_recenter']:
                return
            parent = frame.f_back.f_locals
            if event == 'call':
                pending[id(frame)] = parent['executed_lp_events']
            else:
                before = pending.pop(id(frame))
                delta = parent['executed_lp_events']-before
                outer = frame.f_back.f_back.f_locals
                if o['type'] == 'lp_recenter':
                    cohort = 'recenter'
                else:
                    lp = next(lp for lp in outer['LPs'] if lp.id == o['lp_id'])
                    prefix = 'passive_' if lp.is_passive else ('narrow_' if o['type'] == 'lp_mint' else 'active_')
                    cohort = prefix+o['type'][3:]
                blocks[outer['t']][cohort+'_exec'] += delta
        elif name == 'execute_mempool_orders' and event == 'return':
            outer, loc = frame.f_back.f_locals, frame.f_locals
            row = blocks[outer['t']]
            for role in ['smart', 'noise']:
                row[role+'_cex_exec'] = int(outer['sr_cex_execs_this']) if role == 'smart' else 0
                row[role+'_dex_exec'] = int(loc['executed_'+role+'_swaps'])
                row[role+'_prequeue_noop'] = row[role+'_arrivals']-row[role+'_queued']-row[role+'_cex_exec']
                row[role+'_postqueue_noop'] = row[role+'_queued']-row[role+'_dex_exec']

    with (patch.object(np.random, 'poisson', observed_poisson),
          patch.object(IndexedRandomness, 'draw', observed_indexed)):
        try:
            sys.setprofile(profile)
            out = simulate(**params)
        finally:
            sys.setprofile(None)
    if len(blocks) != params['T'] or pending:
        raise ValueError('Incomplete scheduler observation')
    ordered = [blocks[t] for t in range(params['T'])]
    for role in ['smart', 'noise']:
        native = out['total_smart_router_swaps' if role == 'smart' else 'total_noise_trader_swaps']
        if sum(b[role+'_dex_exec']+b[role+'_cex_exec'] for b in ordered) != native:
            raise ValueError('Observer/native execution count mismatch')
    return out, draws, ordered

