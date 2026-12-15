"""A06 opt-in observer: select Python call/return events, not global profiling.

Reuse the frozen indexed observer's draw and funnel logic. Its profile installer
is adapted to a selective trace: only the two exact scheduler code objects get
a local return callback, and no line/opcode or C-call events are observed.
No production code object, economic state or RNG stream is modified.
"""
from __future__ import annotations

import sys
from types import CodeType
from unittest.mock import patch

from scripts.analysis import arrival_observer_indexed as indexed
from scripts.run import simulate


def _target_codes(root):
    """Fail closed if the two nested scheduler code identities are not unique."""
    def one(parent, name):
        found = [code for code in parent.co_consts if isinstance(code, CodeType) and code.co_name == name]
        if len(found) != 1:
            raise ValueError('Selective observer target code drift: '+name)
        return found[0]
    mempool = one(root, 'execute_mempool_orders')
    return mempool, one(mempool, '_exec_one')


class _SelectiveTrace:
    """Ignore unrelated frames; selected frames receive call/return only.

    Use identity tests, not code hashing/equality, on this hot dispatch path.
    """

    def __init__(self, codes, callback):
        self.mempool, self.execute = codes
        self.callback = callback

    def dispatch(self, frame, event, arg):
        code = frame.f_code
        if code is self.mempool or code is self.execute:
            frame.f_trace_lines = False
            frame.f_trace_opcodes = False
            self.callback(frame, event, arg)
            return self.finish
        return None

    def finish(self, frame, event, arg):
        if event == 'return':
            self.callback(frame, event, arg)
        return self.finish


def observe_simulation(params, *, include_slippage=False):
    """Preserve indexed observer output, optionally adding A06 slippage counts.

    Python's global trace sees Python calls, but only target frames are traced
    locally. Existing traces/profilers are refused, not overwritten. All hooks
    are scoped and restored on simulator, callback and validation exceptions.
    """
    if sys.getprofile() is not None or sys.gettrace() is not None:
        raise RuntimeError('Selective observer requires an unprofiled, untraced single-process caller')
    codes = _target_codes(simulate.__code__)
    original_trace = sys.settrace
    rejects = {}

    def install(callback):
        if callback is None:
            original_trace(None)
            return

        def selected(frame, event, arg):
            callback(frame, event, arg)
            if include_slippage and frame.f_code is codes[0]:
                values, outer = frame.f_locals, frame.f_back.f_locals
                block = outer['t']
                counts = {role: int(values['total_'+role+'_swaps_skipped']) for role in ['smart', 'noise']}
                if event == 'call':
                    rejects[block] = counts
                else:
                    rejects[block] = {role: counts[role]-rejects[block][role] for role in counts}

        original_trace(_SelectiveTrace(codes, selected).dispatch)

    # The original observer still owns Poisson wrappers, call-site drift guards,
    # final coverage/native checks and its try/finally installer protocol.
    with patch.object(indexed.sys, 'setprofile', install):
        try:
            native, draws, blocks = indexed.observe_simulation(params)
        finally:
            original_trace(None)
    if include_slippage:
        if set(rejects) != set(range(params['T'])):
            raise ValueError('Incomplete slippage observation')
        for row in blocks:
            row.update({role+'_slippage_reject': rejects[row['block']][role] for role in ['smart', 'noise']})
    return native, draws, blocks
