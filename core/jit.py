"""Inventory-aware, deterministic JIT sizing in token1.

The execution convention is a single-band mint, one target swap, immediate burn
and net settlement at the current CEX midprice. No gas, CEX spread, future price
forecast or additional financing constraint is silently introduced here.
"""
import math
import random
from dataclasses import dataclass

import numpy as np

from core.utils import minted_amounts_at_S


@dataclass(frozen=True)
class JITQuote:
    liquidity: float
    inventory_y: float
    fees_y: float
    flash_cost_y: float
    profit_y: float


def _number(name, value, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (value <= 0 if positive else value < 0)):
        raise ValueError(f'Invalid JIT {name}: require finite {"positive" if positive else "nonnegative"} value')
    return float(value)


def _coordinates(*, side, amount_in, fee_rate, cex_price, flash_rate,
                 sqrt_price, lower_sqrt, upper_sqrt, existing_liquidity):
    amount = _number('amount_in', amount_in, positive=True)
    fee = _number('fee_rate', fee_rate)
    mark = _number('cex_price', cex_price, positive=True)
    rate = _number('flash_rate', flash_rate)
    price = _number('sqrt_price', sqrt_price, positive=True)
    lower = _number('lower_sqrt', lower_sqrt, positive=True)
    upper = _number('upper_sqrt', upper_sqrt, positive=True)
    existing = _number('existing_liquidity', existing_liquidity, positive=True)
    if fee >= 1 or not lower <= price <= upper or lower >= upper:
        raise ValueError('Invalid JIT fee or single-band price interval')
    if side == 'Y_to_X':
        u, distance, input_value, output_value = price, upper-price, 1., mark
    elif side == 'X_to_Y':
        u, distance, input_value, output_value = 1/price, 1/lower-1/price, mark, 1.
    else:
        raise ValueError('Invalid JIT swap side')
    x, y = minted_amounts_at_S(1., lower, upper, price)
    cost_per_L = rate*(x*mark+y)
    if not all(math.isfinite(v) for v in (u, distance, input_value, output_value, cost_per_L)):
        raise ValueError('Nonfinite JIT derived units')
    return amount, fee, existing, u, distance, input_value, output_value, cost_per_L


def evaluate_jit_liquidity(liquidity, **params):
    """Value fees + principal inventory change - flash cost, all in token1.

    With u=S for token1 input and u=1/S for token0 input, the in-band move
    is du=min((1-f)*Q/(E+L), distance to the exit boundary). The inventory
    increments are +L*du input tokens and -L*du/[u*(u+du)] output tokens.
    Outside this band the JIT position earns nothing and stays at its boundary
    composition, so no forecast of the rest of the swap is required.
    """
    L = _number('liquidity', liquidity)
    amount, fee, existing, u, distance, v_in, v_out, c = _coordinates(**params)
    if L == 0:
        return JITQuote(0., 0., 0., 0., 0.)
    total = existing+L
    if not math.isfinite(total):
        raise ValueError('Nonfinite JIT total liquidity')
    retained = 1-fee
    move = min(retained*amount/total, distance)
    inventory = L*move*(v_in-v_out/(u*(u+move)))
    consumed = min(amount, total*distance/retained)
    fees = consumed*fee*(L/total)*v_in
    cost = L*c
    profit = inventory+fees-cost
    if not all(math.isfinite(v) for v in (inventory, fees, cost, profit)):
        raise ValueError('Nonfinite JIT round-trip value')
    return JITQuote(L, inventory, fees, cost, profit)


def choose_jit_liquidity(*, max_liquidity, **params):
    """Maximize the full net objective, including no participation.

    Crossing profit is linear in L. In the full-input-in-band branch let
    z=L/(E+L), alpha=(1-f)*Q/(E*u), A=Q*v_in,
    B=(1-f)*Q*v_out/u**2, C=c*E and D=1+alpha*(1-z).
    Profit=A*z-B*z/D-C*z/(1-z). Its z derivative is
    A-B*(1+alpha)/D**2-C/(1-z)**2, which is nonincreasing.
    Thus endpoints, the crossing kink and at most one derivative root suffice.
    Bisection uses no random draws, search grid or new optimization dependency.
    """
    cap = _number('max_liquidity', max_liquidity)
    amount, fee, existing, u, distance, v_in, v_out, c = _coordinates(**params)
    zero = evaluate_jit_liquidity(0., **params)
    if cap == 0 or distance <= 0:
        return zero
    if not math.isfinite(existing+cap):
        raise ValueError('Nonfinite JIT total liquidity')
    kink = max(0., amount*(1-fee)/distance-existing)
    candidates = [zero, evaluate_jit_liquidity(cap, **params)]
    if 0 < kink < cap:
        candidates.append(evaluate_jit_liquidity(kink, **params))
    if kink < cap:
        lo = kink/(existing+kink)
        hi = min(cap/(existing+cap), math.nextafter(1., 0.))
        alpha = (1-fee)*amount/(existing*u)
        A = amount*v_in
        B = (1-fee)*amount*v_out/(u*u)
        C = c*existing
        if not all(math.isfinite(v) for v in (alpha, A, B, C)):
            raise ValueError('Nonfinite JIT objective coefficients')

        def derivative(z):
            D = 1+alpha*(1-z)
            return A-B*(1+alpha)/(D*D)-C/((1-z)*(1-z))

        if lo < hi and derivative(lo) > 0 and derivative(hi) < 0:
            for _ in range(80):
                mid = (lo+hi)/2
                if mid == lo or mid == hi:
                    break
                if derivative(mid) > 0:
                    lo = mid
                else:
                    hi = mid
            z = (lo+hi)/2
            candidates.append(evaluate_jit_liquidity(min(cap, existing*z/(1-z)), **params))
    # Equal profit favors less borrowing; zero wins a zero-profit tie.
    return max(candidates, key=lambda q: (q.profit_y, -q.liquidity))


class AtomicJITCheckpoint:
    """Undo the current mint/swap/burn while preserving live object identities.

    Copy current LP/position state and arrays, never entire simulation histories.
    Histories are append-only in this path: retaining their lengths suffices.
    Ledger fee rows are mutable only for its current block, so snapshot those
    keys explicitly rather than scanning/copying all previously accrued rows.
    The runner separately restores nonlocal scalar counters and stages logs.
    """

    def __init__(self, *, pool, reference, agents, buckets, shadow_arrays,
                 pending_ids, accounting, accumulators, append_only, mappings):
        from core.accounting import COHORTS, TAKERS

        self.pending_ids = pending_ids
        self._pending = set(pending_ids)
        self._objects = []
        self._lists = []
        self._maps = []
        self._rows = []
        self._history = [(items, len(items)) for items in append_only]
        self._arrays = [(array, array.copy()) for array in shadow_arrays]
        self._numpy_rng = np.random.get_state()
        self._python_rng = random.getstate()

        def obj(item):
            self._objects.append((item, dict(vars(item))))

        def sequence(items):
            self._lists.append((items, list(items)))

        def mapping(items):
            self._maps.append((items, dict(items)))

        obj(pool)
        obj(pool.bidx)
        mapping(pool.liquidity_net)
        obj(reference)
        mapping(buckets)
        for bucket in buckets.values():
            sequence(bucket)
        for agent in agents:
            obj(agent)
            obj(agent.rebalancer)
            sequence(agent.positions)
            for position in agent.positions:
                obj(position)
        for accumulator in accumulators:
            obj(accumulator)
        for items in mappings:
            mapping(items)
        if accounting is not None:
            obj(accounting)
            mapping(accounting.flow)
            for items in (accounting.swaps, accounting.segments, accounting.financing, accounting.activity):
                self._history.append((items, len(items)))
            keys = [(accounting.block, taker) for taker in TAKERS]
            for items, selected in [
                (accounting.paid, keys),
                (accounting.transfers, [key+(cohort,) for key in keys for cohort in COHORTS]),
            ]:
                for key in selected:
                    row = items.get(key)
                    self._rows.append((items, key, row, dict(row) if row is not None else None))

    def restore(self):
        """Restore in place; remove provisional objects and ledger entries."""
        for item, attributes in self._objects:
            item.__dict__.clear()
            item.__dict__.update(attributes)
        for items, saved in self._maps:
            items.clear()
            items.update(saved)
        for items, saved in self._lists:
            items[:] = saved
        for items, length in self._history:
            del items[length:]
        for items, key, row, saved in self._rows:
            if row is None:
                items.pop(key, None)
            else:
                row.clear()
                row.update(saved)
                items[key] = row
        for array, saved in self._arrays:
            array[...] = saved
        self.pending_ids.clear()
        self.pending_ids.update(self._pending)
        np.random.set_state(self._numpy_rng)
        random.setstate(self._python_rng)
