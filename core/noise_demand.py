"""Pure fee- and all-in-cost-sensitive expected noise arrivals, without sampling or state."""

import math
from numbers import Real

VALID_NOISE_DEMAND_MODES = ("fee_only", "all_in_cex")


def _validate_finite_real(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number, not a boolean")
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite representable real number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def noise_arrival_rate(reference_rate: float, fee: float, kappa: float) -> float:
    """Return expected noise count per one-second microstep.

    ``reference_rate`` is the expected count at the fixed one-basis-point
    anchor. ``fee`` is an input fraction (1 bps = 0.0001), while ``kappa``
    has units of inverse basis points. The response is
    ``reference_rate * exp(-kappa * (10000 * fee - 1))``.

    Inputs must be finite real numbers, not booleans, with reference_rate
    and kappa nonnegative and 0 <= fee < 1. All inputs are validated even
    on exact-return paths. Zero kappa or the exact anchor preserves the
    reference rate exactly; zero reference demand returns exact zero.

    No cap, floor or epsilon is applied. Floating-point underflow may
    produce zero even for positive reference demand; this is numerical
    underflow, not an assertion of exactly zero economic demand. Overflow
    of the exponent, exponential or final rate raises ValueError.
    """
    for name, value in (
        ("reference_rate", reference_rate), ("fee", fee), ("kappa", kappa)
    ):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a finite real number, not a boolean")
        try:
            finite = math.isfinite(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite representable real number") from exc
        if not finite:
            raise ValueError(f"{name} must be finite")

    if reference_rate < 0:
        raise ValueError("reference_rate must be >= 0")
    if not 0 <= fee < 1:
        raise ValueError("fee must satisfy 0 <= fee < 1 (input fraction)")
    if kappa < 0:
        raise ValueError("kappa must be >= 0 (inverse basis points)")

    if reference_rate == 0 or kappa == 0 or fee == 0.0001:
        return reference_rate

    exponent = -float(kappa) * (10000.0 * float(fee) - 1.0)
    if not math.isfinite(exponent):
        raise ValueError("noise arrival exponent overflow for finite inputs")
    try:
        result = float(reference_rate) * math.exp(exponent)
    except OverflowError as exc:
        raise ValueError("noise arrival exponential overflow for finite inputs") from exc
    if not math.isfinite(result):
        raise ValueError("noise arrival rate overflow for finite inputs")
    return result


def directional_noise_arrival_rates(
    reference_rate: float,
    fee_x_to_y: float,
    fee_y_to_x: float,
    kappa: float,
) -> tuple[float, float, float, float]:
    """Return directional noise arrival intensities per one-second microstep.

    Splits the total reference rate symmetrically 50/50 across the two swap
    directions at the 1 bps anchor, applying the exponential fee response
    independently to each direction (Baggiani, Herdegen, and Sánchez-Betancourt,
    arXiv:2506.02869v3, Section 2):

        rate_x_to_y = 0.5 * noise_arrival_rate(reference_rate, fee_x_to_y, kappa)
        rate_y_to_x = 0.5 * noise_arrival_rate(reference_rate, fee_y_to_x, kappa)
        total_rate  = rate_x_to_y + rate_y_to_x
        prob_x_to_y = rate_x_to_y / total_rate   (0.5 when total_rate == 0)

    By Poisson superposition/thinning, drawing ``N ~ Poisson(total_rate)`` and
    assigning each arrival to ``X_to_Y`` with probability ``prob_x_to_y`` is
    distributionally identical to two independent side-specific Poisson
    processes with rates ``rate_x_to_y`` and ``rate_y_to_x``. When
    ``fee_x_to_y == fee_y_to_x``, ``total_rate`` equals
    ``noise_arrival_rate(reference_rate, fee_x_to_y, kappa)`` and
    ``prob_x_to_y == 0.5`` exactly.
    """
    try:
        full_x_to_y = noise_arrival_rate(reference_rate, fee_x_to_y, kappa)
    except ValueError as exc:
        msg = str(exc)
        if msg.startswith("fee "):
            raise ValueError(msg.replace("fee ", "fee_x_to_y ", 1)) from exc
        raise

    try:
        full_y_to_x = noise_arrival_rate(reference_rate, fee_y_to_x, kappa)
    except ValueError as exc:
        msg = str(exc)
        if msg.startswith("fee "):
            raise ValueError(msg.replace("fee ", "fee_y_to_x ", 1)) from exc
        raise

    rate_x_to_y = 0.5 * float(full_x_to_y)
    rate_y_to_x = 0.5 * float(full_y_to_x)
    total_rate = rate_x_to_y + rate_y_to_x
    if not math.isfinite(total_rate):
        raise ValueError("directional noise arrival rate overflow for finite inputs")
    if fee_x_to_y == fee_y_to_x:
        # Preserve exact symmetry and bit-identical total_rate when both sides match.
        return rate_x_to_y, rate_y_to_x, float(full_x_to_y), 0.5
    prob_x_to_y = rate_x_to_y / total_rate if total_rate > 0.0 else 0.5
    return rate_x_to_y, rate_y_to_x, total_rate, prob_x_to_y


def _exp_cost_rate(reference_rate: float, cost_fraction: float, kappa: float) -> float:
    """Evaluate ``reference_rate * exp(-kappa * (10000 * cost_fraction - 1))`` for ``cost_fraction >= 0``."""
    if reference_rate == 0.0 or kappa == 0.0 or cost_fraction == 0.0001:
        return reference_rate
    exponent = -kappa * (10000.0 * cost_fraction - 1.0)
    if not math.isfinite(exponent):
        raise ValueError("noise arrival exponent overflow for finite inputs")
    try:
        result = reference_rate * math.exp(exponent)
    except OverflowError as exc:
        raise ValueError("noise arrival exponential overflow for finite inputs") from exc
    if not math.isfinite(result):
        raise ValueError("noise arrival rate overflow for finite inputs")
    return result


def all_in_cex_noise_arrival_rates(
    reference_rate: float,
    fee_x_to_y: float,
    fee_y_to_x: float,
    kappa: float,
    *,
    dex_price: float,
    oracle_price: float,
) -> tuple[float, float, float, float]:
    """Return CEX-relative all-in execution-cost directional noise arrival intensities.

    Implements the Baggiani-Herdegen-Sánchez-Betancourt (arXiv:2506.02869v3,
    Section 2) exponential arrival intensity in total execution cost relative to
    the external CEX midprice ``m = oracle_price``, anchored at 1 bps
    (``0.0001``) with semi-elasticity ``kappa`` (in bps^-1):

        c_{X->Y} = max(0, 1 - (1 - fee_{X->Y}) * (P / m))
        c_{Y->X} = max(0, (P / m) / (1 - fee_{Y->X}) - 1)
        rate_d   = 0.5 * reference_rate * exp(-kappa * (10000 * c_d - 1))

    Non-negative excess-cost clamping (``max(0, .)``) prevents double-counting
    profitable arbitrage opportunities alongside the explicit arbitrageur and
    smart router on static/symmetric schedules, while remaining inactive under
    Betancourt optimal fees (where both directional costs stay strictly positive
    at ``>= 1 / (10000 * kappa) - O(eps)``).
    """
    ref = _validate_finite_real(reference_rate, name="reference_rate")
    f_xy = _validate_finite_real(fee_x_to_y, name="fee_x_to_y")
    f_yx = _validate_finite_real(fee_y_to_x, name="fee_y_to_x")
    kap = _validate_finite_real(kappa, name="kappa")
    P = _validate_finite_real(dex_price, name="dex_price")
    m = _validate_finite_real(oracle_price, name="oracle_price")

    if ref < 0.0:
        raise ValueError("reference_rate must be >= 0")
    if not (0.0 <= f_xy < 1.0):
        raise ValueError("fee_x_to_y must satisfy 0 <= fee_x_to_y < 1 (input fraction)")
    if not (0.0 <= f_yx < 1.0):
        raise ValueError("fee_y_to_x must satisfy 0 <= fee_y_to_x < 1 (input fraction)")
    if kap < 0.0:
        raise ValueError("kappa must be >= 0 (inverse basis points)")
    if P <= 0.0:
        raise ValueError("dex_price must be > 0")
    if m <= 0.0:
        raise ValueError("oracle_price must be > 0")

    if ref == 0.0 or kap == 0.0:
        half = 0.5 * ref
        return half, half, ref, 0.5

    ratio = P / m
    cost_x_to_y = max(0.0, 1.0 - (1.0 - f_xy) * ratio)
    cost_y_to_x = max(0.0, ratio / (1.0 - f_yx) - 1.0)

    full_x_to_y = _exp_cost_rate(ref, cost_x_to_y, kap)
    full_y_to_x = _exp_cost_rate(ref, cost_y_to_x, kap)

    rate_x_to_y = 0.5 * full_x_to_y
    rate_y_to_x = 0.5 * full_y_to_x
    total_rate = rate_x_to_y + rate_y_to_x
    if not math.isfinite(total_rate):
        raise ValueError("all-in noise arrival rate overflow for finite inputs")
    if rate_x_to_y == rate_y_to_x:
        return rate_x_to_y, rate_y_to_x, total_rate, 0.5
    prob_x_to_y = rate_x_to_y / total_rate if total_rate > 0.0 else 0.5
    return rate_x_to_y, rate_y_to_x, total_rate, prob_x_to_y
