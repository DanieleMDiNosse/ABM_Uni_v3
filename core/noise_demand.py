"""Pure fee-sensitive expected noise arrivals, without sampling or state."""

import math
from numbers import Real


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
