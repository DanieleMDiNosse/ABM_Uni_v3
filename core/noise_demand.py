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
