import numpy as np


def check_close(actual, expected, atol=1e-12):
    np.testing.assert_allclose(
        actual, expected, rtol=1e-11, atol=atol
    )


def raw_moments(energy, probability, order):
    energy = np.asarray(energy, dtype=float)
    probability = np.asarray(probability, dtype=float)

    if energy.shape != probability.shape:
        raise ValueError("Energy and probability shapes differ")
    if np.any(probability < 0):
        raise ValueError("Negative probability")
    check_close(probability.sum(), 1.0)

    return np.array([
        probability @ (energy ** j)
        for j in range(order + 1)
    ])


def transfer_factor(energy, probability, delta):
    energy = np.asarray(energy, dtype=float)
    probability = np.asarray(probability, dtype=float)
    return float(probability @ np.exp(-delta * energy))


def unit_interval_bounds(mean, second, d):
    """Sharp bounds for E[exp(-d Y)] with 0 <= Y <= 1."""
    mean = float(mean)
    second = float(second)
    d = float(d)
    tol = 1e-13

    if not np.all(np.isfinite([mean, second, d])):
        raise ValueError("Inputs must be finite")
    if d < 0:
        raise ValueError("d must be nonnegative")
    if not (-tol <= mean <= 1.0 + tol):
        raise ValueError("Infeasible mean")
    if second < mean * mean - tol or second > mean + tol:
        raise ValueError("Infeasible second moment")

    mean = float(np.clip(mean, 0.0, 1.0))
    second = float(np.clip(second, mean * mean, mean))

    if d == 0.0:
        return 1.0, 1.0

    if mean == 0.0 or mean == 1.0:
        value = float(np.exp(-d * mean))
        return value, value

    if second == mean * mean:
        value = float(np.exp(-d * mean))
        return value, value

    r = (mean - second) / (1.0 - mean)
    s = second / mean

    lower = (
        (1.0 - mean) * np.exp(-d * r)
        + (mean - r) * np.exp(-d)
    ) / (1.0 - r)

    upper = (
        1.0 - mean / s
        + (mean / s) * np.exp(-d * s)
    )

    if lower > upper + 1e-11:
        raise ArithmeticError("Endpoint order violated")

    return float(lower), float(upper)


def bounded_energy_bounds(a, b, mean_e, second_e, delta):
    """Sharp bounds for a bounded physical energy interval."""
    if not b > a:
        raise ValueError("Energy support requires a < b")

    width = b - a

    if delta >= 0:
        m = (mean_e - a) / width
        v = (second_e - 2.0 * a * mean_e + a * a) / width**2
        scale = np.exp(-delta * a)
    else:
        m = (b - mean_e) / width
        v = (second_e - 2.0 * b * mean_e + b * b) / width**2
        scale = np.exp(-delta * b)

    lo, hi = unit_interval_bounds(m, v, abs(delta) * width)
    return np.array([scale * lo, scale * hi])


def event_probability_bounds(p0, lower, upper, mask):
    """Independent conditional ambiguity sets."""
    p0 = np.asarray(p0, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    mask = np.asarray(mask, dtype=bool)

    if not (p0.shape == lower.shape == upper.shape == mask.shape):
        raise ValueError("Inconsistent cell arrays")
    if np.any(p0 < 0) or np.any(lower < 0):
        raise ValueError("Negative reference mass or factor")
    if np.any(lower > upper):
        raise ValueError("Inverted interval")
    check_close(p0.sum(), 1.0)

    a_lo = p0[mask] @ lower[mask]
    a_hi = p0[mask] @ upper[mask]
    b_lo = p0[~mask] @ lower[~mask]
    b_hi = p0[~mask] @ upper[~mask]

    if a_lo + b_hi <= 0 or a_hi + b_lo <= 0:
        raise ValueError("Undefined normalization")

    return np.array([
        a_lo / (a_lo + b_hi),
        a_hi / (a_hi + b_lo),
    ])


def certify_prediction(prediction, interval, tolerance):
    if tolerance < 0:
        raise ValueError("Negative tolerance")

    lo, hi = interval
    if lo > hi:
        raise ValueError("Invalid interval")

    risk = max(abs(prediction - lo), abs(prediction - hi))
    return risk, risk <= tolerance

