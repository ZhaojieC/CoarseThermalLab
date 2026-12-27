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


def dual_polynomial(y, d, contact, endpoint):
    """Quadratic Hermite certificate."""
    y = np.asarray(y, dtype=float)
    h = float(contact)
    e = float(endpoint)

    fh = np.exp(-d * h)
    derivative = -d * fh

    curvature = (
        np.exp(-d * e) - fh - derivative * (e - h)
    ) / (e - h)**2

    return fh + derivative * (y - h) + curvature * (y - h)**2


def test_nonidentification():
    energy = np.arange(4, dtype=float)
    plus = np.array([0.25, 0.0, 0.75, 0.0])
    minus = np.array([0.0, 0.75, 0.0, 0.25])
    delta = np.log(2.0)

    check_close(raw_moments(energy, plus, 2), [1.0, 1.5, 3.0])
    check_close(raw_moments(energy, minus, 2), [1.0, 1.5, 3.0])

    l_plus = transfer_factor(energy, plus, delta)
    l_minus = transfer_factor(energy, minus, delta)

    check_close(l_plus, 7.0 / 16.0)
    check_close(l_minus, 13.0 / 32.0)

    p_a = l_plus / (l_plus + l_minus)
    p_b = l_minus / (l_plus + l_minus)

    check_close(p_a, 14.0 / 27.0)
    check_close(p_b, 13.0 / 27.0)
    check_close((p_a - p_b) / 2.0, 1.0 / 54.0)

    histogram = 0.5 * (plus + minus)
    check_close(histogram, [0.125, 0.375, 0.375, 0.125])

    check_close(
        transfer_factor(energy, histogram, delta),
        27.0 / 64.0,
    )

    free_energy = -np.log(p_a / p_b) / (2.0 * delta)
    check_close(free_energy, -0.05345760195825595)


def test_sharp_envelope():
    delta = np.log(2.0)

    lo, hi = bounded_energy_bounds(
        0.0, 3.0, 1.5, 3.0, delta
    )

    check_close(lo, 13.0 / 32.0)
    check_close(hi, 7.0 / 16.0)

    probability_interval = event_probability_bounds(
        [0.5, 0.5],
        [lo, lo],
        [hi, hi],
        [True, False],
    )

    check_close(probability_interval, [13.0 / 27.0, 14.0 / 27.0])

    risk, accepted = certify_prediction(
        0.5, probability_interval, 0.01
    )

    check_close(risk, 1.0 / 54.0)
    assert not accepted

    reverse = bounded_energy_bounds(
        0.0, 3.0, 1.5, 3.0, -delta
    )

    check_close(reverse, [3.25, 3.5])


def test_boundary_cases():
    check_close(unit_interval_bounds(0.0, 0.0, 3.0), [1.0, 1.0])

    check_close(
        unit_interval_bounds(1.0, 1.0, 3.0),
        [np.exp(-3.0), np.exp(-3.0)],
    )

    check_close(
        unit_interval_bounds(0.5, 0.25, 2.0),
        [np.exp(-1.0), np.exp(-1.0)],
    )

    check_close(unit_interval_bounds(0.5, 0.3, 0.0), [1.0, 1.0])

    try:
        unit_interval_bounds(0.5, 0.1, 2.0)
    except ValueError:
        pass
    else:
        raise AssertionError("Infeasible moment pair was accepted")


def test_dual_certificates():
    y = np.linspace(0.0, 1.0, 101)
    d = 3.0 * np.log(2.0)
    truth = np.exp(-d * y)

    for i in range(1, 20):
        m = i / 20.0

        for j in range(1, 20):
            v = m**2 + (m - m**2) * j / 20.0

            r = (m - v) / (1.0 - m)
            s = v / m

            lower = dual_polynomial(y, d, r, 1.0)
            upper = dual_polynomial(y, d, s, 0.0)

            assert np.max(lower - truth) < 1e-10
            assert np.max(truth - upper) < 1e-10


def test_conditional_refinement():
    delta = np.log(2.0)
    energy = np.arange(4, dtype=float)

    def interval(values):
        values = np.asarray(values, dtype=float)
        return bounded_energy_bounds(
            0.0,
            3.0,
            values.mean(),
            np.mean(values**2),
            delta,
        )

    parent = interval(energy)
    child = 0.5 * (interval(energy[:2]) + interval(energy[2:]))
    truth = np.mean(np.exp(-delta * energy))

    check_close(parent, [0.4496174803233521, 0.48470187024744465])
    check_close(child, [0.460508790026538, 0.47352811963779406])
    check_close(truth, 0.46875)

    assert parent[0] <= child[0] <= truth
    assert truth <= child[1] <= parent[1]

    reduction = 1.0 - np.diff(child)[0] / np.diff(parent)[0]
    check_close(reduction, 0.628913894771314)


def test_unbounded_heating():
    c = np.log(2.0)
    exponential_moments = []

    for b in (2.0, 4.0, 16.0, 32.0):
        a = 1.0 - 1.0 / (b - 1.0)
        w = 1.0 / (1.0 + (b - 1.0)**2)

        energy = np.array([a, b])
        probability = np.array([1.0 - w, w])

        check_close(
            raw_moments(energy, probability, 2),
            [1.0, 1.0, 2.0],
        )

        # Add independent Uniform(0, 1) noise analytically.
        continuous_factor = (
            transfer_factor(energy, probability, -c)
            * np.expm1(c) / c
        )
        exponential_moments.append(continuous_factor)

    assert np.all(np.diff(exponential_moments) > 0)
    assert exponential_moments[-1] > 6.4e6


def test_harmonic_transfer():
    # Two macrostates with independent quadratic hidden modes.
    # The reference probabilities are supplied explicitly.
    beta0 = 1.0
    beta = 1.7
    delta = beta - beta0

    offsets = np.array([0.0, 0.8])
    dimensions = np.array([2.0, 4.0])
    p0 = np.array([0.4, 0.6])

    conditional = (
        np.exp(-delta * offsets)
        * (beta0 / beta) ** (dimensions / 2.0)
    )

    predicted = p0 * conditional
    predicted /= predicted.sum()

    # Recover the temperature-independent degeneracy factors.
    degeneracy = (
        p0 * np.exp(beta0 * offsets)
        * beta0 ** (dimensions / 2.0)
    )

    exact = (
        degeneracy * np.exp(-beta * offsets)
        * beta ** (-dimensions / 2.0)
    )
    exact /= exact.sum()

    check_close(predicted, exact)


def test_positive_spectrum_network():
    # Synthetic reference distribution with four equally
    # weighted joint observations.
    x = np.array([-1.0, -1.0, 1.0, 1.0])
    target = np.eye(4)
    weights = np.zeros(4)
    bias = np.zeros(4)

    def forward(inputs):
        logits = inputs[:, None] * weights + bias
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        return probabilities / probabilities.sum(
            axis=1, keepdims=True
        )

    for _ in range(80):
        probabilities = forward(x)
        gradient = (probabilities - target) / len(x)
        grad_w = (gradient * x[:, None]).sum(axis=0)
        grad_b = gradient.sum(axis=0)

        weights -= 0.5 * grad_w
        bias -= 0.5 * grad_b

    predicted = forward(np.array([-1.0, 1.0]))
    energy = np.arange(4, dtype=float)
    factor = predicted @ np.exp(-np.log(2.0) * energy)

    assert np.all(predicted > 0.0)
    check_close(predicted.sum(axis=1), [1.0, 1.0])

    check_close(
        predicted @ energy,
        [0.5511307929756538, 2.448869207024346],
    )
    check_close(
        factor,
        [0.7356194644755973, 0.20188053552440266],
    )


def run_all_tests():
    tests = [
        test_nonidentification,
        test_sharp_envelope,
        test_boundary_cases,
        test_dual_certificates,
        test_conditional_refinement,
        test_unbounded_heating,
        test_harmonic_transfer,
        test_positive_spectrum_network,
    ]

    for test in tests:
        test()
        print("PASS", test.__name__)

    print("All analytical fixtures passed.")


if __name__ == "__main__":
    run_all_tests()
