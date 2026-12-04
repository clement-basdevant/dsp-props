"""Hypothesis strategies for operator parameters: filter coefficients, rate pairs and options.

A declaration fixes its parameters, so a fault that shows only for other
parameter values (an order-0 filter, a numerator shorter than the
denominator, a rate of 1, a window or a padding mode other than the default)
is invisible to the relations. These strategies, used with ``dp.family``,
draw the parameters too. They shrink towards the degenerate cases that break
DSP code most often: order 0, a single coefficient, ``a[0] = 1``,
``L = M = 1``, the rectangular window, zero padding.
"""

from __future__ import annotations

from math import gcd

import numpy as np
from hypothesis import strategies as st

# Readable coefficients, simplest first (Hypothesis shrinks a sampled value towards the first).
COEFFICIENTS = [1.0, 0.5, -1.0, 0.0, 2.0, -0.25, 0.75, -1.5, 0.125]
# Pole radii, shrinking towards 0.5; 0 gives a pure delay in the recursion.
POLE_RADII = [0.5, 0.0, 0.3, 0.9, 0.95, 0.99]
# Leading denominator coefficients: implementations must normalise by a[0].
LEADING = [1.0, 2.0, 0.5, -1.0, 4.0]
# Imaginary parts of complex taps, 0 first (a complex filter shrinks towards a real one).
IMAGINARY_PARTS = [0.0, 1.0, -1.0, 0.5, -0.25, 2.0]
# Phases of the leading coefficient of a complex filter (a[0] or the gain k), 1 first.
LEADING_PHASES = [1.0, 1j, -1j, 0.5 + 0.5j]
# Zero radii: inside, on (notches) and outside (non-minimum phase) the unit circle.
ZERO_RADII = [0.5, 1.0, 0.0, 2.0, 0.9]


def fir_taps(max_taps: int = 16, complex_coefficients: bool = False) -> st.SearchStrategy[np.ndarray]:
    """FIR coefficients ``b``: 1 to ``max_taps`` taps, at least one of them non-zero.

    With ``complex_coefficients=True`` each tap is ``re + 1j * im``, both
    parts drawn among the same readable values; the imaginary parts shrink
    to 0, and taps whose imaginary parts are all 0 are returned as a real
    array (the simplest member of the family is a real filter).
    """
    if not complex_coefficients:
        return (st.lists(st.sampled_from(COEFFICIENTS), min_size=1, max_size=max_taps)
                .filter(lambda b: any(b)).map(lambda b: np.array(b, dtype=float)))
    tap = st.tuples(st.sampled_from(COEFFICIENTS), st.sampled_from(IMAGINARY_PARTS))
    return (st.lists(tap, min_size=1, max_size=max_taps)
            .map(lambda taps: _real_if_real(np.array([complex(re, im) for re, im in taps])))
            .filter(lambda b: bool(np.any(b))))


def _real_if_real(v: np.ndarray) -> np.ndarray:
    """``v`` as a real array when its imaginary parts are exactly 0, as it is otherwise."""
    return v.real.copy() if np.iscomplexobj(v) and not np.any(v.imag) else v


@st.composite
def _roots(draw, count: int, radii, complex_coefficients: bool = False):
    """``count`` roots of modulus in ``radii``: real, or complex.

    For real coefficients the complex roots come in conjugate pairs. With
    ``complex_coefficients`` a complex root may also come alone, so any
    mix shows up, such as real poles with complex zeros that are not
    conjugate; real roots come first, so a failure shrinks towards them.
    """
    roots: list[complex] = []
    while len(roots) < count:
        r = draw(st.sampled_from(radii))
        room = count - len(roots) >= 2
        if complex_coefficients:
            kind = draw(st.sampled_from(["real", "complex", "pair"] if room else ["real", "complex"]))
        else:
            kind = "pair" if room and draw(st.booleans()) else "real"
        if kind == "real":
            roots.append(r * draw(st.sampled_from([1.0, -1.0])))
        elif kind == "pair":
            theta = draw(st.floats(0.05, np.pi - 0.05))
            p = r * np.exp(1j * theta)
            roots += [p, np.conj(p)]
        else:
            theta = draw(st.floats(0.05, 2 * np.pi - 0.05).filter(lambda t: abs(t - np.pi) > 0.05))
            roots.append(r * np.exp(1j * theta))
    return roots


def _polynomial(roots) -> np.ndarray:
    """Monic coefficients with these roots, real when the roots are real or conjugate pairs."""
    if not roots:
        return np.ones(1)
    c = np.poly(roots)
    if np.iscomplexobj(c) and _conjugate_closed(roots):
        c = c.real.copy()  # exact pairs: the imaginary parts are rounding
    return c


def _conjugate_closed(roots) -> bool:
    rest = [complex(r) for r in roots]
    while rest:
        r = rest.pop()
        if r.imag == 0:
            continue
        c = r.conjugate()
        if c not in rest:
            return False
        rest.remove(c)
    return True


@st.composite
def iir_coefficients(draw, max_order: int = 6, max_numerator: int | None = None,
                     radii=tuple(POLE_RADII), complex_coefficients: bool = False, output: str = "ba"):
    """Stable ``(b, a)``: denominators of order 0 to ``max_order``, numerators of any length.

    The poles are real or complex-conjugate pairs of radius in ``radii``
    (up to 0.99 by default: close to the unit circle, but not so close that
    the impulse response outgrows the checks); the numerator has 1 to
    ``max_numerator`` coefficients (default ``max_order + 2``), so it is
    shorter than, as long as, or longer than the denominator; ``a[0]`` is not
    always 1. Order 0 (``a = [a0]``) is a gain, or an FIR filter.

    ``complex_coefficients=True`` draws filters with complex coefficients:
    each pole is real, complex alone or one of a conjugate pair, the taps of
    ``b`` are complex (``fir_taps(..., complex_coefficients=True)``) and
    ``a[0]`` may be imaginary. Real filters are members too, and failures
    shrink towards them. A filter whose coefficients come out real is
    returned with real arrays.

    ``output="zpk"`` returns ``(z, p, k)`` instead, as ``scipy.signal.dlti``
    or ``zpk2tf`` take them: the zeros are drawn as roots too (0 to
    ``max_numerator - 1`` of them, of modulus in ``ZERO_RADII``: inside, on
    and outside the unit circle), real or conjugate pairs, or, with
    ``complex_coefficients``, alone. So real poles come with complex zeros,
    and complex poles with real zeros, in either form.
    """
    if output not in ("ba", "zpk"):
        raise ValueError(f"output must be 'ba' or 'zpk', got {output!r}")
    max_numerator = max_order + 2 if max_numerator is None else max_numerator
    order = draw(st.integers(0, max_order))
    poles = draw(_roots(order, list(radii), complex_coefficients))
    leading = draw(st.sampled_from(LEADING))
    if complex_coefficients:
        leading = leading * draw(st.sampled_from(LEADING_PHASES))
    if output == "zpk":
        zeros = draw(_roots(draw(st.integers(0, max_numerator - 1)), list(ZERO_RADII), complex_coefficients))
        return (_real_if_real(np.array(zeros, dtype=complex)), _real_if_real(np.array(poles, dtype=complex)),
                leading)
    a = leading * _polynomial(poles)
    b = draw(fir_taps(max_numerator, complex_coefficients))
    return b, a


def rate_pairs(max_rate: int = 8) -> st.SearchStrategy[tuple[int, int]]:
    """``(up, down)`` coprime, each in 1..``max_rate``, ``(1, 1)`` included (it shrinks there)."""

    def reduce(pair):
        g = gcd(*pair)
        return pair[0] // g, pair[1] // g

    return st.tuples(st.integers(1, max_rate), st.integers(1, max_rate)).map(reduce)


# Windows that ``scipy.signal.get_window`` builds for any length, rectangular first (it shrinks
# there: the window that changes nothing is the degenerate case).
WINDOW_NAMES = ["boxcar", "hann", "hamming", "blackman", "bartlett", "triang", "flattop", "nuttall",
                "blackmanharris", "bohman", "barthann", "cosine", "parzen", "lanczos"]


def windows(parametric: bool = True) -> st.SearchStrategy:
    """Window specifications as ``scipy.signal.get_window`` takes them: a name or a ``(name, parameter)`` tuple.

    Names first (``"boxcar"`` first), then, with ``parametric=True``,
    ``("kaiser", beta)``, ``("tukey", alpha)`` and ``("gaussian", std)``.
    For an option such as the ``window`` of ``resample``, ``resample_poly``,
    ``firwin`` or ``stft``.
    """
    names = st.sampled_from(WINDOW_NAMES)
    if not parametric:
        return names
    return st.one_of(
        names,
        st.tuples(st.just("kaiser"), st.sampled_from([5.0, 0.0, 8.6, 14.0, 1.5])),
        st.tuples(st.just("tukey"), st.sampled_from([0.5, 0.0, 1.0, 0.25])),
        st.tuples(st.just("gaussian"), st.sampled_from([2.0, 0.5, 7.0])),
    )


# Signal extension modes, zero padding first: ``numpy.pad`` and ``scipy.signal.upfirdn`` names.
# The first nine are linear in the signal (``upfirdn``'s modes); the statistics are not, except
# ``mean``.
LINEAR_EXTENSION_MODES = ["constant", "edge", "reflect", "symmetric", "wrap", "line", "smooth",
                          "antireflect", "antisymmetric"]
STATISTIC_EXTENSION_MODES = ["mean", "median", "minimum", "maximum"]


def extension_modes(linear_only: bool = False) -> st.SearchStrategy[str]:
    """How a signal is extended beyond its ends (``padtype``, ``mode``): ``"constant"`` (zeros) first.

    The linear modes of ``upfirdn`` (``constant``, ``edge``, ``reflect``,
    ``symmetric``, ``wrap``, ``line``, ``smooth``, ``antireflect``,
    ``antisymmetric``), then, unless ``linear_only``, the statistics of
    ``numpy.pad`` (``mean``, ``median``, ``minimum``, ``maximum``): of these
    only ``mean`` keeps the operator linear.
    """
    modes = LINEAR_EXTENSION_MODES if linear_only else LINEAR_EXTENSION_MODES + STATISTIC_EXTENSION_MODES
    return st.sampled_from(modes)
