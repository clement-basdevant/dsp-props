"""Hypothesis alone, no dsp-props: tests of the six operator families of mutants/ (and precision mutants).

Written under the protocol of docs/hypothesis-baseline.md from what each dsp-props declaration
states (inverse, Parseval, causality, transfer function, rates, block processing), not from the
mutants. Each function takes the operator under test and returns its tests, ready to call.
"""

import os

import numpy as np
import scipy.signal as ss
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from numpy.testing import assert_allclose

TOL = dict(rtol=1e-7, atol=1e-9)
SETTINGS = (settings(max_examples=2000, database=None, deadline=None)  # false-alarm check
            if os.environ.get("BASELINE_PROFILE") == "check"
            else settings(max_examples=200, derandomize=True, database=None, deadline=None))
amp = st.floats(-10, 10)


def signals(min_n=1, max_n=128):
    return st.integers(min_n, max_n).flatmap(lambda n: st.tuples(*[hnp.arrays(float, n, elements=st.floats(-1, 1))] * 2))


def linear(f):
    @SETTINGS
    @given(signals(), amp)
    def test_linear(xy, a):
        x, y = xy
        assert_allclose(f(a * x + y), a * f(x) + f(y), **TOL)
    return test_linear


def fft_tests(f, inverse, real=False, ortho=False):
    """Complex DFT (``real=False``), real DFT with ``inverse(X, n)`` (``real=True``), or orthonormal DCT."""
    @SETTINGS
    @given(signals())
    def test_round_trip_and_energy(xy):
        x = xy[0]
        X = f(x)
        assert_allclose(inverse(X, len(x)) if real else inverse(X), x, **TOL)
        if ortho:
            assert_allclose(np.linalg.norm(X), np.linalg.norm(x), **TOL)
        elif not real:
            assert_allclose(np.sum(np.abs(X) ** 2), len(x) * np.sum(x ** 2), **TOL)
            assert_allclose(X[1:], np.conj(X[1:][::-1]), **TOL)  # real input: Hermitian
        else:
            assert X.shape == (len(x) // 2 + 1,)
            assert_allclose(X[0].imag, 0, **TOL)

    @SETTINGS
    @given(st.integers(1, 128))
    def test_impulse(n):
        if not ortho:
            assert_allclose(f(np.eye(n)[0]), np.ones(n // 2 + 1 if real else n), **TOL)
    return [linear(f), test_round_trip_and_energy, test_impulse]


def filter_tests(f, b=None, a=None):
    """A causal filter, declared with the transfer function b/a or without one (b = a = None)."""
    @SETTINGS
    @given(signals(), st.integers(0, 128))
    def test_transfer_and_causality(xy, k):
        x, y = xy
        if b is not None:
            assert_allclose(f(x), ss.lfilter(b, a, x), **TOL)
        k = min(k, len(x))
        assert_allclose(f(np.r_[x[:k], y[k:]])[:k], f(x)[:k], **TOL)
    return [linear(f), test_transfer_and_causality]


def resampler_tests(f, up, down):
    """A rational resampler like resample_poly: length ceil(n up / down), DC gain 1, antialiasing."""
    @SETTINGS
    @given(signals())
    def test_length_and_shift(xy):
        x = xy[0]
        out = f(x)
        assert out.shape == (-(-len(x) * up // down),)
        assert_allclose(f(np.r_[np.zeros(down), x])[up:], out, **TOL)

    nyquist = 0.5 * min(1, up / down)  # output Nyquist frequency, in cycles per input sample

    @SETTINGS
    @given(st.integers(64, 128), st.floats(min(1.2 * nyquist, 0.5), 0.5), st.floats(-1, 1))
    def test_gain(n, nu, c):
        dc = f(np.full(n, c))
        interior = slice(len(dc) // 4, -(len(dc) // 4))
        assert_allclose(dc[interior], c, rtol=0.01, atol=1e-9)
        if nyquist < 0.5:
            tone = f(np.cos(2 * np.pi * nu * np.arange(n)))  # aliased if not filtered out
            assert np.max(np.abs(tone[interior]), initial=0) < 0.1
    return [linear(f), test_length_and_shift, test_gain]


def streaming_tests(make):
    """A block processor (``make().process(block)``): the cut of the input must not matter."""
    @SETTINGS
    @given(signals(), st.lists(st.integers(0, 128)))
    def test_blocks(xy, cuts):
        x = xy[0]
        whole = make().process(x)
        p = make()
        out = np.concatenate([p.process(b) for b in np.split(x, sorted(c % (len(x) + 1) for c in cuts))])
        assert_allclose(out, whole, **TOL)
    return [test_blocks]


def run(tests):
    """Names of the failing tests (empty if all pass)."""
    failed = []
    for test in tests:
        try:
            test()
        except Exception:  # noqa: BLE001 - a crash of the operator kills the mutant too
            failed.append(test.__name__)
    return failed
