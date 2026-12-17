"""Hypothesis alone, no dsp-props: tests of resample, resample_poly, decimate and hilbert.

Written from the SciPy 1.18.1 docstrings under the protocol of docs/hypothesis-baseline.md: 1-D
float64 inputs in [-1, 1], documented arguments drawn, assert_allclose with a fixed tolerance.
"""

import os

import numpy as np
import scipy_subset as sub
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from numpy.testing import assert_allclose

settings.register_profile("baseline", max_examples=200, derandomize=True, database=None, deadline=None)
settings.register_profile("check", max_examples=2000, database=None, deadline=None)  # false alarms
settings.load_profile(os.environ.get("BASELINE_PROFILE", "baseline"))
TOL = dict(rtol=1e-7, atol=1e-9)
amp = st.floats(-10, 10)
# Ablation (written after the run): BASELINE_OPTIONS=off keeps the options the dsp-props declarations use.
OPTIONS = os.environ.get("BASELINE_OPTIONS", "on") == "on"


def option(drawn, fixed):
    return drawn if OPTIONS else st.just(fixed)


def signals(min_n=1, max_n=128):
    return st.integers(min_n, max_n).flatmap(lambda n: st.tuples(*[hnp.arrays(float, n, elements=st.floats(-1, 1))] * 2))


@given(signals(), amp, st.integers(1, 128), option(st.sampled_from([None, "hann", ("kaiser", 5.0)]), None))
def test_resample(xy, a, num, window):
    x, y = xy
    out = sub.resample(a * x + y, num, window=window)
    assert out.shape == (num,) and np.isrealobj(out)
    assert_allclose(out, a * sub.resample(x, num, window=window) + sub.resample(y, num, window=window), **TOL)
    if not OPTIONS:
        return
    t = 0.5 + 0.25 * np.arange(max(2, len(x)))  # the doc asks for two timestamps
    _, t_r = sub.resample(x, num, t=t)
    assert_allclose(t_r, 0.5 + 0.25 * len(x) / num * np.arange(num), **TOL)
    assert_allclose(sub.resample(np.fft.fft(x), num, domain="freq"), sub.resample(x, num), **TOL)


@given(signals(), st.integers(1, 4))
def test_resample_round_trip(xy, L):
    x = xy[0]
    up = sub.resample(x, L * len(x))
    assert_allclose(up[::L], x, **TOL)
    assert_allclose(sub.resample(up, len(x)), x, **TOL)


@given(signals(), amp, st.integers(1, 8), st.integers(1, 8), option(st.sampled_from(["constant", "line", "mean"]), "constant"),
       option(st.sampled_from([("kaiser", 5.0), "hamming"]), ("kaiser", 5.0)))
def test_resample_poly(xy, a, up, down, padtype, window):
    x, y = xy
    f = lambda s: sub.resample_poly(s, up, down, window=window, padtype=padtype)  # noqa: E731
    out = f(a * x + y)
    assert out.shape == (-(-len(x) * up // down),)
    assert_allclose(out, a * f(x) + f(y), **TOL)
    shifted = sub.resample_poly(np.r_[np.zeros(down), x], up, down, window=window)
    assert_allclose(shifted[up:], sub.resample_poly(x, up, down, window=window), **TOL)


@given(signals(min_n=64), amp, st.integers(2, 8), st.sampled_from(["iir", "fir"]), option(st.booleans(), False))
def test_decimate(xy, a, q, ftype, zero_phase):
    x, y = xy
    f = lambda s: sub.decimate(s, q, ftype=ftype, zero_phase=zero_phase)  # noqa: E731
    out = f(a * x + y)
    assert out.shape == (-(-len(x) // q),)
    assert_allclose(out, a * f(x) + f(y), **TOL)
    if not zero_phase:
        assert_allclose(f(np.r_[np.zeros(q), x])[1:], f(x), **TOL)
        assert_allclose(f(np.r_[x[:q], y[q:]])[:1], f(x)[:1], **TOL)


@given(signals(), amp, option(st.none() | st.integers(1, 128), None))
def test_hilbert(xy, a, N):
    x, y = xy
    out = sub.hilbert(a * x + y, N)
    n = len(x) if N is None else N
    assert out.shape == (n,)
    assert_allclose(out, a * sub.hilbert(x, N) + sub.hilbert(y, N), **TOL)
    padded = np.resize(np.r_[a * x + y, np.zeros(n)], n) if N else a * x + y
    assert_allclose(out.real, padded, **TOL)
    assert_allclose(np.fft.fft(out)[n // 2 + 1:], 0, **TOL)
