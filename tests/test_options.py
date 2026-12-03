"""Drawn options (idea 1.3): window and extension-mode strategies, zero_padded=, relative_to_input=."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import signal

import dsp_props as dp
from dsp_props.generators import extension_modes, rate_pairs, windows


def names(op):
    return [r.name for r in op.__dsp_props__.relations]


@settings(max_examples=60, deadline=None)
@given(windows(), st.integers(1, 9))
def test_drawn_windows_are_accepted_by_get_window_for_any_length(window, n):
    w = signal.get_window(window, n)
    assert w.shape == (n,) and np.all(np.isfinite(w))


@settings(max_examples=60, deadline=None)
@given(extension_modes(), rate_pairs(4), st.integers(2, 12))
def test_drawn_extension_modes_are_padtypes_of_resample_poly(mode, rates, n):
    y = signal.resample_poly(np.arange(1.0, n + 1), *rates, padtype=mode)
    assert np.all(np.isfinite(y))


def test_strategies_shrink_to_the_rectangular_window_and_zero_padding():
    from hypothesis import find
    from hypothesis.errors import NoSuchExample

    assert find(windows(), lambda w: True) == "boxcar"
    assert find(extension_modes(), lambda m: True) == "constant"
    with pytest.raises(NoSuchExample):  # no statistic among the linear modes
        find(extension_modes(linear_only=True), lambda m: m in ("mean", "median", "minimum", "maximum"),
             settings=settings(database=None))


def test_zero_padded_false_drops_periodic_time_invariance_only():
    edge = dp.resampler(2, 3, stopband=None, zero_padded=False, min_n=2)(
        lambda x: signal.resample_poly(x, 2, 3, padtype="edge"))
    assert "periodic time invariance" not in names(edge)
    assert {"linearity", "output length", "DC gain"} <= set(names(edge))
    dp.verify(edge, max_examples=60, seed=0)


def test_edge_padding_is_not_periodically_time_invariant():
    # the reason for zero_padded=False: a delay by zeros changes what 'edge' repeats
    edge = dp.resampler(2, 3, stopband=None, min_n=2)(lambda x: signal.resample_poly(x, 2, 3, padtype="edge"))
    report = dp.verify(edge, max_examples=60, seed=0, raise_on_failure=False)
    assert [f.relation for f in report.failures] == ["periodic time invariance"]


def lowpass(x):
    """resample to twice the length with a spectral window that removes the upper half of the band."""
    return signal.resample(x, 2 * len(x), window=lambda f: (np.abs(f) < 0.25).astype(float))


def lowpass_complex(x):
    return np.real(signal.resample(x.astype(complex), 2 * len(x), window=lambda f: (np.abs(f) < 0.25).astype(float)))


def test_attenuating_operator_needs_errors_relative_to_the_input():
    # a Nyquist tone, removed by the window: the output is rounding noise of the order of
    # eps ||x||, a fault relative to the output, nothing relative to the input
    from dsp_props.core.tolerance import ToleranceError
    from dsp_props.relations.equivalence import EQUIVALENCE

    x = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    relative = dp.equivalent(lowpass_complex, relative_to_input=True)(lowpass)
    EQUIVALENCE.check(relative.__dsp_props__, x)
    dp.verify(relative, max_examples=200, seed=0)
    to_output = dp.equivalent(lowpass_complex)(lowpass)
    with pytest.raises(ToleranceError):
        EQUIVALENCE.check(to_output.__dsp_props__, x)


def test_relative_to_input_still_sees_a_wrong_window():
    def wrong(x):
        return signal.resample(x, 2 * len(x), window=lambda f: (np.abs(f) < 0.3).astype(float))

    op = dp.equivalent(lowpass_complex, relative_to_input=True)(wrong)
    report = dp.verify(op, max_examples=60, seed=0, raise_on_failure=False)
    assert [f.relation for f in report.failures] == ["equivalence"]


def test_relative_to_input_is_an_option_of_dp_equivalent_alone():
    with pytest.raises(TypeError, match="relative_to_input"):
        dp.equivalent(lowpass_complex, relative_to_input=True)(dp.transform(kind="generic")(lowpass))


@pytest.mark.parametrize("mode", ["reflect", "antireflect"])
def test_scipy_upfirdn_crash_on_one_sample_is_still_there(mode):
    # found by the drawn options (docs/automutation.md): SIGFPE in _upfirdn_apply.pyx; run in a
    # subprocess, since it kills the interpreter. When SciPy fixes it, min_n=2 can go.
    import subprocess
    import sys

    code = f"import scipy.signal as s; s.upfirdn([1.0, 1.0], [1.0], mode={mode!r})"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True)
    if proc.returncode == 0:
        pytest.skip("this SciPy no longer crashes on a one-sample signal")
    assert proc.returncode < 0
