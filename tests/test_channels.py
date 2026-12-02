"""Multichannel inputs and the axis argument: the channels and axis relations (idea 1.2)."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import signal

import dsp_props as dp
from dsp_props.generators import channel_shapes, multichannel
from dsp_props.regression import replay
from dsp_props.report import _short, describe

B, A = signal.butter(3, 0.3)
ORDER = max(len(A), len(B)) - 1


def names(op):
    return [r.name for r in op.__dsp_props__.relations]


def failed(op, **kwargs):
    report = dp.verify(op, seed=0, profile="fast", raise_on_failure=False, **kwargs)
    return [f.relation for f in report.failures]


# --- generators ---------------------------------------------------------------------------------


@settings(max_examples=50, deadline=None)
@given(st.data())
def test_multichannel_puts_the_time_axis_where_asked(data):
    shape = data.draw(channel_shapes(1, 2))
    axis = data.draw(st.integers(-(len(shape) + 1), len(shape)))
    x = data.draw(multichannel(7, shape, axis))
    assert x.ndim == len(shape) + 1
    assert x.shape[axis] == 7
    assert np.moveaxis(x, axis, -1).shape[:-1] == shape


def test_multichannel_channels_are_independent_and_views_are_drawn():
    seen_distinct = seen_view = False

    @settings(max_examples=100, deadline=None, database=None)
    @given(multichannel(16, (3,), axis=0))
    def run(x):
        nonlocal seen_distinct, seen_view
        seen_distinct |= not np.array_equal(x[:, 0], x[:, 1])
        seen_view |= not x.flags.c_contiguous

    run()
    assert seen_distinct and seen_view


def test_complex_multichannel():
    @settings(max_examples=30, deadline=None, database=None)
    @given(multichannel(5, (2,), complex=True))
    def run(x):
        assert x.shape == (2, 5)

    run()


# --- declarations -------------------------------------------------------------------------------


def test_relations_appear_only_when_declared():
    @dp.lti_filter()
    def plain(x):
        return signal.lfilter(B, A, x)

    @dp.lti_filter(axis=-1)
    def batched(x):
        return signal.lfilter(B, A, x)

    @dp.lti_filter(axis=-1, axis_arg="axis")
    def with_axis(x, axis=-1):
        return signal.lfilter(B, A, x, axis=axis)

    assert "channels" not in names(plain) and "axis" not in names(plain)
    assert "channels" in names(batched) and "axis" not in names(batched)
    assert names(with_axis)[-2:] == ["channels", "axis"]


def test_declaration_errors():
    with pytest.raises(ValueError, match="axis_arg needs axis"):
        dp.lti_filter(axis_arg="axis")
    with pytest.raises(TypeError, match="axis must be an integer"):
        dp.transform(axis="last")
    with pytest.raises(TypeError, match="axis_arg must be the name"):
        dp.resampler(2, 1, axis=0, axis_arg="not a name")
    with pytest.raises(TypeError):
        dp.streaming(axis=-1, axis_arg="axis")  # a block processor declares its default axis only
    with pytest.raises(TypeError, match="function of the shape of the channels"):
        dp.stateful(lambda b, z: (b, z), np.zeros(3), axis=-1)


# --- correct operators pass ---------------------------------------------------------------------


def test_correct_scipy_and_numpy_operators_pass():
    @dp.lti_filter(transfer=(B, A), axis=-1, axis_arg="axis")
    def lfilter(x, axis=-1):
        return signal.lfilter(B, A, x, axis=axis)

    @dp.transform(np.fft.ifft, axis=-1, axis_arg="axis")
    def fft(x, axis=-1):
        return np.fft.fft(x, axis=axis)

    @dp.transform(np.fft.irfft, kind="rdft", axis=-1, axis_arg="axis")
    def rfft(x, axis=-1):
        return np.fft.rfft(x, axis=axis)

    @dp.resampler(2, 3, stopband=None, axis=0, axis_arg="axis")
    def resample_poly(x, axis=0):
        return signal.resample_poly(x, 2, 3, axis=axis)

    for op in (lfilter, fft, rfft, resample_poly):
        assert failed(op, relations=["channels", "axis"]) == [], op


def _step(block, zi):
    if block.shape[-1] == 0:  # lfilter rejects an empty block with zi before SciPy 2.0 (scipy#22571)
        return block.copy(), zi
    return signal.lfilter(B, A, block, zi=zi)


def test_stateful_processor_with_state_per_channel_passes():
    proc = dp.stateful(_step, lambda ch: np.zeros(ch + (ORDER,)), axis=-1)
    assert names(proc) == ["block invariance", "channels"]
    assert failed(proc) == []


def test_streaming_class_receives_the_channel_shape():
    shapes = []

    @dp.streaming(axis=0)
    class Gain:
        def __init__(self, channels):
            shapes.append(channels)

        def process(self, block):
            return 2.0 * block

    assert failed(Gain) == []
    assert () in shapes and any(len(s) >= 1 for s in shapes)


def test_standalone_equivalence_with_axis():
    @dp.equivalent(lambda x: np.cumsum(x), axis=-1, axis_arg="axis", tolerance=dp.core.FFTTolerance(c=1e3))
    def cumsum(x, axis=-1):
        return np.cumsum(x, axis=axis)

    assert names(cumsum) == ["equivalence", "channels", "axis"]
    assert failed(cumsum) == []


def test_family_with_axis():
    @dp.family(dp.generators.rate_pairs(4))
    def resample_poly(up, down):
        return dp.resampler(up, down, stopband=None, axis=0, axis_arg="axis")(
            lambda x, axis=0: signal.resample_poly(x, up, down, axis=axis))

    assert {"channels", "axis"} <= set(names(resample_poly))
    assert failed(resample_poly, relations=["channels", "axis"]) == []


# --- faulty operators fail ----------------------------------------------------------------------


def test_wrong_default_axis_fails_channels():
    @dp.lti_filter(axis=-1)
    def lfilter(x):
        return signal.lfilter(B, A, x, axis=0)  # documented as the last axis

    assert failed(lfilter) == ["channels"]
    report = dp.verify(lfilter, seed=0, profile="fast", raise_on_failure=False)
    (failure,) = report.failures
    assert failure.example.size <= 4  # shrunk to a small array


def test_ignored_axis_argument_fails_axis():
    @dp.transform(np.fft.ifft, axis=-1, axis_arg="axis")
    def fft(x, axis=-1):
        return np.fft.fft(x)  # axis ignored

    assert failed(fft) == ["axis"]


def test_channel_mixing_fails_channels():
    @dp.transform(np.fft.ifft, axis=-1)
    def fft(x):
        y = np.fft.fft(x, axis=-1)
        if x.ndim > 1:
            y = y + 1e-6 * y[..., :1, :]  # leaks the first channel into the others
        return y

    assert failed(fft) == ["channels"]


def test_negative_axis_mishandled_fails_axis():
    @dp.resampler(2, 1, stopband=None, axis=0, axis_arg="axis")
    def resample_poly(x, axis=0):
        return signal.resample_poly(x, 2, 1, axis=abs(axis))  # wrong for negative axes

    assert failed(resample_poly) == ["axis"]
    report = dp.verify(resample_poly, seed=0, profile="fast", raise_on_failure=False)
    (failure,) = report.failures
    x, k = failure.example
    assert k < 0


def test_state_shared_between_channels_fails_channels():
    class SharedState:  # one state for every channel: correct on 1-D blocks only
        def __init__(self, channels):
            self.zi = np.zeros(ORDER)

        def process(self, block):
            if block.shape[-1] == 0:
                return block.copy()
            flat = block.reshape(-1, block.shape[-1])
            out = np.empty_like(flat)
            for i, row in enumerate(flat):
                out[i], self.zi = signal.lfilter(B, A, row, zi=self.zi)
            return out.reshape(block.shape)

    proc = dp.streaming(axis=-1)(SharedState)
    assert failed(proc) == ["channels"]


def test_dropped_singleton_dimension_fails_channels():
    @dp.lti_filter(axis=-1)
    def lfilter(x):
        return signal.lfilter(B, A, np.squeeze(x) if x.ndim > 1 else x)  # drops channel dimensions of size 1

    report = dp.verify(lfilter, seed=0, profile="fast", raise_on_failure=False, relations=["channels"])
    assert [f.relation for f in report.failures] == ["channels"]
    assert "output has 1 dimensions" in repr(report.failures[0].error)


# --- reports and regression tests ---------------------------------------------------------------


def test_report_shows_the_shape_of_an_nd_example():
    x = np.zeros((2, 3))
    assert describe(x)["shape"] == [2, 3]
    assert "shape (2, 3)" in _short(describe(x))
    assert "shape" not in describe(np.zeros(3))


def test_replay_of_an_nd_counterexample():
    @dp.lti_filter(axis=-1, axis_arg="axis")
    def lfilter(x, axis=-1):
        return signal.lfilter(B, A, x)  # axis ignored, right default

    replay(lfilter, "channels", np.array([[1.0, 0.0]]))
    replay(lfilter, "axis", (np.array([[1.0, 0.0]]), 1))
    with pytest.raises(AssertionError):
        replay(lfilter, "axis", (np.array([[1.0, 0.0]]), 0))
