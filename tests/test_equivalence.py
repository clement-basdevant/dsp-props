"""The equivalence relation: comparison with a reference implementation (idea 1.1)."""

import numpy as np
import pytest
from scipy import signal

import dsp_props as dp
from dsp_props.core import doubledouble_dft, longdouble_lfilter
from dsp_props.core.tolerance import FFTTolerance
from dsp_props.generators import fir_taps
from dsp_props.regression import replay

B, A = signal.butter(3, 0.3)


def names(op):
    return [r.name for r in op.__dsp_props__.relations]


def test_wrong_filter_of_the_right_class_passes_structure_and_fails_equivalence():
    # LTI, causal, stable, but one coefficient off by 0.1 %: the blind spot of docs/blind-spots.md
    b2 = B.copy()
    b2[0] *= 1.001

    @dp.equivalent(lambda x: signal.lfilter(B, A, x))
    @dp.lti_filter()
    def wrong(x):
        return signal.lfilter(b2, A, x)

    report = dp.verify(wrong, seed=0, profile="fast", raise_on_failure=False)
    assert [f.relation for f in report.failures] == ["equivalence"]
    (failure,) = report.failures
    assert len(failure.example) == 1  # shrunk to one sample


def test_correct_operator_passes_against_float64_and_extended_references():
    @dp.equivalent(lambda x: signal.sosfilt(signal.tf2sos(B, A), x))
    @dp.lti_filter(transfer=(B, A))
    def lfilter(x):
        return signal.lfilter(B, A, x)

    assert names(lfilter)[-1] == "equivalence"
    assert dp.verify(lfilter, seed=0, profile="fast").ok

    @dp.equivalent()  # the declaration's extended reference, as dp.calibrate uses
    @dp.transform(inverse=np.fft.ifft)
    def fft(x):
        return np.fft.fft(x)

    assert fft.__dsp_props__.reference.name == "extended_dft"
    assert dp.verify(fft, seed=0, profile="fast").ok


def test_decorator_order_does_not_matter():
    @dp.lti_filter(transfer=(B, A))
    @dp.equivalent(lambda x: signal.lfilter(B, A, x))
    def below(x):
        return signal.lfilter(B, A, x)

    @dp.equivalent(lambda x: signal.lfilter(B, A, x))
    @dp.lti_filter(transfer=(B, A))
    def above(x):
        return signal.lfilter(B, A, x)

    assert names(below) == names(above)
    assert isinstance(below.__dsp_props__, dp.LTISpec)


def test_reference_keyword_on_declarations():
    @dp.transform(inverse=np.fft.ifft, reference=np.fft.fft)
    def conj_on_odd(x):
        y = np.fft.fft(x)
        return y.conj() if len(x) % 2 else y

    report = dp.verify(conj_on_odd, seed=0, profile="fast", raise_on_failure=False, relations="equivalence")
    assert not report.ok


def test_standalone_declaration_checks_the_reference_only():
    @dp.equivalent(np.fft.fft, complex_input=True, max_n=64)
    def fft(x):
        return np.fft.fft(x)

    assert names(fft) == ["equivalence"]
    assert isinstance(fft.__dsp_props__, dp.ReferenceSpec)
    assert dp.verify(fft, seed=0, profile="fast").ok

    @dp.equivalent(np.fft.fft, complex_input=True)
    def real_part_only(x):
        return np.fft.fft(np.real(x))

    report = dp.verify(real_part_only, seed=0, profile="fast", raise_on_failure=False)
    assert not report.ok and np.iscomplexobj(report.failures[0].example)


def test_float32_with_a_standalone_declaration():
    @dp.equivalent(np.cumsum, float32=True)
    def cumsum(x):
        return np.cumsum(x)

    assert names(cumsum) == ["equivalence", "float32 consistency"]
    assert dp.verify(cumsum, seed=0, profile="fast").ok


def test_doubledouble_and_long_double_references():
    @dp.equivalent(doubledouble_dft, complex_input=True, max_n=64)
    def fft(x):
        return np.fft.fft(x)

    assert dp.verify(fft, seed=0, profile="fast").ok

    @dp.equivalent(lambda x: longdouble_lfilter(B, A, x), max_n=64)
    def lfilter(x):
        return signal.lfilter(B, A, x)

    assert dp.verify(lfilter, seed=0, profile="fast").ok


def test_shape_mismatch_is_a_failure():
    @dp.equivalent(lambda x: x)
    def one_too_many(x):
        return np.append(x, 0.0)

    report = dp.verify(one_too_many, seed=0, profile="fast", raise_on_failure=False)
    assert "shape" in report.failures[0].message


def test_operator_writing_into_its_input_does_not_change_the_reference_input():
    def in_place(x):
        x[0] = 0.0  # the fault deemphasis had (librosa#1362)
        return x

    @dp.equivalent(lambda x: x.copy())
    def identity(x):
        return in_place(x).copy()

    # the reference sees the drawn input, the operator its own copy: the fault shows as a difference
    assert not dp.verify(identity, seed=0, profile="fast", raise_on_failure=False).ok


def test_streaming_compared_in_one_call():
    sos = signal.butter(2, 0.2, output="sos")

    @dp.equivalent(lambda x: signal.sosfilt(sos, x))
    @dp.streaming()
    class Sos:
        def __init__(self):
            self.zi = np.zeros((sos.shape[0], 2))

        def process(self, block):
            if len(block) == 0:  # sosfilt raises on an empty block before SciPy 2.0 (scipy#26406)
                return np.zeros(0)
            y, self.zi = signal.sosfilt(sos, block, zi=self.zi)
            return y

    assert names(Sos) == ["block invariance", "equivalence"]
    assert dp.verify(Sos, seed=0, profile="fast").ok


def test_reference_tolerance_replaces_the_declaration_tolerance_for_equivalence_only():
    @dp.equivalent(lambda x: np.fft.fft(x) * (1 + 1e-9), tolerance=FFTTolerance(c=1e8))
    @dp.transform(inverse=np.fft.ifft)
    def fft(x):
        return np.fft.fft(x)

    assert dp.verify(fft, seed=0, profile="fast").ok
    assert fft.__dsp_props__.tolerance == FFTTolerance()


def test_family_of_filters_with_a_reference_finds_the_wrong_member():
    @dp.family(fir_taps(max_taps=6))
    def fir(h):
        def wrong_for_long_filters(x):
            taps = h[:4]  # silently truncates to 4 taps
            return np.convolve(x, taps)[: len(x)]

        return dp.lti_filter(reference=lambda x: np.convolve(x, h)[: len(x)])(wrong_for_long_filters)

    report = dp.verify(fir, seed=0, profile="fast", raise_on_failure=False)
    assert [f.relation for f in report.failures] == ["equivalence"]
    h, x = report.failures[0].example
    assert len(h) == 5 and len(x) == 5  # the first tap dropped, seen at the last sample


def test_equivalent_on_a_family_is_refused():
    @dp.family(fir_taps(max_taps=4))
    def fir(h):
        return dp.lti_filter()(lambda x: np.convolve(x, h)[: len(x)])

    with pytest.raises(TypeError, match="factory"):
        dp.equivalent(lambda x: x)(fir)


def test_input_options_belong_to_the_declaration():
    with pytest.raises(TypeError, match="max_n"):
        @dp.equivalent(np.fft.fft, max_n=8)
        @dp.transform(inverse=np.fft.ifft)
        def fft(x):
            return np.fft.fft(x)


def test_counterexample_replays_as_a_regression_test():
    b2 = B.copy()
    b2[1] += 1e-3

    @dp.equivalent(lambda x: signal.lfilter(B, A, x))
    @dp.lti_filter()
    def wrong(x):
        return signal.lfilter(b2, A, x)

    report = dp.verify(wrong, seed=0, profile="fast", raise_on_failure=False)
    (failure,) = report.failures
    with pytest.raises(AssertionError, match="equivalence"):
        replay(wrong, "equivalence", failure.example)
