"""Filters with complex coefficients, and the complex zeros of the parameter strategies (idea 1.4)."""

import numpy as np
import pytest
import scipy.signal as ss
from hypothesis import given, settings

import dsp_props as dp
from dsp_props.core import IIRTolerance, longdouble_lfilter, norm
from dsp_props.core.iir import is_complex, pole_radius, tail_l1_bound
from dsp_props.generators import fir_taps, iir_coefficients

# ------------------------------------------------------------------------------- strategies


@settings(max_examples=200)
@given(iir_coefficients(max_order=6, complex_coefficients=True))
def test_complex_family_is_stable(ba):
    b, a = ba
    assert a[0] != 0 and np.any(b)
    assert len(a) == 1 or pole_radius(a) < 1


@settings(max_examples=200)
@given(iir_coefficients(max_order=6, output="zpk"), iir_coefficients(max_order=6, output="zpk",
                                                                     complex_coefficients=True))
def test_zpk_output_is_stable_and_real_filters_have_real_coefficients(real, cplx):
    z, p, k = real
    assert np.all(np.abs(p) < 1) and k != 0 and len(z) <= 7
    b, a = ss.zpk2tf(z, p, k)
    assert not np.iscomplexobj(b) and not np.iscomplexobj(a)
    z, p, k = cplx
    assert np.all(np.abs(p) < 1) and k != 0


def _reaches(strategy, predicate, tries=400):
    found = []

    @settings(max_examples=tries, database=None, derandomize=True)
    @given(strategy)
    def look(v):
        if predicate(v):
            found.append(v)

    look()
    return bool(found)


def _real_poles(a):
    return len(a) == 1 or np.all(np.abs(np.roots(a).imag) < 1e-12)


def test_the_families_reach_every_mix_of_real_and_complex_roots():
    real = iir_coefficients(max_order=4)
    cplx = iir_coefficients(max_order=4, complex_coefficients=True)
    zpk = iir_coefficients(max_order=4, output="zpk")
    zpk_c = iir_coefficients(max_order=4, output="zpk", complex_coefficients=True)
    # a real filter with real poles and complex (conjugate) zeros, in both forms
    assert _reaches(real, lambda ba: len(ba[1]) > 1 and _real_poles(ba[1])
                    and len(ba[0]) > 2 and np.any(np.abs(np.roots(ba[0]).imag) > 1e-6))
    assert _reaches(zpk, lambda zpk: len(zpk[1]) and not np.iscomplexobj(zpk[1]) and np.iscomplexobj(zpk[0]))
    # complex coefficients with real poles (the zeros are then complex and not conjugate)
    assert _reaches(cplx, lambda ba: len(ba[1]) > 1 and not np.iscomplexobj(ba[1]) and np.iscomplexobj(ba[0]))
    # complex poles that are not conjugate, a complex a[0], a lone complex zero
    assert _reaches(cplx, lambda ba: np.iscomplexobj(ba[1]) and np.any(np.abs(np.roots(ba[1]).imag) > 1e-6))
    assert _reaches(cplx, lambda ba: np.iscomplexobj(ba[1]) and ba[1][0].imag != 0)
    assert _reaches(zpk_c, lambda zpk: len(zpk[0]) == 1 and np.iscomplexobj(zpk[0]))
    # and real members, towards which failures shrink
    assert _reaches(cplx, lambda ba: not is_complex(*ba))


def test_complex_taps_shrink_to_real_ones():
    @given(fir_taps(5, complex_coefficients=True))
    def check(b):
        assert np.any(b) and 1 <= len(b) <= 5

    check()
    assert _reaches(fir_taps(5, complex_coefficients=True), lambda b: not np.iscomplexobj(b))


def test_unknown_output_is_refused():
    with pytest.raises(ValueError, match="output"):
        iir_coefficients(output="sos").example()


# ------------------------------------------------------------------------------- error model


def _random_complex(rng, order):
    r = rng.uniform(0.3, 0.99, order)
    poles = r * np.exp(1j * rng.uniform(-np.pi, np.pi, order))
    a0 = rng.choice([1.0, 2.0j, 0.5 - 0.5j])
    nb = int(rng.integers(1, order + 3))
    return a0 * (rng.uniform(-1, 1, nb) + 1j * rng.uniform(-1, 1, nb)), a0 * np.poly(poles)


@pytest.mark.parametrize("structure", ["df1", "df2t"])
def test_bound_holds_for_complex_lfilter(structure):
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(40):
        b, a = _random_complex(rng, int(rng.integers(1, 9)))
        tol = IIRTolerance(b, a, structure=structure)
        n = 256
        for x in (rng.standard_normal(n), rng.standard_normal(n) + 1j * rng.standard_normal(n)):
            err = norm(ss.lfilter(b, a, x) - longdouble_lfilter(b, a, x).astype(complex))
            worst = max(worst, err / tol.bound(n, np.float64, norm(x)))
    assert worst < 0.1


def test_complex_arithmetic_widens_the_bound_only_for_complex_coefficients():
    b, a = ss.butter(4, 0.2)
    real = IIRTolerance(b, a)
    assert IIRTolerance(b + 0j, a + 0j).factor == real.factor  # complex dtype, real values
    shifted = IIRTolerance(b * 1j ** np.arange(len(b)), a * 1j ** np.arange(len(a)))  # H(-j z): same moduli
    assert shifted.order == real.order + 2
    assert np.isclose(shifted.gain, real.gain, rtol=1e-6)


def test_tail_l1_bound_for_complex_poles():
    a = np.poly(0.99 * np.exp(1j * np.array([0.3, 0.3, 1.2])))  # a double pole, no conjugates
    b = [1.0, 0.5j]
    n = 2000
    impulse = np.zeros(400_000)
    impulse[0] = 1.0
    true_tail = np.sum(np.abs(ss.lfilter(b, a, impulse)[n:]))
    assert true_tail <= tail_l1_bound(b, a, n) <= 10 * true_tail


def test_unstable_complex_transfer_is_rejected():
    with pytest.raises(ValueError, match="unstable"):
        dp.lti_filter(transfer=([1.0], [1.0, -1.01j]))


# ------------------------------------------------------------------------------- relations


def _family(func, max_order=4):
    @dp.family(iir_coefficients(max_order=max_order, complex_coefficients=True))
    def lfilter(b, a):
        return dp.lti_filter(transfer=(b, a))(lambda x: func(b, a, x))

    return lfilter


def test_complex_transfer_draws_complex_inputs():
    b, a = [1.0, 0.5j], [1.0, -0.5j]
    spec = dp.lti_filter(transfer=(b, a))(lambda x: ss.lfilter(b, a, x)).__dsp_props__
    assert spec.complex_input
    assert not dp.lti_filter(transfer=([1.0], [1.0, -0.5]))(lambda x: x).__dsp_props__.complex_input


def test_correct_complex_lfilter_passes():
    report = dp.verify(_family(ss.lfilter), seed=0, profile="fast", raise_on_failure=False)
    assert report.ok, report


def test_correct_complex_lfilter_with_gain_passes():
    b, a = [0.5, 0.5j], [1.0, -0.9j]
    impulse = np.zeros(4096)
    impulse[0] = 1.0
    gain = float(np.sum(np.abs(ss.lfilter(b, a, impulse))))
    f = dp.lti_filter(transfer=(b, a), max_gain=gain)(lambda x: ss.lfilter(b, a, x))
    assert dp.verify(f, seed=0, profile="fast", raise_on_failure=False).ok


def _routed_on_poles(b, a, x):
    # applies the real parts of the coefficients unless a pole is complex: wrong for real poles
    # with complex zeros, which the real-filter families never draw with complex coefficients
    if len(a) > 1 and np.any(np.iscomplex(np.roots(a))):
        return ss.lfilter(b, a, x)
    return ss.lfilter(np.real(b), np.real(a), x)


@pytest.mark.parametrize("wrong, relations", [
    (lambda b, a, x: ss.lfilter(np.real(b), np.real(a), x), {"transfer function"}),
    (lambda b, a, x: ss.lfilter(np.conj(b), np.conj(a), x), {"transfer function"}),
    (lambda b, a, x: ss.lfilter(b, a, np.real(x)), {"linearity"}),
    (lambda b, a, x: ss.lfilter(b, a, np.conj(x)), {"linearity"}),
    (_routed_on_poles, {"transfer function"}),
], ids=["real parts of the coefficients", "conjugate coefficients", "real part of the input",
        "conjugate input", "routed on the poles"])
def test_wrong_complex_filters_are_caught(wrong, relations):
    report = dp.verify(_family(wrong), seed=0, profile="fast", raise_on_failure=False)
    assert not report.ok
    assert relations & {f.relation for f in report.failures}
