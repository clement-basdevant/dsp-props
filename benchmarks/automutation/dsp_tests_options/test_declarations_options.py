"""Declarations that draw the options of the copied functions, not only the signal (idea 1.3).

``dsp_tests/`` calls each function with its default options (``resample`` with no window, ``t`` or
``domain``; ``resample_poly`` with its default window and zero padding; ``decimate`` with
``ftype='iir'`` or ``'fir'``, ``zero_phase=False`` and float64 inputs). These families draw the
options too, with ``dp.generators.windows`` and ``extension_modes``, and each option comes with the
relation that its documentation gives:

* ``resample``, ``window``: ``X = W * fft(x)``, by the two-sided FFT for complex inputs and the
  one-sided one for real inputs ("Notes"), so a real input gives the real part of the same input
  taken as complex, and an FFT given with ``domain='freq'`` gives the output of its signal; a
  window may be a name, a callable of ``fftfreq(n_x)`` or an array of ``n_x`` values;
* ``resample``, ``t``: the samples do not change, and the timestamps are
  ``t[0] + T * n_x / num * np.arange(num)`` (closed form of the documentation);
* ``resample_poly``, ``window`` and ``padtype``: linear for a custom FIR filter and for the
  linear extension modes; a centred unit impulse as filter with ``up = 1`` keeps every ``down``-th
  sample ("output centred with respect to this array", "first sample ... is the same");
  ``cval`` adds the response to a zero signal padded with ``cval``; ``mean``, ``median``,
  ``minimum`` and ``maximum`` describe the background, so adding a constant to the signal adds it
  to the output; an integer input gives the output of the same values as floats;
* ``decimate``: a ``dlti`` filter, then every ``q``-th sample (``lfilter(b, a, x)[::q]``); with
  ``zero_phase=True``, a linear resampler (and an FIR filter keeps the output length); integer and
  float16 inputs give the output of the same values in float64.

Each operator passes ``axis`` on only when a relation gives one (``**kw``), as in
``dsp_tests_nd/``. Written after the runs of ``run.py``, ``equivalent.py`` and ``multichannel.py``,
with the list of the surviving mutants known: the kills are reported apart from the campaign's
scores (``docs/automutation.md``). ``options.py`` runs every relation of this file.
"""

import numpy as np
import scipy.signal as ss
import scipy_subset as sub
from hypothesis import strategies as st

import dsp_props as dp
from dsp_props.core.iir import IIRTolerance
from dsp_props.core.tolerance import FFTTolerance
from dsp_props.generators import extension_modes, fir_taps, iir_coefficients, rate_pairs, windows

RESAMPLER = FFTTolerance(c=1000.0)  # the default tolerance of a resampler declaration
RATIOS = [2.0, 0.5, 3.0, 2 / 3, 1.0, 1.5, 1 / 3]  # num / n_x


def num_for(n, ratio):
    return max(1, int(round(n * ratio)))


# --- resample: the spectral window and domain='freq' -------------------------------------------

def spectral_windows():
    """A window for ``resample`` as a function of ``n_x``: by name, as a callable, or as an array."""
    smooth = st.sampled_from([lambda f: 1 / (1 + (f / 0.2) ** 2), lambda f: np.exp(-8 * f ** 2),
                              lambda f: (np.abs(f) < 0.3).astype(float)])
    return st.one_of(
        windows().map(lambda w: ("name", w)),
        smooth.map(lambda g: ("callable", g)),
        smooth.map(lambda g: ("array", g)),
    )


def window_arg(spec, n):
    form, w = spec
    if form == "array":
        return w(np.fft.fftfreq(n))
    return w


# (*) A window that is not even in frequency, W[l] != W[-l], makes the output of a real signal
# complex, and the one-sided FFT gives its real part. Named windows are such for odd n_x:
# fftshift(get_window(window, n_x)) peaks half a bin off zero.


@dp.family(st.tuples(st.sampled_from(RATIOS), spectral_windows()))
def resample_window(ratio, spec):
    def out(x, **kw):
        n = x.shape[kw.get("axis", 0)]
        return sub.resample(x, num_for(n, ratio), window=window_arg(spec, n), **kw)

    def as_complex(x):  # the same input through the two-sided FFT: its real part (*)
        return np.real(sub.resample(x.astype(complex), num_for(len(x), ratio), window=window_arg(spec, len(x))))

    return dp.equivalent(as_complex, relative_to_input=True, axis=0, axis_arg="axis")(out)


@dp.family(st.tuples(st.sampled_from(RATIOS), st.one_of(st.none(), spectral_windows())))
def resample_freq(ratio, spec):
    def out(x):  # the FFT of a real signal, resampled with domain='freq' (real part, see as_complex)
        w = None if spec is None else window_arg(spec, len(x))
        return np.real(sub.resample(np.fft.fft(x), num_for(len(x), ratio), window=w, domain="freq"))

    def signal(x):
        w = None if spec is None else window_arg(spec, len(x))
        return sub.resample(x, num_for(len(x), ratio), window=w)

    return dp.equivalent(signal, relative_to_input=True)(out)


# --- resample: the timestamps t ----------------------------------------------------------------

T0 = [0.0, 1.5, -2.0, 1e3]
T = [1.0, 0.5, 0.1, 3.0]


@dp.family(st.tuples(st.sampled_from(RATIOS), st.sampled_from(T0), st.sampled_from(T)))
def resample_t(ratio, t0, dt):
    def stamps(x):
        n = len(x)
        return sub.resample(x, num_for(n, ratio), t=t0 + dt * np.arange(n))[1]

    def documented(x):  # t[0] + T * n_x / num * np.arange(num), T = t[1] - t[0]
        n, num = len(x), num_for(len(x), ratio)
        return t0 + dt * n / num * np.arange(num)

    return dp.equivalent(documented, min_n=2)(stamps)


@dp.family(st.tuples(st.sampled_from(RATIOS), st.sampled_from(T0), st.sampled_from(T)))
def resample_t_samples(ratio, t0, dt):
    return dp.equivalent(lambda x: sub.resample(x, num_for(len(x), ratio)), min_n=2)(
        lambda x: sub.resample(x, num_for(len(x), ratio), t=t0 + dt * np.arange(len(x)))[0])


# --- resample_poly: window, padtype, cval, integer inputs --------------------------------------

def poly_windows():
    """The default window, a named one, or custom FIR coefficients (one array, reused by every call)."""
    return st.one_of(st.just(("kaiser", 5.0)), windows(), fir_taps(16))


@dp.family(st.tuples(rate_pairs(8), poly_windows(), extension_modes(linear_only=True) | st.just("mean")))
def resample_poly_linear(rates, window, padtype):
    """A linear resampler for a custom filter and for the linear extension modes (***).

    Periodically time-invariant with zero padding only; the DC gain of 1 (to the 2 % of
    ``dsp_tests/``) is checked with the default window, which the other windows do not promise.
    """
    up, down = rates
    min_n = 2 if padtype in ("reflect", "antireflect", "line") else 1
    default = isinstance(window, tuple) and window == ("kaiser", 5.0)
    return dp.resampler(up, down, length="ceil", dc_gain=1.0 if default else None, ripple=0.02, stopband=None,
                        zero_padded=padtype == "constant", min_n=min_n, axis=0, axis_arg="axis")(
        lambda x, **kw: sub.resample_poly(x, up, down, window=window, padtype=padtype, **kw))


# (***) upfirdn, and so resample_poly, crashes the interpreter (SIGFPE, an integer division by
# zero in _upfirdn_apply.pyx) on a one-sample signal with mode 'reflect' or 'antireflect' and a
# filter of two taps or more: scipy.signal.upfirdn([1., 1.], [1.], mode='reflect'). Found by
# these declarations on the unmutated copy; they draw no such signal, so that the copy passes.
# Nor a one-sample signal with 'line' (a line through one point: the output is NaN).


@dp.family(st.tuples(rate_pairs(8), st.integers(0, 8)))
def resample_poly_impulse(rates, k):
    """A centred unit impulse of 2k+1 taps as filter, up = 1: every down-th sample."""
    _, down = rates
    h = np.zeros(2 * k + 1)
    h[k] = 1.0
    return dp.resampler(1, down, length="ceil", dc_gain=1.0, stopband=None, reference=lambda x: x[::down],
                        axis=0, axis_arg="axis")(
        lambda x, **kw: sub.resample_poly(x, 1, down, window=h, **kw))


@dp.family(st.tuples(rate_pairs(8), poly_windows(), st.sampled_from(["mean", "median", "minimum", "maximum"]),
                     st.sampled_from([0.5, -2.0, 3.0])))
def resample_poly_background(rates, window, padtype, c):
    """Adding a constant to the signal adds it to the output (the background is a statistic of x)."""
    up, down = rates

    def f(x, **kw):
        return sub.resample_poly(x, up, down, window=window, padtype=padtype, **kw)

    def shifted(x):
        s = c * (np.max(np.abs(x)) or 1.0)
        return f(x + s) - s

    # relative to the input: x + s rounds to eps |s|, that is eps max|x|, whatever the output
    return dp.equivalent(shifted, tolerance=RESAMPLER, relative_to_input=True, axis=0, axis_arg="axis")(f)


@dp.family(st.tuples(rate_pairs(8), poly_windows(), st.sampled_from([1.0, -0.5, 2.0, 1e3])))
def resample_poly_cval(rates, window, cval):
    """padtype='constant' with cval: the zero-padded output plus the response to zeros padded with cval."""
    up, down = rates

    def superposed(x):
        return (sub.resample_poly(x, up, down, window=window)
                + sub.resample_poly(np.zeros_like(x), up, down, window=window, cval=cval))

    return dp.equivalent(superposed, tolerance=RESAMPLER)(
        lambda x: sub.resample_poly(x, up, down, window=window, padtype="constant", cval=cval))


def integers(x):
    """The signal as int64 values: scaled to at most 1000 in magnitude, rounded."""
    peak = np.max(np.abs(x)) if len(x) else 0.0
    return np.round(x / peak * 1000).astype(np.int64) if peak > 0 else np.zeros(len(x), np.int64)


@dp.family(st.tuples(rate_pairs(8), poly_windows()))
def resample_poly_int(rates, window):
    up, down = rates
    return dp.equivalent(lambda x: sub.resample_poly(integers(x).astype(float), up, down, window=window))(
        lambda x: sub.resample_poly(integers(x), up, down, window=window))


# --- decimate: dlti filters, zero_phase, integer and float16 inputs -----------------------------

def dlti_coefficients(b, a):
    """b and a for a dlti that lfilter(b, a) reads the same way, with no pure delay (**).

    dlti reads the coefficients in powers of z and lfilter in powers of 1/z: they agree on
    coefficients of one length, so both are padded at the end to the longer one.
    """
    b = np.trim_zeros(b, "f")
    n = max(len(b), len(a))
    return np.pad(b, (0, n - len(b))), np.pad(a, (0, n - len(a)))


# (**) A pure delay (leading zeros in b) is lost by decimate on two paths: dlti strips the leading
# zeros of an FIR numerator, and zpk2sos drops the delay of a filter with more poles than zeros
# (scipy/scipy#26417), so decimate(x, q, ftype=dlti([0, 1], [1, 0.5]), zero_phase=False) is
# lfilter([1], [1, 0.5], x)[::q] while a filter with complex poles keeps its delay (lfilter path).
# Found by these declarations on the unmutated copy (docs/automutation.md); the declarations draw
# no pure delay, so that the unmutated copy passes.


@dp.family(st.tuples(st.integers(2, 8), iir_coefficients(max_order=4), st.booleans()))
def decimate_dlti(q, coefficients, fir):
    """decimate with a dlti filter, zero_phase=False: lfilter(b, a, x)[::q]."""
    b, a = coefficients
    if fir:  # no pole: the FIR branch, b over a[0]
        b, a = np.trim_zeros(b / a[0], "f"), np.ones(1)
    else:
        b, a = dlti_coefficients(b, a)
    system = ss.dlti(b, a)
    return dp.resampler(1, q, causal=True, length="ceil", dc_gain=None, stopband=None,
                        tolerance=IIRTolerance(b, a), reference=lambda x: ss.lfilter(b, a, x)[::q],
                        axis=-1, axis_arg="axis")(
        lambda x, **kw: sub.decimate(x, q, ftype=system, zero_phase=False, **kw))


@dp.family(st.tuples(st.integers(2, 8), fir_taps(16)))
def decimate_dlti_zero_phase_fir(q, b):
    """An FIR dlti with zero_phase=True: a linear resampler that keeps the output length."""
    system = ss.dlti(np.trim_zeros(b, "f"), [1.0])
    return dp.resampler(1, q, length="ceil", dc_gain=None, stopband=None, axis=-1, axis_arg="axis")(
        lambda x, **kw: sub.decimate(x, q, ftype=system, **kw))


@dp.family(st.tuples(st.integers(2, 8), st.one_of(st.just(None), iir_coefficients(max_order=4, radii=(0.5, 0.0, 0.3, 0.9)))))
def decimate_zero_phase(q, coefficients):
    """zero_phase=True (the default), default filter or an IIR dlti: a linear resampler.

    filtfilt extends the signal at both ends (not with zeros), and applies the filter twice: the
    tolerance is the IIR model of the filter applied twice, H(z)^2 (pole radii up to 0.9: the
    double poles of A(z)^2 are ill-conditioned roots, and np.roots puts a double pole at 0.99
    outside the unit circle). The DC gain of the default
    Chebyshev filter is within its 0.05 dB ripple, twice: 1.2 %.
    """
    if coefficients is None:
        ftype, (b, a) = "iir", ss.cheby1(8, 0.05, 0.8 / q)
    else:
        b, a = dlti_coefficients(*coefficients)
        ftype = ss.dlti(b, a)
    return dp.resampler(1, q, length="ceil", dc_gain=1.0 if coefficients is None else None, ripple=0.02,
                        stopband=None, zero_padded=False, tolerance=IIRTolerance(np.convolve(b, b), np.convolve(a, a)),
                        min_n=64, axis=-1, axis_arg="axis")(
        lambda x, **kw: sub.decimate(x, q, ftype=ftype, **kw))


def float16(x):
    """The signal as float16 values: scaled to at most 1 in magnitude, rounded."""
    peak = np.max(np.abs(x)) if len(x) else 0.0
    return (x / peak).astype(np.float16) if peak > 0 else np.zeros(len(x), np.float16)


@dp.family(st.tuples(st.integers(2, 8), st.sampled_from(["iir", "fir"]),
                     st.sampled_from([(integers, False), (integers, True), (float16, False)])))
def decimate_dtype(q, ftype, conversion):
    """Integer and float16 inputs are filtered in float64: the output of the same values as floats.

    Not float16 with zero_phase=True: sosfiltfilt extends the signal in float16 before filtering, so
    the output differs from that of the same values in float64 by about 5e-5 (relative), on the
    unmutated copy.
    """
    convert, zero_phase = conversion
    return dp.equivalent(lambda x: sub.decimate(convert(x).astype(np.float64), q, ftype=ftype, zero_phase=zero_phase),
                         min_n=64)(
        lambda x: sub.decimate(convert(x), q, ftype=ftype, zero_phase=zero_phase))
