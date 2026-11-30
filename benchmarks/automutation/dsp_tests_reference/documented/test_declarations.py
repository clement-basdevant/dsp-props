"""The declarations of ``dsp_tests/``, each with a reference written from the documentation (idea 1.1).

Written after the run of ``run.py``, with its list of survivors known (``docs/automutation.md``),
unlike the declarations of ``dsp_tests/``. Each reference is the documented definition of the
output, not a copy of SciPy's code:

- ``resample``: "shortening or zero-padding the FFT of x"; the unpaired Nyquist bin of an even
  length is split between +N/2 and -N/2, the convention under which a real input gives a real
  output and "passing x or x.astype(np.complex128) produce the same numeric result";
- ``decimate``: "an order 8 Chebyshev type I filter" (0.05 dB, cutoff 0.8/q, the values the
  declaration of ``dsp_tests/`` already uses) or "a FIR filter with Hamming window" of order 20 q
  (cutoff 1/q assumed: the documentation does not give it), with ``lfilter`` when
  ``zero_phase=False``, then every q-th sample;
- ``hilbert``: x_a = F^-1(F(x) 2U), with weight 1 at DC and at the Nyquist bin, so that the real
  part is the input;
- ``resample_poly``: none. The documentation gives the window of the default filter but not its
  length, so it does not define the output.

The structural relations are already in ``dsp_tests/``; ``equivalent.py`` runs only the
equivalence relation of these declarations (``-k equivalence``).
"""

import numpy as np
import scipy.signal as ss
import scipy_subset as sub
from hypothesis import strategies as st

import dsp_props as dp
from dsp_props.core.iir import IIRTolerance


def fourier_resample(x, num):
    """Zero-pad the FFT of x to num bins (num > len(x)), Nyquist bin split in two."""
    n = len(x)
    X = np.fft.fft(x)
    Y = np.zeros(num, dtype=complex)
    m = n // 2
    if n % 2:
        Y[: m + 1] = X[: m + 1]
        if m:
            Y[num - m :] = X[n - m :]
    else:
        Y[:m] = X[:m]
        if m > 1:
            Y[num - m + 1 :] = X[m + 1 :]
        Y[m] += X[m] / 2
        Y[num - m] += X[m] / 2
    y = np.fft.ifft(Y) * (num / n)
    return y.real if np.isrealobj(x) else y


def documented_decimate(x, q, kind):
    if kind == "fir":
        return ss.lfilter(ss.firwin(20 * q + 1, 1.0 / q, window="hamming"), 1.0, x)[::q]
    return ss.sosfilt(ss.cheby1(8, 0.05, 0.8 / q, output="sos"), x)[::q]


def analytic_signal(x):
    n = len(x)
    w = np.zeros(n)
    w[0] = 1.0
    w[1 : (n + 1) // 2] = 2.0
    if n % 2 == 0:
        w[n // 2] = 1.0
    return np.fft.ifft(np.fft.fft(x) * w)


@dp.family(st.sampled_from([2, 3, 4]))
def resample(L):
    return dp.transform(inverse=lambda Y: sub.resample(Y, len(Y) // L), kind="generic",
                        reference=lambda x: fourier_resample(x, L * len(x)))(
        lambda x: sub.resample(x, L * len(x)))


@dp.family(st.tuples(st.integers(2, 8), st.sampled_from(["iir", "fir"])))
def decimate(q, kind):
    tolerance = IIRTolerance(*ss.cheby1(8, 0.05, 0.8 / q)) if kind == "iir" else None
    return dp.resampler(1, q, causal=True, length="ceil", dc_gain=1.0, ripple=0.02, stopband=None,
                        tolerance=tolerance, reference=lambda x: documented_decimate(x, q, kind))(
        lambda x: sub.decimate(x, q, ftype=kind, zero_phase=False))


@dp.transform(inverse=np.real, kind="generic", real_input_only=True, reference=analytic_signal)
def hilbert(x):
    return sub.hilbert(x)
