"""References for the equivalence relation (idea 1.1), written from the documentation.

Unlike ``corpus.py``, these were written after the rediscovery run, with its misses known
(``docs/rediscovery.md``). They are run by ``benchmarks/rediscovery_equivalent.py`` and do not
change the rediscovery campaign itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from hypothesis import strategies as st
from scipy.special import loggamma

import dsp_props as dp
from dsp_props.core.tolerance import ToleranceModel


def _phases(n, dln, mu, offset=0.0):
    """The size of the terms that make up the phase of each mode's coefficient u_m."""
    m = np.arange(-(n // 2), n // 2 + 1)
    x = 2j * np.pi * m / (n * dln)
    return (np.abs(x.imag) * (np.log(2) + abs(offset)) + np.abs(loggamma((mu + 1 + x) / 2).imag)
            + np.abs(loggamma((mu + 1 - x) / 2).imag))


@dataclass(frozen=True)
class FFTLogTolerance(ToleranceModel):
    """Error of an FFTLog transform against ``fftlog``: (8 phi + 20 log2 N) eps ||A||.

    |u_m| = 1, so the transform is unitary and its error is the error of the phases of the u_m plus
    the rounding of the two transforms. The phase is a sum of terms up to phi = ``_phases``
    (hundreds of radians for small ``dln``), computed and exponentiated with about four roundings
    on each side: 4 eps phi per implementation, 8 eps phi for the difference of two. The transforms
    add the default 20 eps log2 N of ``FFTTolerance``. Measured against SciPy 1.18.1, N = 1 to 512:
    at most 1.6 eps (phi + log2 N).
    """

    dln: float
    mu: float
    offset: float = 0.0

    def bound(self, n, dtype, ref_norm):
        eps = np.finfo(np.result_type(dtype, np.float32)).eps
        phi = float(np.max(_phases(n, self.dln, self.mu, self.offset)))
        return (8 * phi + 20 * max(np.log2(max(n, 2)), 1.0)) * eps * ref_norm + np.finfo(np.float64).tiny * n


def fftlog(a, dln, mu, offset=0.0):
    """Discrete Hankel transform of a periodic, log-spaced sequence, as ``scipy.fft.fht`` documents it.

    From the docstring of ``fht`` and Hamilton (2000, MNRAS 312, 257): ``a`` is a periodic sequence
    ``a_j = a(r_j)``, ``r_j = r_c exp((j - j_c) dln)``, ``j_c = (n - 1) / 2``, so it is the sum of the
    modes ``(r / r_c)^(i eta_m)``, ``eta_m = 2 pi m / (n dln)``, ``|m| <= n / 2``. The transform
    ``A(k) = int a(r) J_mu(k r) k dr`` of one mode is ``(k r_c)^(-i eta) U(i eta)`` with
    ``U(x) = int t^x J_mu(t) dt = 2^x Gamma((mu + 1 + x) / 2) / Gamma((mu + 1 - x) / 2)``, and
    ``A_j = A(k_j)`` at ``k_j = k_c exp((j - j_c) dln)``, ``k_c r_c = exp(offset)``. For an even ``n``
    the Nyquist mode ``m = n / 2`` is the same sequence as ``m = -n / 2``; it is split evenly between
    the two, which keeps a real input real. Evaluated as O(n^2) sums, without an FFT. Returns the
    complex result: its imaginary part is rounding, and a real output is compared with it.
    """
    a = np.asarray(a, dtype=float)
    n = len(a)
    s = 2 * np.arange(n) - (n - 1)  # 2 (j - j_c), an integer
    k = np.arange(n)
    modes = [np.where(k <= n // 2, k, k - n)]
    weights = [np.ones(n)]
    if n % 2 == 0:  # the Nyquist mode, half as +n/2 (above) and half as -n/2
        weights[0][n // 2] = 0.5
        modes.append(np.array([-(n // 2)]))
        weights.append(np.array([0.5]))
    out = np.zeros(n, dtype=complex)
    for m, w in zip(modes, weights):
        # exp(2 pi i m (j - j_c) / n) with the argument reduced exactly, in integers, modulo 2 pi
        e = np.exp(2j * np.pi * (np.outer(m, s) % (2 * n)) / (2 * n))
        c = np.conj(e) @ a / n  # a_j = sum_m c_m exp(2 pi i m (j - j_c) / n)
        x = 2j * np.pi * m / (n * dln)
        u = np.exp(x * np.log(2) + loggamma((mu + 1 + x) / 2) - loggamma((mu + 1 - x) / 2) - x * offset)
        out += np.conj(e).T @ (w * c * u)
    return out


def declare_fht(r):
    """The declaration of ``corpus.declare_fht``, with the closed form above as reference."""
    fwd = r.fn("lambda a, dln, mu: scipy.fft.fht(a, dln, mu)", "fht")
    inv = r.fn("lambda A, dln, mu: scipy.fft.ifht(A, dln, mu)", "ifht")

    @dp.family(st.tuples(st.sampled_from([0.01, 0.05, 0.1]), st.sampled_from([0.0, 0.5, 1.0, 2.0])))
    def fht(dln, mu):
        declared = dp.transform(inverse=lambda A: inv(A, dln, mu), kind="generic", real_input_only=True)(
            lambda a: fwd(a, dln, mu))
        return dp.equivalent(lambda a: fftlog(a, dln, mu), tolerance=FFTLogTolerance(dln, mu), name="fftlog")(
            declared)

    return {"fht": fht}


DECLARATIONS = {"fht": declare_fht}
