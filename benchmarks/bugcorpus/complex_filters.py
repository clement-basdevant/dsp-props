"""A ``decimate`` declaration that draws its ``dlti`` filter among complex filters (ideas 1.4 and 1.6).

Unlike ``corpus.py``, this was written after the rediscovery run, with the miss on scipy#17881
(``decimate`` checks the poles twice, not the zeros) known: it is run by
``benchmarks/rediscovery_complex.py`` and does not change the rediscovery campaign itself.

What limits the bias. The filters come from the general strategy of idea 1.4,
``iir_coefficients(complex_coefficients=True, output="zpk")``, unchanged since it was merged: any mix of
real and complex poles and zeros, real filters included (failures shrink towards them), not the case
of the bug alone. The relations are those of ``corpus.py``'s ``decimate`` (a causal 1/q resampler,
output length ceil(N / q)), minus the DC gain and stopband, which a drawn filter does not have, plus
the documented definition as reference: with ``zero_phase=False``, ``decimate`` filters with ``lfilter``
and keeps every q-th sample (``lfilter(b, a, x)[::q]``, computed here, outside the release under
test). Its tolerance is the error model of the filter (``IIRTolerance``, complex arithmetic since 1.4).
Two declarations are run, to say what each part contributes: without and with the reference.
"""

from __future__ import annotations

import scipy.signal as scipy_signal
from hypothesis import strategies as st

import dsp_props as dp
from dsp_props.core.iir import IIRTolerance
from dsp_props.generators import iir_coefficients


def declare_decimate_complex(r):
    r.setup("import scipy.signal as ss")
    call = r.fn("lambda x, q, z, p, k: ss.decimate(x, q, ftype=ss.dlti(z, p, k), zero_phase=False)",
                "decimate")
    filters = iir_coefficients(max_order=4, complex_coefficients=True, output="zpk")

    def declare(q, zpk, reference):
        z, p, k = zpk
        b, a = scipy_signal.zpk2tf(z, p, k)
        ref = (lambda x: scipy_signal.lfilter(b, a, x)[::q]) if reference else None
        return dp.resampler(1, q, causal=True, length="ceil", dc_gain=None, stopband=None,
                            tolerance=IIRTolerance(b, a), reference=ref)(lambda x: call(x, q, z, p, k))

    @dp.family(st.tuples(st.integers(2, 8), filters))
    def decimate_complex(q, zpk):
        return declare(q, zpk, reference=False)

    @dp.family(st.tuples(st.integers(2, 8), filters))
    def decimate_complex_reference(q, zpk):
        return declare(q, zpk, reference=True)

    return {"decimate (complex dlti)": decimate_complex,
            "decimate (complex dlti, documented reference)": decimate_complex_reference}


DECLARATIONS = {"decimate": declare_decimate_complex}
