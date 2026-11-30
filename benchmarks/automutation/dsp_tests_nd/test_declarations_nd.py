"""The declarations of ``dsp_tests/`` with the axis of each function declared (idea 1.2).

The same families, the same operators on 1-D signals, plus ``axis=`` (the default axis that the
documentation gives: 0 for ``resample`` and ``resample_poly``, -1 for ``decimate`` and
``hilbert``) and ``axis_arg="axis"``. The ``channels`` relation then checks 2-D and 3-D inputs
along the default axis, and the ``axis`` relation every other axis. ``axis.py`` runs only these two
relations (``-k "channels or axis"``): the other relations are those of ``dsp_tests/``, unchanged.

Each operator passes ``axis`` on only when the relation gives one (``**kw``), so that a call
without it uses the function's own default: a wrapper with its own default (``lambda x, axis=-1:
f(x, axis=axis)``) would hide a wrong default in the function. The first version of this file had
such wrappers; its results are kept in ``multichannel_v1.json`` (``docs/automutation.md``).

Written after the run of ``run.py`` and after reading the list of the lines its declarations never
reach, so the kills are reported apart from the campaign's scores (``docs/automutation.md``).
"""

import numpy as np
import scipy.signal as ss
import scipy_subset as sub
from hypothesis import strategies as st

import dsp_props as dp
from dsp_props.core.iir import IIRTolerance
from dsp_props.generators import rate_pairs


@dp.family(st.sampled_from([2, 3, 4]))
def resample(L):
    return dp.transform(inverse=lambda Y: sub.resample(Y, len(Y) // L), kind="generic", axis=0, axis_arg="axis")(
        lambda x, **kw: sub.resample(x, L * x.shape[kw.get("axis", 0)], **kw))


@dp.family(rate_pairs(8))
def resample_poly(up, down):
    return dp.resampler(up, down, length="ceil", dc_gain=1.0, ripple=0.02, stopband=None, axis=0,
                        axis_arg="axis")(
        lambda x, **kw: sub.resample_poly(x, up, down, **kw))


@dp.family(st.tuples(st.integers(2, 8), st.sampled_from(["iir", "fir"])))
def decimate(q, kind):
    tolerance = IIRTolerance(*ss.cheby1(8, 0.05, 0.8 / q)) if kind == "iir" else None
    return dp.resampler(1, q, causal=True, length="ceil", dc_gain=1.0, ripple=0.02, stopband=None,
                        tolerance=tolerance, axis=-1, axis_arg="axis")(
        lambda x, **kw: sub.decimate(x, q, ftype=kind, zero_phase=False, **kw))


@dp.transform(inverse=np.real, kind="generic", real_input_only=True, axis=-1, axis_arg="axis")
def hilbert(x, **kw):
    return sub.hilbert(x, **kw)
