"""The declarations of ``dsp_tests/``, each with the released SciPy 1.18.1 as reference (idea 1.1).

The scenario of a refactoring checked against the previous release: ``scipy_released`` is an
unmutated copy of ``target/scipy_subset.py`` that ``equivalent.py`` puts next to the mutated one.
A mutant that survives this reference computes the same values as the release on every drawn
input, so the count of survivors bounds the equivalent mutants on these inputs. Written after the
run of ``run.py``; ``equivalent.py`` runs only the equivalence relation (``-k equivalence``).
"""

import numpy as np
import scipy.signal as ss
import scipy_released as rel
import scipy_subset as sub
from hypothesis import strategies as st

import dsp_props as dp
from dsp_props.core.iir import IIRTolerance
from dsp_props.generators import rate_pairs


@dp.family(st.sampled_from([2, 3, 4]))
def resample(L):
    return dp.transform(inverse=lambda Y: sub.resample(Y, len(Y) // L), kind="generic",
                        reference=lambda x: rel.resample(x, L * len(x)))(
        lambda x: sub.resample(x, L * len(x)))


@dp.family(rate_pairs(8))
def resample_poly(up, down):
    return dp.resampler(up, down, length="ceil", dc_gain=1.0, ripple=0.02, stopband=None,
                        reference=lambda x: rel.resample_poly(x, up, down))(
        lambda x: sub.resample_poly(x, up, down))


@dp.family(st.tuples(st.integers(2, 8), st.sampled_from(["iir", "fir"])))
def decimate(q, kind):
    tolerance = IIRTolerance(*ss.cheby1(8, 0.05, 0.8 / q)) if kind == "iir" else None
    return dp.resampler(1, q, causal=True, length="ceil", dc_gain=1.0, ripple=0.02, stopband=None,
                        tolerance=tolerance, reference=lambda x: rel.decimate(x, q, ftype=kind, zero_phase=False))(
        lambda x: sub.decimate(x, q, ftype=kind, zero_phase=False))


@dp.transform(inverse=np.real, kind="generic", real_input_only=True, reference=rel.hilbert)
def hilbert(x):
    return sub.hilbert(x)
