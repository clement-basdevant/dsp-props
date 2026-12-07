"""Differential relation: the operator agrees with a reference implementation or a closed form.

Every other relation constrains the *structure* of the operator (linear, shift-covariant,
invertible...). A wrong operator of the right class (a filter that is LTI and causal but has the
wrong coefficients, a resampler with the wrong default filter, a transform whose inverse undoes
the same fault) satisfies all of them. Only a comparison with something that knows the expected
*values* sees it: an earlier or simpler implementation, an extended-precision computation of the
same operator (``extended_dft``, ``longdouble_lfilter``), or a closed form.

The comparison is in L2 norm, with the declaration's tolerance model (or the one given to
``dp.equivalent``), and the input is drawn and shrunk like the input of any other relation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from hypothesis import strategies as st

from ..core.doubledouble import DoubleDouble
from ..core.tolerance import ToleranceError, ToleranceModel, check_precision, norm
from ..generators import complex_signals, lengths, signals
from .base import Relation
from .channels import AXIS, CHANNELS
from .precision import Float32Consistency


@dataclass(frozen=True)
class Reference:
    """What an operator is compared with: ``func(x)`` returns the expected output for ``x``.

    ``func`` may return an array (of any floating dtype, ``long double`` included) or a
    ``DoubleDouble`` pair, like the references of ``dp.calibrate``. ``tolerance`` replaces the
    declaration's tolerance model for this relation only (``None``: the declaration's, which a
    tolerance file may have replaced by a calibration). ``max_n`` is the longest input the
    reference computes in reasonable time (``None``: no limit); the long inputs of the
    ``nightly`` profile stay below it (the double-double DFT, O(N^2), is capped at 4096).
    """

    func: Callable
    tolerance: ToleranceModel | None = None
    name: str = ""
    max_n: int | None = None

    @property
    def label(self) -> str:
        return self.name or getattr(self.func, "__qualname__", None) or getattr(self.func, "__name__", None) \
            or repr(self.func)


@st.composite
def _signal(draw, max_n, complex=False, dtype=np.float64, min_n=1):
    n = draw(lengths(max_n, min_n))
    return draw(complex_signals(n, dtype) if complex else signals(n, dtype))


def _complex_input(spec) -> bool:
    from ..api import ReferenceSpec, TransformSpec

    if isinstance(spec, TransformSpec):
        return not spec.real_input_only
    if isinstance(spec, ReferenceSpec):
        return spec.complex_input
    return bool(getattr(spec, "complex_input", False))


def _output(spec, x):
    """The operator's output on ``x``: one call (one ``process`` call for a block processor)."""
    from ..api import StreamingSpec

    if isinstance(spec, StreamingSpec):
        return np.asarray(spec.new().process(x))
    return np.asarray(spec.func(x))


def _relative_to_input(spec) -> bool:
    """Filters and resamplers bound their error relative to the input (``IIRTolerance`` does).

    So does ``dp.equivalent(..., relative_to_input=True)``.
    """
    from ..api import LTISpec, MultirateSpec

    return isinstance(spec, (LTISpec, MultirateSpec)) or getattr(spec, "relative_to_input", False)


class Equivalence(Relation):
    """f(x) = reference(x), within the tolerance, for every drawn input x.

    Applies to declarations with a reference (``reference=`` on any declaration, or
    ``dp.equivalent``). Each side gets its own copy of the input, so an operator that writes
    into its input does not change what the reference sees. Errors are relative to the norm of
    the input for filters and resamplers, as in their other relations, and to the norm of the
    reference output otherwise.
    """

    name = "equivalence"

    def applies(self, spec):
        return getattr(spec, "reference", None) is not None

    def long_max_n(self, spec, ceiling):
        cap = spec.reference.max_n
        return ceiling if cap is None else min(ceiling, cap)

    def inputs(self, spec):
        return _signal(spec.max_n, _complex_input(spec), spec.precision, min_n=spec.min_n)

    def check(self, spec, x):
        ref: Reference = spec.reference
        what = f"{self.name} (against {ref.label})"
        actual = _output(spec, x.copy())
        expected = ref.func(x.copy())
        if isinstance(expected, DoubleDouble):
            hi, lo = np.asarray(expected.hi), np.asarray(expected.lo)
        else:
            hi, lo = np.asarray(expected), None
        check_precision(actual, spec.precision, what)
        if actual.shape != hi.shape:
            raise ToleranceError(f"{what}: output shape {actual.shape}, reference shape {hi.shape} (N={len(x)})")
        if not np.all(np.isfinite(actual)):
            raise ToleranceError(f"{what}: non-finite values in output (N={len(x)})")
        if lo is None:
            wide = np.result_type(actual.dtype, hi.dtype)
            diff = actual.astype(wide) - hi.astype(wide)
        else:
            diff = (actual - hi) - lo  # actual - hi is exact when they are close (Sterbenz)
        diff = diff.astype(np.complex128 if np.iscomplexobj(diff) else np.float64)
        err = norm(diff)
        ref_norm = norm(x) if _relative_to_input(spec) else norm(hi.astype(np.result_type(hi.dtype, np.float64)))
        model = ref.tolerance or spec.tolerance
        tol = model.bound(max(actual.size, 1), spec.precision, ref_norm)
        if not err <= tol:
            k = int(np.argmax(np.abs(diff)))
            raise ToleranceError(
                f"{what}: L2 error {err:.3e} exceeds tolerance {tol:.3e} (N={len(x)}, ref norm {ref_norm:.3e}); "
                f"worst sample {k}: got {_fmt(actual.ravel()[k])}, reference {_fmt(hi.ravel()[k])}"
            )


def _fmt(v) -> str:
    v = complex(v) if np.iscomplexobj(v) else float(v)
    return f"{v:.6g}"


EQUIVALENCE = Equivalence()
EQUIVALENCE_RELATIONS = [EQUIVALENCE, Float32Consistency(), CHANNELS, AXIS]  # dp.equivalent alone
