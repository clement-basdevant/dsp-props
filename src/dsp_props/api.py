"""Declarative API: describe an operator once, check every applicable relation."""

from __future__ import annotations

import copy
import dataclasses
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from hypothesis import HealthCheck, Phase, given, settings
from hypothesis import seed as _seed
from hypothesis.errors import FlakyFailure, HypothesisException, Unsatisfiable

from .core.tolerance import FFTTolerance, ToleranceModel
from .relations import (
    EQUIVALENCE_RELATIONS,
    LTI_RELATIONS,
    MULTIRATE_RELATIONS,
    STREAMING_RELATIONS,
    TRANSFORM_RELATIONS,
)
from .relations.equivalence import Reference
from .report import Failure, PropertyViolation, Report

KINDS = ("dft", "rdft", "generic")


def _precision(dtype):
    """Validate a declared ``precision`` and return it as a real floating dtype."""
    dt = np.dtype(dtype)
    if dt.kind not in "fc":
        raise ValueError(f"precision must be a floating dtype such as np.float32 or np.float64, got {dt}")
    return np.finfo(np.result_type(dt, np.float32)).dtype  # float16 is checked as float32, like the bounds


DEFAULT_MAX_N = 512


def _max_n(max_n):
    """``(max_n, declared)``: the declared longest input, or the default 512 when ``None``."""
    if max_n is None:
        return DEFAULT_MAX_N, False
    if int(max_n) < 1:
        raise ValueError(f"max_n must be a positive length, got {max_n}")
    return int(max_n), True


def _min_n(min_n, max_n):
    """Check the declared input-length range ``[min_n, max_n]`` and return ``min_n``."""
    if not 1 <= int(min_n) <= int(max_n):
        raise ValueError(f"min_n must be between 1 and max_n = {max_n}, got {min_n}")
    return int(min_n)


def _axis(axis, axis_arg, streaming=False):
    """Validate the declared ``axis`` and ``axis_arg`` and return them."""
    if axis is None:
        if axis_arg is not None:
            raise ValueError("axis_arg needs axis=, the axis the operator works along when called without one")
        return None, None
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
        raise TypeError(f"axis must be an integer (the default time axis, such as -1 or 0), got {axis!r}")
    if axis_arg is not None:
        if streaming:
            raise ValueError("axis_arg is not supported for block processors: declare their default axis only")
        if not isinstance(axis_arg, str) or not axis_arg.isidentifier():
            raise TypeError(f"axis_arg must be the name of the axis keyword, such as 'axis', got {axis_arg!r}")
    return int(axis), axis_arg


def hermitian_extend(half, n):
    """Full length-``n`` DFT from the ``n // 2 + 1`` bins of a real-input DFT.

    The result is the complex dtype of ``half``'s precision (complex128 for
    float64 or complex128 bins, complex64 for single precision): the
    extension never lowers the precision the relations then check.
    """
    half = np.asarray(half)
    full = np.empty(n, dtype=np.result_type(half.dtype, np.complex64))
    m = n // 2 + 1
    full[:m] = half[:m]
    if n > m:
        full[m:] = np.conj(half[1 : n - m + 1][::-1])
    return full


@dataclass
class TransformSpec:
    """Declaration of a transform, stored on ``func.__dsp_props__`` by ``transform``.

    Fields mirror the arguments of ``transform``; ``relations`` lists the
    relations that apply to this declaration.
    """

    func: Callable
    inverse: Callable | None = None
    kind: str = "dft"
    linear: bool = True
    parseval: bool = False
    parseval_scale: Callable[[int], float] = lambda n: n
    real_input_hermitian: bool = False
    real_input_only: bool = False
    inverse_takes_length: bool = False
    tolerance: ToleranceModel = field(default_factory=FFTTolerance)
    max_n: int = 512
    min_n: int = 1  # shortest input the operator accepts (the relations draw no shorter one)
    max_n_declared: bool = False  # an explicit max_n is a ceiling in every profile (no long inputs)
    precision: np.dtype = np.dtype(np.float64)
    tolerance_declared: bool = False  # a tolerance given in the declaration wins over a tolerance file
    float32: bool = False  # the operator also runs in single precision (float32 consistency relation)
    reference: Reference | None = None  # compared with it by the equivalence relation
    axis: int | None = None  # n-D inputs: the time axis when called without one (channels relation)
    axis_arg: str | None = None  # name of the axis keyword (axis relation)

    @property
    def relations(self):
        return [r for r in TRANSFORM_RELATIONS if r.applies(self)]

    @property
    def is_fourier(self):
        return self.kind in ("dft", "rdft")

    def full(self, x):
        """The transform of ``x`` as a full spectrum (rdft outputs are Hermitian-extended)."""
        y = np.asarray(self.func(x))
        if self.kind == "rdft":
            n = len(x)
            if y.shape != (n // 2 + 1,):
                raise AssertionError(f"rdft output has shape {y.shape}, expected ({n // 2 + 1},) for N={n}")
            return hermitian_extend(y, n)
        return y

    def invert(self, X, n):
        assert self.inverse is not None
        return np.asarray(self.inverse(X, n) if self.inverse_takes_length else self.inverse(X))


@dataclass
class StreamingSpec:
    """Declaration of a block processor, stored by ``streaming`` and ``stateful``.

    ``make`` is called with no argument to build a fresh processor whose
    ``process(block)`` method returns the output for that block. With
    ``axis`` declared, it is called with the shape of the channels instead
    (the input shape without the time axis, ``()`` for a 1-D input).
    """

    make: Callable
    tolerance: ToleranceModel = field(default_factory=lambda: FFTTolerance(c=1000.0))
    max_n: int = 512
    min_n: int = 1  # shortest input the operator accepts (the relations draw no shorter one)
    max_n_declared: bool = False  # an explicit max_n is a ceiling in every profile (no long inputs)
    precision: np.dtype = np.dtype(np.float64)
    tolerance_declared: bool = False  # a tolerance given in the declaration wins over a tolerance file
    float32: bool = False  # the operator also runs in single precision (float32 consistency relation)
    reference: Reference | None = None  # compared with it by the equivalence relation
    axis: int | None = None  # n-D inputs: the time axis when called without one (channels relation)
    axis_arg: str | None = None  # name of the axis keyword (axis relation)

    @property
    def relations(self):
        return [r for r in STREAMING_RELATIONS if r.applies(self)]

    def new(self, channels=()):
        """A fresh processor, for 1-D blocks or, with ``axis`` declared, for these channels."""
        return self.make() if self.axis is None else self.make(tuple(channels))


@dataclass
class LTISpec:
    """Declaration of an LTI filter, stored on ``func.__dsp_props__`` by ``lti_filter``.

    Fields mirror the arguments of ``lti_filter``.
    """

    func: Callable
    causal: bool = True
    transfer: tuple | None = None
    max_gain: float | None = None
    tolerance: ToleranceModel = field(default_factory=lambda: FFTTolerance(c=1000.0))
    max_n: int = 512
    min_n: int = 1  # shortest input the operator accepts (the relations draw no shorter one)
    max_n_declared: bool = False  # an explicit max_n is a ceiling in every profile (no long inputs)
    precision: np.dtype = np.dtype(np.float64)
    tolerance_declared: bool = False  # a tolerance given in the declaration wins over a tolerance file
    float32: bool = False  # the operator also runs in single precision (float32 consistency relation)
    reference: Reference | None = None  # compared with it by the equivalence relation
    axis: int | None = None  # n-D inputs: the time axis when called without one (channels relation)
    axis_arg: str | None = None  # name of the axis keyword (axis relation)
    complex_input: bool = False  # the relations draw complex inputs (and complex scalars) too

    @property
    def relations(self):
        return [r for r in LTI_RELATIONS if r.applies(self)]


def lti_filter(*, causal=True, transfer=None, max_gain=None, tolerance=None, max_n=None,
               precision=np.float64, float32=False, min_n=1, reference=None, axis=None, axis_arg=None,
               complex_input=None):
    """Declare a linear time-invariant filter applied with zero initial state.

    Checks linearity, time invariance and (if ``causal``) causality. With
    ``transfer=(b, a)`` it also checks the measured frequency response against
    B(z)/A(z), and the tolerance defaults to ``IIRTolerance(b, a)``, which
    follows the conditioning of a direct-form I recursion. With ``max_gain`` it checks
    that no input bounded by 1 gives an output above ``max_gain`` (a bounded
    gain on N <= ``max_n``, e.g. the l1 norm of the impulse response; not BIBO
    stability, since longer inputs are not tried).
    An unstable ``transfer`` (a pole on or outside the unit circle) raises
    ``ValueError``: no relation could fail against it.

    ``transfer`` may have complex coefficients (an analytic-signal or
    frequency-shifted filter); ``IIRTolerance`` then accounts for complex
    arithmetic. ``complex_input=True`` makes the relations draw complex
    signals too (real ones first), and complex scalars for linearity, so an
    operator that drops or conjugates the imaginary part of its input fails.
    The default, ``None``, is ``True`` for a complex ``transfer`` and
    ``False`` otherwise.

    ``precision`` (every declaration takes it) is the dtype of the generated
    inputs, ``np.float64`` by default. The tolerance uses its epsilon, and an
    output less precise than it (float32 out of float64 in) is a failure.
    Declare ``precision=np.float32`` for an operator meant to run in single
    precision: it then gets float32 inputs within float32 range.

    ``float32=True`` (every declaration takes it, with the default float64
    precision) declares that the operator also runs in single precision: the
    ``float32 consistency`` relation checks that its output on a float32 input
    agrees with its output on the same values in float64, to float32
    accuracy, and is at least float32.

    ``min_n`` (every declaration takes it, default 1) is the shortest input
    the operator is documented to accept, such as ``filtfilt``, which needs
    more samples than its padding: the relations then draw lengths in
    ``[min_n, max_n]`` only. Leave it at 1 unless the documentation rules
    shorter inputs out, since short inputs are where many faults show.

    ``reference`` (every declaration takes it) is a function ``x -> y`` that
    computes the expected output: an earlier or simpler implementation, an
    extended-precision one, or a closed form. The ``equivalence`` relation
    then compares the operator with it on every drawn input (see
    ``dp.equivalent``, which also adds a reference to a declaration).

    ``axis`` (every declaration takes it) declares that the operator takes
    n-D arrays and works along this axis when called without one (``-1``
    for ``lfilter``, ``0`` for ``resample_poly``). The ``channels``
    relation then checks, on 2-D and 3-D inputs, that each channel of the
    output is the output of that channel alone. ``axis_arg`` is the name of
    the keyword that selects another axis (``"axis"`` for SciPy): the
    ``axis`` relation checks that ``f(X, axis=k)`` is the output along the
    default axis of ``X`` with axis ``k`` moved there, moved back, for every
    valid ``k`` (negative ones too, and on 1-D inputs). The other relations
    keep drawing 1-D signals.
    """
    precision = _precision(precision)
    max_n, max_n_declared = _max_n(max_n)
    min_n = _min_n(min_n, max_n)
    axis, axis_arg = _axis(axis, axis_arg)
    declared = tolerance is not None
    if transfer is not None:
        from .core.iir import check_stable, is_complex

        check_stable(*transfer)
        if complex_input is None:
            complex_input = is_complex(*transfer)
    if tolerance is None:
        if transfer is not None:
            from .core.iir import IIRTolerance

            tolerance = IIRTolerance(*transfer)
        else:
            tolerance = FFTTolerance(c=1000.0)

    def decorate(func):
        return _declare(func, LTISpec(func=func, causal=causal, transfer=transfer, max_gain=max_gain,
                                      tolerance=tolerance, max_n=max_n, precision=precision,
                                      max_n_declared=max_n_declared, tolerance_declared=declared, float32=float32,
                                      min_n=min_n, reference=_reference(reference), axis=axis,
                                      axis_arg=axis_arg, complex_input=bool(complex_input)))

    return decorate


@dataclass
class MultirateSpec:
    """Declaration of a rational resampler, stored on ``func.__dsp_props__`` by ``resampler``.

    Fields mirror the arguments of ``resampler``; ``length`` is the resolved
    output-length rule (a callable ``N -> length``, or ``None``).
    """

    func: Callable
    up: int = 1
    down: int = 1
    causal: bool = False
    length: Callable[[int], int] | None = None
    dc_gain: float | None = 1.0
    ripple: float = 1e-2
    stopband: float | None = 0.1
    tolerance: ToleranceModel = field(default_factory=lambda: FFTTolerance(c=1000.0))
    max_n: int = 512
    min_n: int = 1  # shortest input the operator accepts (the relations draw no shorter one)
    max_n_declared: bool = False  # an explicit max_n is a ceiling in every profile (no long inputs)
    precision: np.dtype = np.dtype(np.float64)
    tolerance_declared: bool = False  # a tolerance given in the declaration wins over a tolerance file
    float32: bool = False  # the operator also runs in single precision (float32 consistency relation)
    reference: Reference | None = None  # compared with it by the equivalence relation
    axis: int | None = None  # n-D inputs: the time axis when called without one (channels relation)
    axis_arg: str | None = None  # name of the axis keyword (axis relation)
    zero_padded: bool = True  # zeros beyond the ends of the signal (periodic time invariance)

    @property
    def relations(self):
        return [r for r in MULTIRATE_RELATIONS if r.applies(self)]

    def expected_length(self, n):
        assert self.length is not None
        return self.length(n)


def resampler(up=1, down=1, *, causal=False, length="ceil", dc_gain=1.0, ripple=1e-2,
              stopband=0.1, tolerance=None, max_n=None, precision=np.float64, float32=False, min_n=1,
              reference=None, axis=None, axis_arg=None, zero_padded=True):
    """Declare a rational resampler (up by ``up``, down by ``down``), like ``resample_poly``.

    Checks linearity and periodic time invariance (an input delay of
    ``down`` samples gives an output delay of ``up`` samples). Also, unless
    disabled with ``None``: the output length (``"ceil"``: ceil(N up / down),
    ``"floor"``, or a callable), the DC gain within ``ripple`` away from the
    edges, and, when decimating, that a tone above the output Nyquist
    frequency comes out below ``stopband`` (relative amplitude). ``precision``,
    ``float32``, ``reference``, ``axis`` and ``axis_arg`` as for ``lti_filter``.

    ``zero_padded=False`` declares a resampler that extends the signal beyond
    its ends with something other than zeros (``padtype="edge"``,
    ``"reflect"``, ``"mean"``... of ``resample_poly``, ``zero_phase=True`` of
    ``decimate``): delaying the input by zeros then changes the output near
    the start, so the periodic time invariance is not checked. The other
    relations are.
    """
    precision = _precision(precision)
    max_n, max_n_declared = _max_n(max_n)
    min_n = _min_n(min_n, max_n)
    axis, axis_arg = _axis(axis, axis_arg)
    if up < 1 or down < 1:
        raise ValueError("up and down must be positive integers")
    rules = {
        "ceil": lambda n: -(-n * up // down),
        "floor": lambda n: n * up // down,
        None: None,
    }
    rule = rules[length] if (length is None or isinstance(length, str)) else length

    def decorate(func):
        return _declare(func, MultirateSpec(func=func, up=up, down=down, causal=causal, length=rule,
                                            dc_gain=dc_gain, ripple=ripple, stopband=stopband,
                                            tolerance=tolerance or FFTTolerance(c=1000.0), max_n=max_n,
                                            max_n_declared=max_n_declared,
                                            precision=precision, tolerance_declared=tolerance is not None,
                                            float32=float32, min_n=min_n, reference=_reference(reference),
                                            axis=axis, axis_arg=axis_arg, zero_padded=zero_padded))

    return decorate


def streaming(*, tolerance=None, max_n=None, precision=np.float64, float32=False, min_n=1, reference=None,
              axis=None):
    """Declare a block processor: a class (or factory) whose instances have ``process(block)``.

    ``dp.verify`` then checks that a split into blocks gives the same output
    as one call. The splits drawn mix arbitrary cut points (up to
    ``max(N, 16)`` blocks, empty and one-sample blocks included), blocks of
    one sample, and blocks of a fixed size (see ``generators.block_splits``).
    ``precision``, ``float32`` and ``reference`` as for ``lti_filter``; the
    reference is compared with one ``process`` call on the whole signal.

    ``axis`` declares that ``process`` takes n-D blocks, cut along this
    axis. ``make`` (the class or factory) is then called with the shape of
    the channels (the block shape without the time axis, ``()`` for 1-D
    blocks), so that it can size its state, and the ``channels`` relation
    checks that n-D blocks give, channel by channel, the output of each
    channel alone in one call.
    """
    precision = _precision(precision)
    max_n, max_n_declared = _max_n(max_n)
    min_n = _min_n(min_n, max_n)
    axis, _ = _axis(axis, None, streaming=True)

    def decorate(make):
        return _declare(make, StreamingSpec(make=make, tolerance=tolerance or FFTTolerance(c=1000.0),
                                            max_n=max_n, max_n_declared=max_n_declared, precision=precision,
                                            tolerance_declared=tolerance is not None, float32=float32,
                                            min_n=min_n, reference=_reference(reference), axis=axis))

    return decorate


class _StatefulProcessor:
    def __init__(self, func, init_state):
        self.func = func
        self.state = init_state() if callable(init_state) else np.array(init_state, copy=True)

    def process(self, block):
        y, self.state = self.func(block, self.state)
        return y


def stateful(func, init_state, **kwargs):
    """Wrap ``func(block, state) -> (out, state)`` (e.g. lfilter with zi) as a streaming operator.

    ``init_state`` is the initial state, or a function returning it. With
    ``axis=`` (n-D blocks), it must be a function of the shape of the
    channels, such as ``lambda ch: np.zeros(ch + (order,))`` for ``lfilter``
    along the last axis.
    """
    make: Callable
    if kwargs.get("axis") is not None:
        if not callable(init_state):
            raise TypeError("with axis=, init_state must be a function of the shape of the channels")

        def make(channels=()):
            return _StatefulProcessor(func, lambda: init_state(channels))
    else:
        def make():
            return _StatefulProcessor(func, init_state)

    # report and collect it under the wrapped function's name and module (pytest plugin)
    for attr in ("__module__", "__name__", "__qualname__"):
        if hasattr(func, attr):
            setattr(make, attr, getattr(func, attr))
    return streaming(**kwargs)(make)


def transform(inverse=None, *, kind="dft", linear=True, parseval=False, parseval_scale=None,
              real_input_hermitian=False, real_input_only=None, inverse_takes_length=None,
              tolerance=None, max_n=None, precision=np.float64, float32=False, min_n=1, reference=None,
              axis=None, axis_arg=None):
    """Declare a function as a transform; ``dp.verify`` then checks it.

    ``kind="dft"``: complex DFT (shift and convolution theorems apply).
    ``kind="rdft"``: real-input DFT returning ``N // 2 + 1`` bins, like
    ``numpy.fft.rfft``; its inverse is called as ``inverse(X, N)``.
    ``kind="generic"``: any linear transform (DCT, wavelets, STFT...): only
    linearity, Parseval and inversibility are checked.
    ``precision``, ``float32``, ``reference``, ``axis`` and ``axis_arg`` as
    for ``lti_filter``; the ``channels`` and ``axis`` relations compare the
    raw outputs (``N // 2 + 1`` bins for ``rdft``).
    """
    precision = _precision(precision)
    max_n, max_n_declared = _max_n(max_n)
    min_n = _min_n(min_n, max_n)
    axis, axis_arg = _axis(axis, axis_arg)
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if real_input_only is None:
        real_input_only = kind == "rdft"
    if inverse_takes_length is None:
        inverse_takes_length = kind == "rdft"

    def decorate(func):
        return _declare(func, TransformSpec(
            func=func,
            inverse=inverse,
            kind=kind,
            linear=linear,
            parseval=parseval,
            parseval_scale=parseval_scale or (lambda n: n),
            real_input_hermitian=real_input_hermitian,
            real_input_only=real_input_only,
            inverse_takes_length=inverse_takes_length,
            tolerance=tolerance or FFTTolerance(),
            max_n=max_n,
            max_n_declared=max_n_declared,
            precision=precision,
            tolerance_declared=tolerance is not None,
            float32=float32,
            min_n=min_n,
            reference=_reference(reference),
            axis=axis,
            axis_arg=axis_arg,
        ))

    return decorate


def _reference(reference, tolerance=None, name=""):
    """A ``Reference`` from what a declaration was given (``None``, a callable or a ``Reference``)."""
    if reference is None or isinstance(reference, Reference):
        return reference
    if not callable(reference):
        raise TypeError(f"reference must be a function x -> expected output, got {reference!r}")
    return Reference(reference, tolerance, name)


def _declare(obj, spec):
    """Store ``spec`` on ``obj``, keeping a reference that ``dp.equivalent`` attached first.

    So that ``@dp.equivalent(ref)`` works above or below the other decorator.
    """
    previous = getattr(obj, "__dsp_props__", None)
    if spec.reference is None and isinstance(previous, ReferenceSpec):
        spec.reference = previous.reference
    obj.__dsp_props__ = spec
    return obj


@dataclass
class ReferenceSpec:
    """Declaration made by ``dp.equivalent`` alone: an operator checked against a reference only."""

    func: Callable
    reference: Reference
    tolerance: ToleranceModel = field(default_factory=FFTTolerance)
    max_n: int = 512
    min_n: int = 1
    max_n_declared: bool = False
    precision: np.dtype = np.dtype(np.float64)
    complex_input: bool = False
    tolerance_declared: bool = False
    float32: bool = False
    axis: int | None = None
    axis_arg: str | None = None
    relative_to_input: bool = False  # errors relative to ||x||, as for filters (an operator that attenuates)

    @property
    def relations(self):
        return [r for r in EQUIVALENCE_RELATIONS if r.applies(self)]


_UNSET: Any = object()


def equivalent(reference=None, *, tolerance=None, name="", max_n=_UNSET, min_n=_UNSET, precision=_UNSET,
               complex_input=_UNSET, float32=_UNSET, axis=_UNSET, axis_arg=_UNSET, relative_to_input=_UNSET):
    """Declare that an operator computes the same values as ``reference``.

    ``reference(x)`` returns the expected output for the input ``x``: an
    earlier or simpler implementation, an extended-precision computation
    (``dp.core.extended_dft``, ``dp.core.longdouble_lfilter``), or a closed
    form. It may return an array or a ``DoubleDouble`` pair. The
    ``equivalence`` relation compares the operator's output with it, in L2
    norm, on every drawn input, and shrinks a failing input like any other
    relation. This is the relation that sees a wrong operator of the right
    class, which the structural relations cannot (``docs/blind-spots.md``).

    Above or below another declaration, it adds the reference to it, and all
    the relations of that declaration still run::

        @dp.equivalent(lambda x: signal.lfilter(b, a, x))
        @dp.lti_filter(transfer=(b, a))
        def my_filter(x): ...

    ``reference=None`` there takes the declaration's extended-precision
    reference, as ``dp.calibrate`` does (``extended_dft`` for a ``dft`` or
    ``rdft`` transform, ``longdouble_lfilter`` for a filter with
    ``transfer=``). ``tolerance`` replaces the declaration's tolerance model
    for this relation only; the default is the declaration's (or its
    calibration, with a tolerance file). The input options (``max_n``,
    ``min_n``, ``precision``) are the declaration's.

    Alone, it declares an operator of no other kind, checked against the
    reference only (and in single precision with ``float32=True``), on real
    inputs, or complex ones with ``complex_input=True``. Its tolerance is
    ``tolerance``, by default ``FFTTolerance()`` (20 eps log2 N) relative to
    the norm of the reference output, or to the norm of the input with
    ``relative_to_input=True``, as for filters and resamplers: the choice for
    an operator that may attenuate its input (a filter in the frequency
    domain), whose rounding errors scale with the input and not with an output
    that can be much smaller. ``axis`` and ``axis_arg`` as for ``lti_filter``
    (the reference itself is called on 1-D signals only).
    """
    standalone = {"max_n": max_n, "min_n": min_n, "precision": precision, "complex_input": complex_input,
                  "float32": float32, "axis": axis, "axis_arg": axis_arg, "relative_to_input": relative_to_input}

    def decorate(obj):
        spec = getattr(obj, "__dsp_props__", None)
        from .family import FamilySpec

        if isinstance(spec, FamilySpec):
            raise TypeError("dp.equivalent on a family: give the reference to the declaration that the "
                            "factory returns (reference= or dp.equivalent inside the factory)")
        if spec is None or isinstance(spec, ReferenceSpec):
            if reference is None:
                raise TypeError("dp.equivalent() without a reference takes the declaration's extended "
                                "reference: put it above the other decorator, or give a reference function")
            opts = {k: v for k, v in standalone.items() if v is not _UNSET}
            n_max, n_declared = _max_n(opts.get("max_n"))
            ax, ax_arg = _axis(opts.get("axis"), opts.get("axis_arg"))
            obj.__dsp_props__ = ReferenceSpec(
                func=obj, reference=_reference(reference, None, name),
                tolerance=tolerance or FFTTolerance(), max_n=n_max, max_n_declared=n_declared,
                min_n=_min_n(opts.get("min_n", 1), n_max),
                precision=_precision(opts.get("precision", np.float64)),
                complex_input=bool(opts.get("complex_input", False)),
                tolerance_declared=tolerance is not None, float32=bool(opts.get("float32", False)),
                axis=ax, axis_arg=ax_arg, relative_to_input=bool(opts.get("relative_to_input", False)))
            return obj
        given_opts = sorted(k for k, v in standalone.items() if v is not _UNSET)
        if given_opts:
            raise TypeError(f"dp.equivalent on a declared operator takes its input options from the "
                            f"declaration; set {given_opts} there")
        if reference is None:
            from .core.calibration import extended_dft_max_n
            from .tolerances import default_reference

            label, func = default_reference(spec)
            cap = extended_dft_max_n() if label.startswith("extended_dft") else None
            ref = Reference(func, tolerance, name or label, max_n=cap)
        else:
            ref = _reference(reference, tolerance, name)
        obj.__dsp_props__ = dataclasses.replace(spec, reference=ref)
        return obj

    return decorate


@dataclass(frozen=True)
class Profile:
    """A cost profile: how hard ``verify`` searches when no ``max_examples`` is given.

    ``max_examples`` inputs per relation, of lengths up to the declaration's ``max_n``. With
    ``long_max_n``, a second, long phase then draws ``long_examples`` more inputs per relation
    with lengths in ``(max_n, long_max_n]``, for the declarations that leave ``max_n`` at its
    default (an explicit ``max_n`` is a ceiling in every profile). It reaches the code paths of
    long signals (FFT plans, block sizes, overflowing indices) at the cost of a few inputs.
    """

    name: str
    max_examples: int
    description: str = ""
    long_max_n: int | None = None
    long_examples: int = 0


LONG_MAX_N = 1 << 16
PROFILES = {
    "fast": Profile("fast", 30, "a few seconds per operator, for every commit"),
    "default": Profile("default", 200, "the default search"),
    "nightly": Profile("nightly", 2000, "bug hunting, for scheduled runs; then 20 inputs up to N = 2^16",
                       long_max_n=LONG_MAX_N, long_examples=20),
}
PROFILE_ENV = "DSP_PROPS_PROFILE"
_active_profile: str | None = None


def set_profile(name: str | None) -> None:
    """Make ``name`` (``"fast"``, ``"default"`` or ``"nightly"``) the profile ``verify`` uses.

    ``None`` goes back to the ``DSP_PROPS_PROFILE`` environment variable, then ``"default"``.
    An explicit ``max_examples`` always wins over the profile.
    """
    global _active_profile
    if name is not None:
        get_profile(name)
    _active_profile = name


def get_profile(name: str | Profile | None = None) -> Profile:
    """The profile named ``name``, or the active one (``set_profile``, ``DSP_PROPS_PROFILE``, ``"default"``).

    A ``Profile`` is returned as it is, so that ``verify(profile=Profile(...))`` takes a custom one.
    """
    if isinstance(name, Profile):
        return name
    name = name or _active_profile or os.environ.get(PROFILE_ENV) or "default"
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"unknown dsp-props profile {name!r}; choose one of {sorted(PROFILES)}") from None


def _database(database):
    if database is None or not isinstance(database, (str, os.PathLike)):
        return database
    from hypothesis.database import DirectoryBasedExampleDatabase

    return DirectoryBasedExampleDatabase(os.fspath(database))


# Every phase but ``explain``. The explain phase runs the shrunk failure again with parts of it
# varied, only to print which parts matter; dsp-props never shows that output. In Hypothesis
# 6.173.0 to 6.173.3 it also changed the failure that is finally replayed (and reported): the
# equivalence counterexample of the tests came out as 127 samples instead of 1 (fixed in 6.173.4).
_PHASES = tuple(p for p in Phase if p.name != "explain")


def _hypothesis_test(rel, spec, max_examples, derandomize, seed=None, database=None, key=b""):
    def run_inner(inputs):
        trace["calls"] += 1
        snapshot = copy.deepcopy(inputs)  # as drawn, even if the operator writes into its input
        try:
            rel.check(spec, inputs)
        except Exception:
            # Hypothesis replays the shrunk example last, so this ends as the minimal input.
            trace["example"] = snapshot
            trace["has_example"] = True
            if trace["first_failure"] is None:
                trace["first_failure"] = trace["calls"]
            raise

    # Every relation shares this source, so the example database needs its own key for each
    # (operator, relation) pair, or saved counterexamples would be replayed on the wrong test.
    run_inner._hypothesis_internal_add_digest = key + b"\0" + rel.name.encode()  # type: ignore[attr-defined]
    run = settings(max_examples=max_examples, deadline=None, database=database,
                   derandomize=derandomize, suppress_health_check=list(HealthCheck),
                   print_blob=False, phases=_PHASES)(given(rel.inputs(spec))(run_inner))
    if seed is not None:
        run = _seed(seed)(run)
    trace: dict[str, Any] = {"calls": 0, "example": None, "has_example": False, "first_failure": None}
    return run, trace


def lengthened(rel, spec, ceiling: int):
    """The declaration ``spec`` with lengths in ``(max_n, top]`` for ``rel``, or ``None``.

    ``top`` is ``rel.long_max_n(spec, ceiling)``. ``None`` when ``max_n`` was declared (a
    ceiling then), when the relation has no long inputs, or when ``top`` is not beyond ``max_n``.
    A family keeps its parameters and lengthens each member it builds.
    """
    from .family import FamilySpec

    if isinstance(spec, FamilySpec):
        return spec.with_long_inputs(ceiling)
    if getattr(spec, "max_n_declared", True):
        return None
    top = rel.long_max_n(spec, ceiling)
    if top is None or top <= spec.max_n:
        return None
    return dataclasses.replace(spec, max_n=top, min_n=max(spec.min_n, spec.max_n + 1))


def _run(rel, run) -> BaseException | None:
    """Run one Hypothesis test and return the failure it raised, if any."""
    try:
        run()
    except FlakyFailure as exc:
        # the operator gave different results for the same input: hidden state
        return AssertionError(f"{rel.name}: non-deterministic operator (same input, different result): {exc}")
    except HypothesisException:
        raise  # misuse of the framework, not a property violation
    except Exception as exc:  # noqa: BLE001 - every failure is reported
        return exc
    return None


def _operator_key(func):
    module = getattr(func, "__module__", "") or ""
    name = getattr(func, "__qualname__", None) or getattr(func, "__name__", None) or repr(func)
    return f"{module}:{name}".encode()


def verify(func, *, max_examples=None, raise_on_failure=True, derandomize=False, seed=None,
           profile=None, relations=None, database=None, tolerances=None) -> Report:
    """Run every relation declared for ``func`` and return a report.

    ``max_examples`` is the number of inputs per relation; without it, the
    cost profile decides (``profile``, a name or a ``Profile``, else
    ``set_profile``, else the ``DSP_PROPS_PROFILE`` environment variable):
    ``"fast"`` 30, ``"default"`` 200, ``"nightly"`` 2000, then 20 long inputs
    per relation, of lengths beyond ``max_n`` up to 2^16, for declarations
    that leave ``max_n`` at its default. An explicit ``max_examples``
    replaces the profile, long inputs included.
    ``seed`` makes the run reproducible (the same inputs are drawn), which
    the benchmarks use to repeat experiments over independent seeds.
    ``relations`` restricts the run to the relations with these names.
    ``database`` is a Hypothesis example database, or a directory for one:
    failing inputs are saved there and replayed first on the next run
    (``None``, the default, saves nothing).
    ``tolerances`` is a tolerance file (``tolerances.json``, written by
    ``dsp-props calibrate``, or a ``ToleranceFile``): if it holds a
    calibration of ``func``, that calibration replaces the default tolerance
    model (a tolerance given in the declaration still wins). ``None`` reads
    the path from the ``DSP_PROPS_TOLERANCES`` environment variable, if set;
    ``"none"`` ignores it.
    """
    spec = getattr(func, "__dsp_props__", None)
    if spec is None:
        raise TypeError(f"{func!r} has no dsp-props declaration (use @dp.transform, @dp.lti_filter, @dp.resampler, @dp.streaming or @dp.equivalent)")
    from .tolerances import apply

    spec, tolerance_source = apply(spec, func, tolerances)
    long_max_n, long_examples = None, 0
    if max_examples is None:
        chosen = get_profile(profile)
        max_examples = chosen.max_examples
        long_max_n, long_examples = chosen.long_max_n, chosen.long_examples
    selected = spec.relations
    if relations is not None:
        wanted = [relations] if isinstance(relations, str) else list(relations)
        unknown = set(wanted) - {r.name for r in selected}
        if unknown:
            raise ValueError(f"{sorted(unknown)} not among the relations of this declaration: "
                             f"{[r.name for r in selected]}")
        selected = [r for r in selected if r.name in wanted]
    database = _database(database)
    key = _operator_key(func)
    failures, checked, long_checked, seconds = [], [], [], {}
    for rel in selected:
        checked.append(rel.name)
        run, trace = _hypothesis_test(rel, spec, max_examples, derandomize, seed, database, key)
        t0 = time.perf_counter()
        error = _run(rel, run)
        long_spec = None if error is not None or not (long_max_n and long_examples) else \
            lengthened(rel, spec, long_max_n)
        if long_spec is not None:
            # Long phase: a few inputs beyond max_n, with their own key in the example database.
            run, trace = _hypothesis_test(rel, long_spec, long_examples, derandomize, seed, database,
                                          key + b"\0long")
            try:
                error = _run(rel, run)
                long_checked.append(rel.name)
            except Unsatisfiable:
                pass  # a family whose members all declare max_n: no long input to draw
        seconds[rel.name] = time.perf_counter() - t0
        if error is not None:
            failures.append(Failure(rel.name, error, trace["example"], trace["first_failure"],
                                    has_example=trace["has_example"]))
    report = Report(getattr(func, "__name__", repr(func)), checked, failures,
                    kind=type(spec).__name__.replace("Spec", "").lower(),
                    examples_per_relation=max_examples, seconds=seconds, tolerance=tolerance_source,
                    long_checked=long_checked, long_examples=long_examples if long_checked else 0,
                    long_max_n=long_max_n if long_checked else None)
    if failures and raise_on_failure:
        raise PropertyViolation(report)
    return report
