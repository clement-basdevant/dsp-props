"""Relations for n-D (multichannel) inputs and the ``axis`` argument (idea 1.2).

Every other relation draws 1-D signals, so the code that handles a batch of channels or an
``axis`` argument is never executed (``docs/automutation.md``: most of the SciPy mutants that the
declarations never reach are there, and a wrong default ``axis`` is invisible on a 1-D input).
Two relations close this, for an operator declared with ``axis=`` (and ``axis_arg=``):

* ``channels``: processing an n-D array along the declared axis is processing each channel alone;
* ``axis``: the result along ``axis=k`` is the result along the default axis of the transposed
  input, transposed back.

Channels are compared one by one, each with the declaration's tolerance relative to its own norm,
so a channel of amplitude 1e-100 next to one of 1e100 is judged on its own scale.
"""

from __future__ import annotations

import numpy as np
from hypothesis import strategies as st

from ..core.tolerance import ToleranceError, assert_close, check_precision, norm
from ..generators import block_splits, channel_shapes, lengths, multichannel
from .base import Relation

MAX_NDIM = 3


def _min_ndim(axis: int) -> int:
    """The fewest dimensions for which ``axis`` is a valid axis."""
    return axis + 1 if axis >= 0 else -axis


def _complex_input(spec) -> bool:
    from .equivalence import _complex_input as complex_input

    return complex_input(spec)


def _call(spec, x, **kwargs):
    """The operator's output on ``x`` (one ``process`` call on a fresh processor for a block processor)."""
    from ..api import StreamingSpec

    if isinstance(spec, StreamingSpec):
        channels = x.shape[:spec.axis % x.ndim] + x.shape[spec.axis % x.ndim + 1:]
        return np.asarray(spec.new(channels).process(x))
    return np.asarray(spec.func(x, **kwargs))


def _relative_to_input(spec) -> bool:
    from .equivalence import _relative_to_input as relative

    return relative(spec)


def compare_channels(spec, actual, x, expected_of, axis, what):
    """Compare ``actual`` (the operator's n-D output) with ``expected_of(channel)``, channel by channel.

    ``x`` is the n-D input and ``axis`` the position of its time axis (the same position in the
    output). Each 1-D channel of ``x`` is given, as a contiguous copy, to ``expected_of``.
    """
    check_precision(actual, spec.precision, what)
    if actual.ndim != x.ndim:
        raise ToleranceError(f"{what}: output has {actual.ndim} dimensions for an input of shape {x.shape}, "
                             f"expected {x.ndim}")
    xm = np.moveaxis(x, axis, -1)
    am = np.moveaxis(actual, axis, -1)
    if am.shape[:-1] != xm.shape[:-1]:
        raise ToleranceError(f"{what}: output shape {actual.shape} for input shape {x.shape} (time axis {axis}): "
                             f"the channel dimensions {xm.shape[:-1]} are not kept")
    for idx in np.ndindex(xm.shape[:-1]):
        channel = np.array(xm[idx])
        expected = expected_of(channel)
        if expected.ndim != 1:
            raise ToleranceError(f"{what}: the operator returns shape {expected.shape} for a 1-D input")
        ref = norm(channel) if _relative_to_input(spec) else None
        assert_close(am[idx], expected, spec.tolerance, ref_norm=ref,
                     what=f"{what}, channel {idx} of input shape {x.shape} (time axis {axis})",
                     precision=spec.precision)


@st.composite
def _nd_signal(draw, spec, ndims, axis_of):
    """``(x, axis)``: an n-D signal with ``ndims`` drawn dimensions and its time axis at ``axis_of(ndim)``."""
    n = draw(lengths(spec.max_n, spec.min_n))
    ndim = draw(st.sampled_from(ndims))
    axis = draw(axis_of(ndim))
    shape = draw(channel_shapes(ndim - 1, ndim - 1))
    return draw(multichannel(n, shape, axis, spec.precision, _complex_input(spec))), axis


class Channels(Relation):
    """f(X) along the declared axis, channel by channel, equals f(x) for each channel x of X alone.

    Applies to operators declared with ``axis=`` (the axis they work along when called without
    one). X has 2 or 3 dimensions, of 1 to 3 channels each, with independent signals per channel,
    C-contiguous or a strided view. A block processor gets X in blocks cut along the axis (as
    in ``block invariance``), from a processor built for these channels, and is compared with
    one call per channel: this is where state of the wrong shape shows.
    """

    name = "channels"

    def applies(self, spec):
        return getattr(spec, "axis", None) is not None

    def inputs(self, spec):
        from ..api import StreamingSpec

        low = max(2, _min_ndim(spec.axis))
        ndims = list(range(low, max(low, MAX_NDIM) + 1))
        x = _nd_signal(spec, ndims, lambda ndim: st.just(spec.axis % ndim)).map(lambda p: p[0])
        if isinstance(spec, StreamingSpec):
            return x.flatmap(lambda x: st.tuples(st.just(x), block_splits(x.shape[spec.axis % x.ndim])))
        return x

    def check(self, spec, inputs):
        from ..api import StreamingSpec

        if isinstance(spec, StreamingSpec):
            x, cuts = inputs
        else:
            x, cuts = inputs, None
        axis = spec.axis % x.ndim
        if cuts is None:
            actual = _call(spec, x.copy())
            what = self.name
        else:
            channels = x.shape[:axis] + x.shape[axis + 1:]
            proc = spec.new(channels)
            edges = [0, *cuts, x.shape[axis]]
            parts = []
            for i, j in zip(edges[:-1], edges[1:]):
                index = [slice(None)] * x.ndim
                index[axis] = slice(i, j)
                parts.append(np.asarray(proc.process(x[tuple(index)].copy())))
            actual = np.concatenate(parts, axis=axis)
            what = f"{self.name} (cuts={cuts})"
        compare_channels(spec, actual, x, lambda c: _call(spec, c), axis, what)


class AxisArgument(Relation):
    """f(X, axis=k) equals f applied along the default axis to X with axis k moved there, moved back.

    Applies to operators declared with ``axis_arg=`` (the name of their axis keyword) and
    ``axis=`` (their default axis). X has 1 to 3 dimensions, and k is any valid axis, negative
    ones included: on a 1-D input, ``f(x, axis=0)`` and ``f(x, axis=-1)`` must both equal
    ``f(x)``. The transposed call is compared channel by channel, as in ``channels``.
    """

    name = "axis"

    def applies(self, spec):
        return getattr(spec, "axis_arg", None) is not None

    def inputs(self, spec):
        low = _min_ndim(spec.axis)
        ndims = list(range(low, max(low, MAX_NDIM) + 1))

        def axes(ndim):  # non-negative axes first, so that failures shrink to them
            return st.sampled_from([*range(ndim), *range(-ndim, 0)])

        return _nd_signal(spec, ndims, axes)

    def check(self, spec, inputs):
        x, k = inputs
        a0 = spec.axis % x.ndim
        actual = _call(spec, x.copy(), **{spec.axis_arg: k})
        moved = np.asarray(_call(spec, np.moveaxis(x, k, a0).copy()))
        if moved.ndim != x.ndim:
            raise ToleranceError(f"{self.name}: output has {moved.ndim} dimensions for an input of shape "
                                 f"{x.shape}, expected {x.ndim}")
        expected = np.moveaxis(moved, a0, k)
        if actual.shape != expected.shape:
            raise ToleranceError(f"{self.name} ({spec.axis_arg}={k}): output shape {actual.shape}, expected "
                                 f"{expected.shape} (the output along the default axis {spec.axis}, moved to {k})")
        k_pos = k % x.ndim
        em = np.moveaxis(expected, k_pos, -1)
        index = iter(np.ndindex(em.shape[:-1]))

        def expected_of(_channel):  # channels come in the same order as in compare_channels
            return em[next(index)]

        compare_channels(spec, actual, x, expected_of, k_pos, f"{self.name} ({spec.axis_arg}={k})")


CHANNELS = Channels()
AXIS = AxisArgument()
CHANNEL_RELATIONS = [CHANNELS, AXIS]
