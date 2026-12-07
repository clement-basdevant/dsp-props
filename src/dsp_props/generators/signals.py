"""Hypothesis strategies that produce signals a DSP engineer would recognise.

Every strategy takes the length ``n`` explicitly so that relations can draw
several signals of the same length. Generators are ordered so that Hypothesis
shrinks towards simple cases: short lengths, impulses, unit amplitude.
"""

from __future__ import annotations

import numpy as np
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

# Lengths that historically break DSP code: tiny, odd, prime, 2^k +/- 1.
PATHOLOGICAL_LENGTHS = [1, 2, 3, 5, 7, 8, 15, 16, 17, 31, 32, 33, 97, 127, 128, 129, 255, 256, 257]
# The same beyond the default max_n of 512, for the long inputs of the nightly profile and for
# declarations with a larger max_n: 2^k +/- 1 where code paths switch (FFT plans, block sizes,
# int16 indices at 2^15), and the largest primes below 2^13 and 2^16 (Bluestein's algorithm).
LONG_PATHOLOGICAL_LENGTHS = [1023, 1024, 1025, 4095, 4096, 4097, 8191, 16383, 16384, 16385,
                             32767, 32768, 32769, 65521, 65535, 65536]

# Above this length, white noise comes from a drawn seed: Hypothesis cannot draw every sample of
# a long array (it fills most of it with one repeated value), and a long counterexample is not
# read sample by sample anyway.
DRAWN_NOISE_MAX = 512

AMPLITUDES = [1.0, 1e-3, 1e3, 1e-100, 1e100]


def lengths(max_n: int = 512, min_n: int = 1) -> st.SearchStrategy[int]:
    """Signal lengths in [min_n, max_n], biased towards ``PATHOLOGICAL_LENGTHS``.

    Half the branches of the strategy are the pathological values, but
    Hypothesis does not draw the branches evenly: in runs of 200 examples
    with ``max_n = 512``, about 15 % of the drawn lengths are pathological.
    Beyond 512, ``LONG_PATHOLOGICAL_LENGTHS`` (2^k +/- 1 up to 2^16, large
    primes) join them.
    """
    patho = [n for n in PATHOLOGICAL_LENGTHS + LONG_PATHOLOGICAL_LENGTHS if min_n <= n <= max_n]
    if not patho:
        return st.integers(min_n, max_n)
    return st.one_of(st.sampled_from(patho), st.integers(min_n, max_n))


def amplitudes(dtype=np.float64):
    """The test amplitudes that ``dtype`` holds with room to spare (all of them in float64).

    A float32 operator cannot be given 1e-100 or 1e100: the cast alone would
    underflow or overflow, and the failure would say nothing about the operator.
    """
    info = np.finfo(dtype)
    return [a for a in AMPLITUDES if float(info.tiny) * 1e6 < a < float(info.max) / 1e6]


def _amplitude(dtype=np.float64):
    return st.sampled_from(amplitudes(dtype))


def _cast(dtype, strategy):
    """``strategy`` with its signals cast to ``dtype`` (complex ones to the matching complex dtype).

    The families build their signals in float64, the default, which is then left untouched.
    """
    if np.dtype(dtype) == np.float64:
        return strategy
    return strategy.map(lambda x: x.astype(np.result_type(dtype, np.complex64) if np.iscomplexobj(x) else dtype))


def impulse(n: int, dtype=np.float64):
    """A single non-zero sample at an arbitrary position, of length ``n``."""
    return _cast(dtype, st.builds(
        lambda k, a: _impulse(n, k, a), st.integers(0, n - 1), _amplitude(dtype)
    ))


def _impulse(n, k, a):
    x = np.zeros(n)
    x[k] = a
    return x


def dc(n: int, dtype=np.float64):
    """A constant signal of length ``n``."""
    return _cast(dtype, _amplitude(dtype).map(lambda a: np.full(n, a)))


def _sine(n, f, phi, a):
    t = np.arange(n)
    return a * np.cos(2 * np.pi * f * t + phi)


def offgrid_sine(n: int, dtype=np.float64):
    """Sinusoid whose normalised frequency is not a multiple of 1/N."""
    freq = st.floats(0.0, 0.5, allow_nan=False, exclude_max=False)
    phase = st.floats(-np.pi, np.pi, allow_nan=False)
    return _cast(dtype, st.builds(lambda f, p, a: _sine(n, f, p, a), freq, phase, _amplitude(dtype)))


def near_nyquist_sine(n: int, dtype=np.float64):
    """Sinusoid with normalised frequency in [0.45, 0.5], close to Nyquist."""
    freq = st.floats(0.45, 0.5, allow_nan=False)
    phase = st.floats(-np.pi, np.pi, allow_nan=False)
    return _cast(dtype, st.builds(lambda f, p, a: _sine(n, f, p, a), freq, phase, _amplitude(dtype)))


def close_tones(n: int, dtype=np.float64):
    """Two sinusoids separated by less than one frequency bin."""
    f0 = st.floats(0.01, 0.45, allow_nan=False)
    df = st.floats(0.0, 1.0, allow_nan=False)
    return _cast(dtype, st.builds(
        lambda f, d, a: _sine(n, f, 0.0, a) + _sine(n, f + d / max(n, 1), 0.3, a),
        f0,
        df,
        _amplitude(dtype),
    ))


def _uniform(n: int) -> st.SearchStrategy[np.ndarray]:
    """``n`` samples uniform in [-1, 1]: drawn one by one up to ``DRAWN_NOISE_MAX``, from a seed beyond."""
    if n <= DRAWN_NOISE_MAX:
        elems = st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False, width=64)
        return hnp.arrays(np.float64, n, elements=elems)
    return st.integers(0, 2**32 - 1).map(lambda seed: np.random.default_rng(seed).uniform(-1.0, 1.0, n))


def white_noise(n: int, dtype=np.float64):
    """Noise with independent samples in [-1, 1], scaled by one of the test amplitudes.

    Beyond ``DRAWN_NOISE_MAX`` samples the noise comes from a drawn seed (NumPy's default
    generator), so that a long signal is noise and not mostly one repeated value.
    """
    return _cast(dtype, st.builds(lambda x, a: a * x, _uniform(n), _amplitude(dtype)))


def sparse(n: int, dtype=np.float64):
    """A few impulses at arbitrary positions."""
    return _cast(dtype, st.builds(
        lambda idx, a: _sparse(n, idx, a),
        st.lists(st.integers(0, n - 1), min_size=1, max_size=min(n, 4)),
        _amplitude(dtype),
    ))


def _sparse(n, idx, a):
    x = np.zeros(n)
    for i, k in enumerate(idx):
        x[k] += a * (-1) ** i
    return x


SIGNAL_KINDS = [impulse, dc, offgrid_sine, near_nyquist_sine, close_tones, sparse, white_noise]


def signals(n: int, dtype=np.float64):
    """Any of the signal families above, of length ``n``, in the real floating dtype ``dtype``."""
    return st.one_of([kind(n, dtype) for kind in SIGNAL_KINDS])


def complex_exponential(n: int, dtype=np.float64):
    """exp(i (2 pi f t + phi)) with f in [-0.5, 0.5]: negative frequencies have no real counterpart."""
    freq = st.floats(-0.5, 0.5, allow_nan=False)
    phase = st.floats(-np.pi, np.pi, allow_nan=False)
    return _cast(dtype, st.builds(
        lambda f, p, a: a * np.exp(1j * (2 * np.pi * f * np.arange(n) + p)), freq, phase, _amplitude(dtype)
    ))


def complex_noise(n: int, dtype=np.float64):
    """Noise with independent real and imaginary parts in [-1, 1], scaled by a test amplitude."""
    part = _uniform(n)
    return _cast(dtype, st.builds(lambda re, im, a: a * (re + 1j * im), part, part, _amplitude(dtype)))


def complex_signals(n: int, dtype=np.float64):
    """Real signals first (so failures shrink to real input when they can), then complex ones.

    Besides the two families above, ``x + i y`` with ``x`` and ``y`` any real
    signals catches code that mixes up or drops the imaginary part of its input.
    """
    return st.one_of(
        signals(n, dtype),
        complex_exponential(n, dtype),
        st.builds(lambda x, y: x + 1j * y, signals(n, dtype), signals(n, dtype)),
        complex_noise(n, dtype),
    )


@st.composite
def signal_pairs(draw, max_n: int = 512, complex: bool = False, dtype=np.float64, min_n: int = 1):
    """Two signals of the same length (drawn from ``lengths(max_n, min_n)``), complex ones too if ``complex``."""
    n = draw(lengths(max_n, min_n))
    kind = complex_signals if complex else signals
    return draw(kind(n, dtype)), draw(kind(n, dtype))


@st.composite
def block_splits(draw, n: int, max_blocks: int | None = None):
    """Cut points splitting a length-``n`` signal into blocks.

    Three kinds of split are mixed:

    - arbitrary cut points, up to ``max_blocks`` blocks (default
      ``max(n, 16)``, so that even short signals can be cut into more than ten
      blocks by adding empty ones);
    - every block of a single sample (``n`` blocks);
    - blocks of a fixed size ``B``, the last one possibly shorter.

    Arbitrary cuts come first so that counterexamples shrink towards few
    blocks. They include empty blocks and blocks of a single sample, the
    cases that expose state-handling bugs in streaming code; the two regular
    splits reach large numbers of calls, which a few arbitrary cuts rarely
    do (a processor that loses its state at its tenth call, say).
    """
    if max_blocks is None:
        max_blocks = max(n, 16)
    kind = draw(st.sampled_from(["arbitrary", "ones", "fixed"]))
    if kind == "ones":
        return list(range(1, n))
    if kind == "fixed":
        size = draw(st.integers(1, max(n, 1)))
        return list(range(size, n, size))
    return sorted(draw(st.lists(st.integers(0, n), max_size=max_blocks - 1)))


def split_blocks(x, cuts):
    """Split ``x`` at the sorted cut points ``cuts`` (from ``block_splits``) into a list of blocks."""
    edges = [0, *cuts, len(x)]
    return [x[i:j] for i, j in zip(edges[:-1], edges[1:])]


# --- multichannel arrays ------------------------------------------------------------------------


def channel_shapes(min_dims: int = 1, max_dims: int = 2, max_size: int = 3) -> st.SearchStrategy[tuple]:
    """Shapes of the channel (batch) dimensions of an n-D signal: ``min_dims`` to ``max_dims``
    dimensions of 1 to ``max_size`` each.

    Size-1 dimensions come first, so that counterexamples shrink to a single channel when the
    fault does not need more; a size of 1 is also where squeezing and broadcasting bugs show.
    """
    return st.lists(st.integers(1, max_size), min_size=min_dims, max_size=max_dims).map(tuple)


@st.composite
def multichannel(draw, n: int, shape: tuple = (), axis: int = -1, dtype=np.float64, complex: bool = False):
    """An n-D signal: one independent signal of length ``n`` per channel, along ``axis``.

    The array has ``len(shape) + 1`` dimensions: ``shape`` for the channels, with the time axis
    inserted at position ``axis``. Each channel is drawn from ``signals`` (``complex_signals`` if
    ``complex``), with its own kind and amplitude, so that a fault that mixes, swaps or drops
    channels changes the output. The array is either C-contiguous or a strided view (time axis
    moved into place by ``np.moveaxis``), the layout most n-D code receives from a transpose.
    """
    count = int(np.prod(shape, dtype=np.int64)) if shape else 1
    kind = complex_signals if complex else signals
    channels = draw(st.lists(kind(n, dtype), min_size=count, max_size=count))
    stacked = np.stack(channels).reshape(tuple(shape) + (n,))
    moved = np.moveaxis(stacked, -1, axis)
    if draw(st.booleans()):
        return moved  # a strided view (when the time axis is not last)
    return np.ascontiguousarray(moved)
