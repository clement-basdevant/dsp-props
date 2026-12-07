# Relations catalogue

A declaration fixes what an operator is; `dp.verify` then runs every relation
that applies to that declaration, each on up to `max_examples` generated inputs
(200 by default). The relations are proved in the companion article (and in Coq
in the repository's `proofs/` folder); they are stated here on finite sequences
of length N, as implementations compute them. Notation: T a transform, H a
filter, R a resampler, D_s a delay by s samples with zero filling, S_s a
circular shift.

All comparisons use the ℓ2 norm of the error against a [tolerance
model](tolerances.md), never an element-wise `rtol`.

## Transforms: `dp.transform`

| Relation (report name) | Checked property | Applies when |
| --- | --- | --- |
| `linearity` | T(αx + βy) = αTx + βTy, with complex α, β (real if the transform takes real input only) | `linear=True` (default) |
| `circular shift` | T(S_s x)[k] = e^{-2iπks/N} Tx[k], with s in [-1024, 1024] reduced modulo N in integers | `kind="dft"` or `"rdft"` |
| `parseval` | ‖Tx‖² = c(N) ‖x‖², c given by `parseval_scale` (default N, as for an unnormalised DFT) | `parseval=True` |
| `hermitian symmetry` | real x ⇒ Tx[k] = conj(Tx[-k mod N]) | `kind="dft"` and `real_input_hermitian=True` |
| `inversibility` | inverse(Tx) = x | `inverse` given |
| `convolution theorem` | inverse(Tx · Ty) = x ⊛ y, the circular convolution computed directly | `kind="dft"` or `"rdft"`, and `inverse` given |
| `real DC/Nyquist bins` | the DC bin, and the Nyquist bin for even N, are real | `kind="rdft"` |

For `kind="rdft"` the transform must return `N // 2 + 1` bins (any other shape
fails), and the relations act on the Hermitian extension of the output to N
bins. Its inverse is called as `inverse(X, N)`; set `inverse_takes_length` to
override this.

```python
import numpy as np
from scipy import fft
import dsp_props as dp

# Complex DFT
dp.transform(inverse=np.fft.ifft, parseval=True, real_input_hermitian=True)(np.fft.fft)

# Real-input DFT: the inverse receives the length N
dp.transform(inverse=np.fft.irfft, kind="rdft", parseval=True)(np.fft.rfft)

# Orthonormal DCT-II: generic linear transform, energy-preserving
@dp.transform(kind="generic", inverse=lambda X: fft.idct(X, norm="ortho"),
              parseval=True, parseval_scale=lambda n: 1.0)
def dct(x):
    return fft.dct(x, norm="ortho")
```

## LTI filters: `dp.lti_filter`

The function is applied from zero initial state. Tolerances are relative to the
norm of the *input*, which is what filter error models bound.

| Relation | Checked property | Applies when |
| --- | --- | --- |
| `linearity` | H(αx + βy) = αHx + βHy, real α, β (complex too with complex inputs) | always |
| `time invariance` | H(D_s x) = D_s(Hx), s in [1, 32]; for a non-causal filter, the first s output samples are dropped before comparing | always |
| `causality` | changing x[n] for n ≥ k leaves y[n] unchanged for n < k | `causal=True` (default) |
| `transfer function` | the DFT of the impulse response, measured over L samples (enough to decay, but at most 2^16), equals B(e^{iθ})/A(e^{iθ}) on the DFT grid, within the tolerance plus a bound on the truncated tail | `transfer=(b, a)` (needs SciPy) |
| `bounded gain` | for each generated length N ≤ `max_n`, the worst-case input with \|x[n]\| ≤ 1 gives \|y[n]\| ≤ G (a bounded gain on N ≤ `max_n`, not BIBO stability) | `max_gain=G` |

**Complex coefficients.** `transfer=(b, a)` may be complex (an analytic-signal
filter, a filter shifted in frequency): the transfer function is compared on
the whole circle, the tail bound and `IIRTolerance` account for complex
arithmetic (see [the tolerances](tolerances.md#complex-coefficients)), and the
worst-case input of `bounded gain` is conj(h)/|h| reversed. With
`complex_input=True` the relations draw complex signals too (real ones
first) and linearity uses complex scalars, so an operator that drops or
conjugates the imaginary part of its input fails. The default,
`complex_input=None`, is `True` for a complex `transfer` and `False`
otherwise (a real filter applied to complex data can declare it).

## Rational resamplers: `dp.resampler(up, down)`

A resampler by L/M is not time-invariant but periodically time-varying.

| Relation | Checked property | Applies when |
| --- | --- | --- |
| `linearity` | as for filters | always |
| `output length` | len(Rx) = ⌈N L / M⌉ (`length="ceil"`), ⌊N L / M⌋ (`"floor"`), or a callable | `length` not `None` |
| `periodic time invariance` | R(D_{Ms} x) = D_{Ls}(Rx), s in [1, 8]; a non-causal resampler is compared after dropping the first Ls output samples | `zero_padded=True` (default) |
| `DC gain` | a constant input gives the declared constant `dc_gain` within `ripple`, in the middle half of the output | `dc_gain` not `None` |
| `alias rejection` | a tone between 1.25 × the output Nyquist frequency and 0.95 × the input Nyquist frequency leaves an rms below `stopband / √2` in the middle half of the output | `stopband` not `None` and decimating enough for such a tone to exist (1.25 L/M < 0.9) |

```python
from scipy import signal

dp.resampler(2, 3)(lambda x: signal.resample_poly(x, 2, 3))
```

The DC-gain and alias-rejection relations draw signals of at least
64 × max(L, M) samples, so that the middle of the output is free of edge
transients.

`zero_padded=False` declares a resampler that extends the signal beyond its
ends with something other than zeros: `resample_poly` with `padtype="edge"`,
`"reflect"`, `"line"` or `"mean"`, `decimate` with `zero_phase=True`
(`filtfilt` extends both ends). Delaying such an input by zeros changes its
extension, so the periodic time invariance does not hold near the start and
is not checked; the other relations are.

## Streaming processors: `dp.streaming`, `dp.stateful`

| Relation | Checked property |
| --- | --- |
| `block invariance` | for a split drawn by `block_splits`, concatenating `process(block)` over the blocks of a fresh processor equals `process(x)` on another fresh processor. A split is one of three kinds: arbitrary cut points (up to max(N, 16) blocks, empty blocks and single samples included), blocks of one sample, or blocks of a fixed size B (the last one possibly shorter) |

## Single and double precision: `float32=True`

Every declaration takes `float32=True`, for an operator meant to run in both
precisions (with the default float64 `precision`). It adds one relation:

| Relation | Checked property |
| --- | --- |
| `float32 consistency` | for a real float32 signal x (amplitudes 1, 1e-3, 1e3), the output on x agrees with the output on the same values cast exactly to float64, within the declared tolerance model at float32 ε (relative to the input norm for LTI filters, to the float64 output otherwise); the float32 output may be float64, not less precise than float32 |

It catches a float32 path that is not the float64 one: a dtype-dependent
branch, coefficients stored in half precision for float32 input, an input
rounded to float16, a float16 output. A fault common to both precisions
(rounded resampler taps, say) leaves the two outputs consistent: that is
what a calibration and `dsp-props calibrate --compare` are for (see
[Choosing a tolerance](tolerances.md#precision-regressions-between-two-versions)).

## Comparison with a reference: `dp.equivalent`, `reference=`

The relations above check the *structure* of an operator. A wrong operator of
the right class (a filter with wrong coefficients that is still LTI and
causal, a resampler with another default filter, a transform whose inverse
undoes the same fault) satisfies all of them; see [the blind
spots](blind-spots.md#a-wrong-operator-of-the-right-class). The one relation
that sees it compares values with a reference:

| Relation | Checked property |
| --- | --- |
| `equivalence` | for a drawn input x, ‖f(x) − ref(x)‖₂ is within the tolerance model, relative to ‖x‖ for filters and resamplers (as in their other relations) and to ‖ref(x)‖ otherwise. Each side gets its own copy of x. A shape mismatch, a non-finite output or an output less precise than the declared precision fails |

The reference is a function `x -> expected output`: an earlier or simpler
implementation, a computation in extended precision, or a closed form. It may
return an array of any floating dtype (`long double` included) or a
`DoubleDouble` pair. Every declaration takes it as `reference=`, and
`dp.equivalent` adds it to a declaration, above or below the other decorator:

```python
import numpy as np
from scipy import signal
import dsp_props as dp
from dsp_props.core.tolerance import FFTTolerance

b, a = signal.butter(4, 0.2)

@dp.equivalent(lambda x: signal.sosfilt(signal.tf2sos(b, a), x))
@dp.lti_filter(transfer=(b, a))
def my_filter(x):
    ...

@dp.equivalent()                      # the declaration's extended reference
@dp.transform(inverse=np.fft.ifft)
def my_fft(x):
    ...

@dp.equivalent(old_version, tolerance=FFTTolerance(c=100))   # alone: no other relation
def new_version(x):
    ...
```

- `dp.equivalent()` with no argument, above a declaration, takes the
  reference `dp.calibrate` would use: `extended_dft` for a `dft` or `rdft`
  transform, `longdouble_lfilter(b, a)` for a filter with `transfer=`.
- `tolerance=` replaces the declaration's tolerance for this relation only.
  By default the relation uses the declaration's tolerance, or its
  calibration when a [tolerance file](tolerances.md) holds one. With a
  float64 reference, the error is that of both implementations; with an
  extended one, the operator's only.
- Alone, `dp.equivalent(ref)` declares an operator of no other kind, checked
  against the reference only (on real inputs, complex ones with
  `complex_input=True`), with `FFTTolerance()` by default. It takes `max_n`,
  `min_n`, `precision` and `float32` like any declaration; above another
  declaration, these come from that declaration. Its error is relative to
  ‖ref(x)‖, or to ‖x‖ with `relative_to_input=True`, as for filters: the
  choice for an operator that may attenuate its input (a filter in the
  frequency domain, `resample` with a `window`), whose rounding errors scale
  with the input and not with an output that can be much smaller.
- In a family, the factory gives the reference to each member
  (`dp.lti_filter(reference=...)`): the counterexample is then the
  parameters and the input, both shrunk.
- A block processor is compared in one `process` call; block invariance
  covers the rest.

What the comparison is worth depends on the reference. A reference written
from a closed form or from the documentation checks that the operator
computes what is documented. The previous release of the same code checks a
refactoring, and catches every change of value, intended or not. Where the
documentation does not define the output (the default filter of
`resample_poly` is not given), only another implementation can serve. The
measurements on SciPy are in [automatic mutation](automutation.md#with-a-reference)
and [rediscovery](rediscovery.md#with-a-reference).

## Multichannel inputs and `axis`: `axis=`, `axis_arg=`

Every other relation draws 1-D signals. An operator that takes n-D arrays
declares the axis it works along when called without one, and, if it has
one, the name of its axis keyword. Every declaration takes both:

```python
from scipy import signal
import dsp_props as dp

@dp.lti_filter(transfer=(b, a), axis=-1, axis_arg="axis")
def lfilter(x, axis=-1):
    return signal.lfilter(b, a, x, axis=axis)

@dp.resampler(2, 3, axis=0, axis_arg="axis")   # resample_poly works along axis 0 by default
def resample_poly(x, axis=0):
    return signal.resample_poly(x, 2, 3, axis=axis)
```

| Relation | Checked property |
| --- | --- |
| `channels` | for a 2-D or 3-D array X with the time axis at the declared `axis` (1 to 3 channels per dimension, an independent signal of any kind and amplitude per channel, C-contiguous or a strided view), the output keeps the channel dimensions and each of its channels equals the output of that channel alone (1-D call) |
| `axis` | for X with 1 to 3 dimensions and any valid k (negative ones included), `f(X, axis=k)` equals `f` applied along the default axis to X with axis k moved there, with the result moved back; on a 1-D input, `f(x, axis=0)` and `f(x, axis=-1)` both equal `f(x)` |

Channels are compared one by one, each with the declaration's tolerance
relative to its own norm (input norm for filters and resamplers, output norm
otherwise), so a channel of amplitude 1e-100 next to one of 1e100 is judged on
its own scale. Transforms are compared on their raw output (`N // 2 + 1` bins
for `kind="rdft"`).

When the declared function wraps a library function, pass the axis on only
when it is given (`lambda x, **kw: signal.decimate(x, q, **kw)`): a wrapper
with its own default (`lambda x, axis=-1: signal.decimate(x, q, axis=axis)`)
checks the wrapper's default, not the library's, and a wrong default in the
library goes unseen ([automatic mutation](automutation.md#multichannel-inputs-and-axis)
measures the difference).

They catch a wrong default axis (invisible on 1-D signals, where axis 0 is the
last axis), an ignored or mishandled `axis` argument (negative values, axis
moved but not moved back), channels mixed, swapped or leaking into each other,
and a dimension of size 1 squeezed away.

**Block processors.** `dp.streaming(axis=...)` and
`dp.stateful(func, init_state, axis=...)` declare n-D blocks cut along
`axis`. The class or factory is then called with the shape of the channels
(the block shape without the time axis, `()` for 1-D blocks), and
`init_state` must be a function of it, so that the state has one slot per
channel:

```python
order = max(len(a), len(b)) - 1
lfilter_stream = dp.stateful(lambda block, zi: signal.lfilter(b, a, block, zi=zi),
                             lambda channels: np.zeros(channels + (order,)), axis=-1)
```

For a block processor, `channels` feeds X in blocks along the axis (splits
drawn as for `block invariance`) to a processor built for these channels, and
compares each channel with one call on that channel alone: a state of the
wrong shape, or shared by all channels, shows there. `axis_arg` is not
supported for block processors.

The measurements on SciPy's `axis` handling are in
[automatic mutation](automutation.md#multichannel-inputs-and-axis).

## Operator families: `dp.family`

A declaration fixes its parameters (coefficients, rates, default arguments),
so the relations vary only the input signal. `dp.family` draws the
parameters too: the decorated factory takes the parameters and returns a
declared operator, and every relation of the members is checked on
parameters and signals drawn together.

```python
from scipy import signal
import dsp_props as dp

@dp.family(dp.generators.iir_coefficients(max_order=6))
def lfilter(b, a):
    return dp.lti_filter(transfer=(b, a))(lambda x: signal.lfilter(b, a, x))

@dp.family(dp.generators.rate_pairs(max_rate=8))
def resample(up, down):
    return dp.resampler(up, down)(lambda x: signal.resample_poly(x, up, down))
```

The parameter strategies shrink towards the degenerate cases:

| Strategy | Draws |
| --- | --- |
| `iir_coefficients(max_order=6)` | stable `(b, a)`: denominators of order 0 to `max_order` (real poles and conjugate pairs of radius 0 to 0.99), numerators of 1 to `max_order + 2` coefficients (shorter than, as long as or longer than the denominator, with real or complex zeros), `a[0]` not always 1 |
| `iir_coefficients(..., complex_coefficients=True)` | filters with complex coefficients: each pole real, complex alone or in a conjugate pair, complex taps, `a[0]` possibly imaginary; real poles with complex zeros, complex poles with real zeros; real filters too, towards which failures shrink |
| `iir_coefficients(..., output="zpk")` | `(z, p, k)` as `dlti` or `zpk2tf` take them, the zeros drawn as roots too (0 to `max_order + 1`, inside, on and outside the unit circle): real or conjugate pairs, alone too with `complex_coefficients=True` |
| `fir_taps(max_taps=16, complex_coefficients=False)` | 1 to `max_taps` coefficients, not all zero; complex ones with `complex_coefficients=True` (imaginary parts shrink to 0) |
| `rate_pairs(max_rate=8)` | coprime `(up, down)`, `(1, 1)` included |
| `windows(parametric=True)` | window specifications for `scipy.signal.get_window` (the `window` option of `resample`, `resample_poly`, `firwin`, `stft`...): `"boxcar"` first, 13 other names, then `("kaiser", beta)`, `("tukey", alpha)`, `("gaussian", std)` |
| `extension_modes(linear_only=False)` | how a signal is extended beyond its ends (`padtype`, `mode`): `"constant"` (zeros) first, the linear modes of `upfirdn` (`edge`, `reflect`, `symmetric`, `wrap`, `line`, `smooth`, `antireflect`, `antisymmetric`), then the statistics of `numpy.pad` (`mean`, `median`, `minimum`, `maximum`), of which only `mean` keeps the operator linear |

Any Hypothesis strategy works (`st.tuples(fir_taps(), rate_pairs(), st.booleans())`
to draw whether default arguments are used, say); a tuple is unpacked into
positional arguments, a dictionary into keyword arguments. A relation is
kept if it applies to some member (alias rejection to a decimating pair) and
skips the draws where it does not. The counterexample is
`(parameters, input)`, both shrunk: a filter that forgets to divide by
`a[0]` when it has no poles is reported with `b = [1]`, `a = [2]`.
Each member keeps its own tolerance (`IIRTolerance(b, a)` for a filter
declared with `transfer=`); tolerance files do not apply to families.

A declaration that calls a function with its default options checks those
defaults only: a fault in the code of another option is never executed. A
family can draw the options too, and give each one the relation its
documentation implies:

```python
from hypothesis import strategies as st
from dsp_props.generators import extension_modes, rate_pairs, windows

@dp.family(st.tuples(rate_pairs(8), windows(), extension_modes(linear_only=True)))
def resample_poly(rates, window, padtype):
    up, down = rates
    # zero padding only is periodically time-invariant; other paddings change the ends
    return dp.resampler(up, down, dc_gain=None, stopband=None, zero_padded=padtype == "constant",
                        min_n=2)(
        lambda x: signal.resample_poly(x, up, down, window=window, padtype=padtype))
```

(`min_n=2`: SciPy 1.18.1 crashes on a one-sample signal with `padtype="reflect"`,
and gives NaN with `"line"`; the measure below found both.)

On SciPy, the families of `benchmarks/automutation/dsp_tests_options/`
reach the code of the options that the default declarations never execute;
the measure is in [automatic mutation](automutation.md#drawn-options).

## Generated signals

Every relation draws its signals from
[`dsp_props.generators`](api/generators.md):

| Family | Aimed at |
| --- | --- |
| impulse | indexing and edge errors |
| constant | DC gain, normalisation |
| off-grid sinusoid (any frequency in [0, 0.5]) | leakage, twiddle errors |
| near-Nyquist sinusoid ([0.45, 0.5]) | aliasing, sign alternation |
| two tones less than one bin apart | resolution, accumulated rounding |
| sparse (up to four impulses) | superposition |
| white noise | generic coverage |
| complex exponential (any frequency in [-0.5, 0.5]), x + iy from two real signals, complex noise | code that drops or mixes up the imaginary part; transforms (unless declared `real_input_only`), filters with `complex_input` (the default for complex coefficients) |

Amplitudes are drawn from {1, 1e-3, 1e3, 1e-100, 1e100}, to reach underflow
and overflow paths ({1, 1e-3, 1e3} for an operator declared with
`precision=np.float32`). Lengths mix uniform values up to `max_n` with
1, 2, 3, 5, 7, 8, 15, 16, 17, 31, 32, 33, 97, 127, 128, 129, 255, 256 and 257;
in runs of 200 examples with `max_n = 512`, about 15 % of the lengths drawn are
in that list. Beyond 512 (the long inputs of the `nightly` profile, or a larger
`max_n`), 1023, 1024, 1025, 4095, 4096, 4097, 8191, 16383, 16384, 16385, 32767,
32768, 32769, 65521, 65535 and 65536 join them, and white noise longer than
512 samples comes from a drawn seed.
The families are ordered so that shrinking converges to short impulses of unit
amplitude, which is why counterexamples are usually one to three samples long.

## Anatomy of a relation

Each relation is a subclass of [`Relation`](api/relations.md) with a `name`, an
`applies(spec)` precondition on the declaration, an `inputs(spec)` Hypothesis
strategy and a `check(spec, inputs)` method that raises `AssertionError` (or
`ToleranceError`, through `dsp_props.core.assert_close`) when the relation is
violated. A declaration object selects its relations from the lists
`TRANSFORM_RELATIONS`, `LTI_RELATIONS`, `MULTIRATE_RELATIONS` and
`STREAMING_RELATIONS` of `dsp_props.relations`, and the value passed to
`check` is what a report prints as the minimal input.
