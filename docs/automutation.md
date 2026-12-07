# Automatic mutation of SciPy code

Can generated faults in real DSP code be caught by the relations, and how do they compare with
the tests the project already has? Our own mutation suites cannot answer this, because we wrote
their faults. Here the faults come from a mutation tool, the code comes from SciPy, and the
comparison is SciPy's own tests.

**Result.** We checked <!-- r:automutation.mutants -->701<!-- /r --> mutants of four `scipy.signal`
functions:

| Suite | Mutants killed | Share |
| --- | --- | --- |
| SciPy's tests | <!-- r:automutation.upstream -->550<!-- /r --> | <!-- r:automutation.upstream_rate -->78 %<!-- /r --> |
| dsp-props | <!-- r:automutation.dsp_default -->398<!-- /r --> | <!-- r:automutation.dsp_default_rate -->57 %<!-- /r --> |
| either | <!-- r:automutation.union -->575<!-- /r --> | <!-- r:automutation.union_rate -->82 %<!-- /r --> |

SciPy's tests are stronger overall, and the two sets are complementary rather than nested:

- <!-- r:automutation.upstream_only -->177<!-- /r --> mutants are killed by SciPy's tests only.
  <!-- r:automutation.upstream_only_not_reached -->113<!-- /r --> of them sit on lines that the
  declarations never execute: argument checks, `axis` and n-D handling, and options that the
  declarations do not draw (`window`, `padtype`, `domain`, `t`).
- <!-- r:automutation.dsp_only -->25<!-- /r --> mutants are killed by dsp-props only.
  <!-- r:automutation.hilbert_dsp_only -->23<!-- /r --> of them are in `hilbert`'s branch for an
  odd number of points.
- <!-- r:automutation.neither -->126<!-- /r --> mutants survive both. Some are equivalent mutants;
  their number was not estimated.

Some SciPy defects come from code that no test executes. A property-based declaration reaches the
code its declaration covers, and no more: its strength is on the paths it draws.

**Rerun (idea 1.6).** After ideas 1.1 to 1.5, `python benchmarks/automutation/rerun.py` checked the
<!-- r:automutation.rerun.mutants -->701<!-- /r --> stored mutants again with the declarations of
`dsp_tests/`, unchanged, on the current library (the outcome of SciPy's tests does not depend on
dsp-props and is kept). <!-- r:automutation.rerun.changed -->0<!-- /r --> outcomes changed: the
new relations and generators reach a mutant only through a declaration that asks for them, which
the later sections measure apart ([reference](#with-a-reference), [`axis`](#multichannel-inputs-and-axis),
[options](#drawn-options)). Results in `benchmarks/automutation/rerun.json`.

## Protocol

- **Target.** `benchmarks/automutation/extract.py` copies `resample`, `resample_poly`, `decimate`
  and `hilbert` verbatim from SciPy 1.18.1 into `target/scipy_subset.py`, with the BSD notice. A
  pytest plugin (`target/scipy_patch.py`) points `scipy.signal` at the copy, so that SciPy's tests
  and the declarations both call the mutated code. A call to `upfirdn` or `firwin` still goes to
  the installed SciPy.
- **Mutants.** `cosmic-ray` 8.9 generates the mutants (`cosmic-ray.toml`). Its operator filter
  keeps arithmetic, comparison, boolean, number and unary replacements. It drops bitwise, shift,
  power and modulo replacements, and drops the operators that insert or rename variables at
  random. Of 1181 generated mutants, 702 are kept, and one of those, outside the four functions, is
  left out of the counts.
- **Suites.** Each mutant is applied in a private copy of the target and checked three ways:
  - `upstream`: the `TestResample`, `TestDecimate` and `TestHilbert` classes of
    `scipy/signal/tests/test_signaltools.py`, 254 tests, median 2.7 s per mutant.
  - `dsp_fast`: the declarations of `dsp_tests/test_declarations.py` through the pytest plugin,
    30 inputs per relation, derandomized, median 6 s.
  - `dsp_default`: the same declarations with 200 inputs, run only on the mutants that `dsp_fast`
    did not kill. Going from 30 to 200 inputs killed one more mutant
    (<!-- r:automutation.dsp_fast -->397<!-- /r --> → <!-- r:automutation.dsp_default -->398<!-- /r -->).
  - A failing run, an import error or a timeout kills the mutant, as in cosmic-ray.
- **Declarations.** They were written from the documentation, before the run, with one family per
  function:
  - `resample`: upsampling by 2, 3 or 4, inverted by downsampling.
  - `resample_poly`: a rational resampler over drawn rates.
  - `decimate`: q from 2 to 8, IIR and FIR, `zero_phase=False`, with the IIR filter's documented
    tolerance.
  - `hilbert`: an analytic signal whose real part is the input.

  The declarations were not changed after the run. They exercise
  <!-- r:automutation.lines_dsp -->132<!-- /r --> lines of the copy, against
  <!-- r:automutation.lines_upstream -->185<!-- /r --> for SciPy's tests
  (`lines_reached.py`, `coverage` on the unmutated copy).

Run it with `python benchmarks/automutation/run.py` (about 2 hours with 3 workers; `--limit N` for
a quick check; a rerun resumes from `partial.jsonl`). Then run `lines_reached.py` and `analyse.py`.
The run needs SciPy 1.18.1 and cosmic-ray 8.9. Results go to `results.json`, one row per mutant
with its diff, and to `summary.json`.

## What each side misses

**SciPy's tests only.** Of the 177 mutants that only SciPy's tests kill,
<!-- r:automutation.upstream_only_not_reached -->113<!-- /r --> are on lines the declarations never
reach. The other <!-- r:automutation.upstream_only_reached -->64<!-- /r --> are reached but not seen.
Most of those change a value that SciPy's tests compare with a reference, and that no relation
constrains:

- the length of the default `resample_poly` filter (`10 * max_rate` becomes `10 + max_rate`, or
  `2 * half_len + 1` becomes `2 * half_len + 2`);
- the padding constant (`cval` 0 becomes 1).

These operators are still a resampler of the right rate, so this is the blind spot of
[What the relations don't see](blind-spots.md): a wrong operator of the right class. A few others
mutate an argument check that the generators never trigger, for example
`up < 1 or down < 1` becoming `and`.

**dsp-props only.** The upstream `TestHilbert` tests compare values on even lengths (1, 6, 8, 20,
512), and use odd lengths only in an n-D test along other axes. Mutants that break the odd-length
branch of `hilbert` therefore survive them, for instance factor 2 becoming
3 or 1, or a slice bound moved by one. The relation "real part = input", over lengths drawn with
primes and 2^k ± 1, kills
<!-- r:automutation.hilbert_dsp_only -->23<!-- /r --> of these. On `hilbert`, dsp-props kills
<!-- r:automutation.hilbert_dsp_rate -->83 %<!-- /r --> of the mutants and SciPy's tests kill
<!-- r:automutation.hilbert_upstream_rate -->65 %<!-- /r -->. The other two are `decimate`
filter-design constants (order `2 * half_len` becoming `3 * half_len`, ripple 0.05 dB becoming
1.05 dB), which the filter's declared tolerance catches.

**Neither.** Some of these mutants are equivalent on the inputs that matter: a default `axis` of
0 or -1 on a 1-D signal, or `copy=False` on an array that is not modified. Others are real faults
that both sides miss. One example: the cutoff of `decimate`'s Chebyshev filter moved from 0.8/q to
1.8/q. The declaration did not ask for alias rejection (`stopband=None`), and SciPy's tests did not
catch it either.

## With a reference

The equivalence relation (`dp.equivalent`, [catalogue](relations.md#comparison-with-a-reference-dpequivalent-reference))
compares an operator's values with a reference. `benchmarks/automutation/equivalent.py` runs it on
the <!-- r:equivalent.dsp_survivors -->303<!-- /r --> mutants that the declarations above did not
kill, with the same declarations, the same inputs (30 then 200, derandomized) and two references:

- **documented**: the output as the documentation defines it (`dsp_tests_reference/documented`):
  Fourier interpolation for `resample`, the documented filter then every q-th sample for `decimate`,
  F⁻¹(F(x) 2U) for `hilbert`. `resample_poly` has none: its documentation names the window of the
  default filter but not its length, so it does not define the output.
- **released**: the unmutated SciPy 1.18.1 (`dsp_tests_reference/released`), the case of a
  refactoring checked against the previous release. A mutant that survives it computes the same
  values as the release on every drawn input.

Both sets of references were written after the run above, with its survivors known. The unmutated
copy passes both (checked by the script before the run, and with 2000 inputs twice by hand).

| Mutants that the declarations let through | Count | documented | released |
| --- | --- | --- | --- |
| killed by SciPy's tests, on lines the declarations reach | <!-- r:equivalent.reached_not_seen -->64<!-- /r --> | <!-- r:equivalent.reached_not_seen.documented -->3<!-- /r --> | <!-- r:equivalent.reached_not_seen.released -->17<!-- /r --> |
| killed by SciPy's tests, on lines they never reach | <!-- r:equivalent.upstream_only_not_reached -->113<!-- /r --> | <!-- r:equivalent.upstream_only_not_reached.documented -->0<!-- /r --> | <!-- r:equivalent.upstream_only_not_reached.released -->0<!-- /r --> |
| killed by neither | <!-- r:equivalent.neither -->126<!-- /r --> | <!-- r:equivalent.neither.documented -->13<!-- /r --> | <!-- r:equivalent.neither.released -->17<!-- /r --> |
| all | <!-- r:equivalent.dsp_survivors -->303<!-- /r --> | <!-- r:equivalent.dsp_survivors.documented -->16<!-- /r --> | <!-- r:equivalent.dsp_survivors.released -->34<!-- /r --> |

With the release as reference, dsp-props kills <!-- r:equivalent.dsp_released -->432<!-- /r -->
mutants (<!-- r:equivalent.dsp_released_rate -->62 %<!-- /r -->, against
<!-- r:automutation.dsp_default_rate -->57 %<!-- /r --> without), and dsp-props and SciPy's tests
together <!-- r:equivalent.union_released -->592<!-- /r -->
(<!-- r:equivalent.union_released_rate -->84 %<!-- /r -->, against
<!-- r:automutation.union_rate -->82 %<!-- /r -->). With the documented references:
<!-- r:equivalent.dsp_documented_rate -->59 %<!-- /r --> and
<!-- r:equivalent.union_documented_rate -->84 %<!-- /r -->.

**What falls.** Every mutant the release kills is a change of filter: the length of the default
filter of `resample_poly` (`10 * max_rate` becoming `10 + max_rate`, `2 * half_len + 1` becoming
`2 * half_len + 2`) and the delay that follows from it (`n_pre_pad`, `n_pre_remove`), its Kaiser
β (5 becoming 4 or 6), and the order, length and cutoff of `decimate`'s filters, including the
Chebyshev cutoff moved from 0.8/q to 1.8/q that both suites missed. On `decimate`, the documented
reference kills exactly the mutants the release kills (all <!-- r:equivalent.dsp_survivors.documented -->16<!-- /r --> of its kills are there);
the gap between the two references is `resample_poly`, which has no documented reference.

**What still survives, even against the release.** <!-- r:equivalent.reached_not_seen.released_survivors -->47<!-- /r -->
of the 64 mutants SciPy's tests kill on reached lines compute the same values as the release on
every drawn input. They are of three kinds, none of them a fault of value on a 1-D signal:

- `axis` handling: a default `axis` of `-0` or `not 1` instead of `-1`, `moveaxis` with the same
  change, `x.shape[-0]`: on a 1-D input, axis 0 is the last axis;
- argument checks the generators never trigger (`up < 1 and down < 1` for `or`, `up < int(up)`);
- branches on options the declarations do not draw: `padtype` and `cval` (the padding constant
  0 becoming 1 is used only with `padtype='mean'`, `'median'`, `'minimum'` or `'maximum'`), `domain`, `ftype` compared as strings
  (`ftype <= 'fir'` is still true for `'fir'` and false for `'iir'`), and the handling of the
  Nyquist bin when `num <= n_x`, which the declaration never takes since it only upsamples.

These are the cases of ideas 1.2 (`axis` and n-D inputs) and 1.3 (drawn options): a reference
sees only the paths the declarations draw. On the
<!-- r:equivalent.upstream_only_not_reached -->113<!-- /r --> mutants on lines the declarations
never execute, no reference can help, and none falls.

## Multichannel inputs and `axis`

The relations `channels` and `axis` ([catalogue](relations.md#multichannel-inputs-and-axis-axis-axis_arg))
draw n-D inputs, which no other relation does. `benchmarks/automutation/multichannel.py` runs them on
the <!-- r:equivalent.dsp_survivors -->303<!-- /r --> mutants that the 1-D declarations did not kill,
with the declarations of `dsp_tests/` plus the default axis that the documentation gives (0 for
`resample` and `resample_poly`, -1 for `decimate` and `hilbert`) and `axis_arg="axis"`
(`dsp_tests_nd/`), the same inputs (30 then 200, derandomized), and no reference. These declarations
were written after the run above, with the list of unreached lines known, so their kills are
reported here and not in the scores at the top.

| Mutants that the 1-D declarations let through | Count | killed by `channels` and `axis` | with the release as reference too |
| --- | --- | --- | --- |
| killed by SciPy's tests, on lines the declarations reach | <!-- r:equivalent.reached_not_seen -->64<!-- /r --> | <!-- r:multichannel.reached_not_seen -->14<!-- /r --> | <!-- r:multichannel.reached_not_seen.with_released -->31<!-- /r --> |
| killed by SciPy's tests, on lines they never reach | <!-- r:equivalent.upstream_only_not_reached -->113<!-- /r --> | <!-- r:multichannel.upstream_only_not_reached -->8<!-- /r --> | <!-- r:multichannel.upstream_only_not_reached.with_released -->8<!-- /r --> |
| killed by neither | <!-- r:equivalent.neither -->126<!-- /r --> | <!-- r:multichannel.neither -->17<!-- /r --> | <!-- r:multichannel.neither.with_released -->34<!-- /r --> |
| all | <!-- r:equivalent.dsp_survivors -->303<!-- /r --> | <!-- r:multichannel.dsp_survivors -->39<!-- /r --> | <!-- r:multichannel.dsp_survivors.with_released -->73<!-- /r --> |

dsp-props then kills <!-- r:multichannel.dsp -->437<!-- /r --> mutants
(<!-- r:multichannel.dsp_rate -->62 %<!-- /r -->, against
<!-- r:automutation.dsp_default_rate -->57 %<!-- /r --> with 1-D declarations only), and
<!-- r:multichannel.dsp_released -->471<!-- /r --> (<!-- r:multichannel.dsp_released_rate -->67 %<!-- /r -->)
with the release as reference too. With SciPy's tests: <!-- r:multichannel.union_rate -->84 %<!-- /r -->,
and <!-- r:multichannel.union_released_rate -->87 %<!-- /r --> with the reference.

**What falls.**

- The `moveaxis` and `ndim` branches of `resample` and `hilbert` (axis moved to the wrong place,
  or not moved back, `x.shape[-0]` for `x.shape[-1]`): the 8 unreached mutants killed are all
  there, on the two lines of `resample` that only an n-D input executes.
- A wrong default axis, in all four functions (`axis=-0` or `not 1` for `-1`, `axis=-1` for `0`).
  On a 1-D signal, axis 0 is the last axis, so these were invisible; SciPy's tests kill those of
  `decimate` and `hilbert` and miss those of `resample` and `resample_poly`, which the `channels`
  relation kills (they are in the "neither" row).

**Declaration revision.** The first version of `dsp_tests_nd/` wrapped each function with its own
default (`lambda x, axis=-1: decimate(x, q, axis=axis)`), so a call without `axis` tested the
wrapper's default, not SciPy's. It killed <!-- r:multichannel.v1.dsp_survivors -->32<!-- /r -->
mutants (`multichannel_v1.json`). Passing the axis on only when given (`**kw`) kills the
<!-- r:multichannel.default_axis -->7<!-- /r --> mutants of the default axes too, and nothing else
changed. The catalogue now warns about this wrapper.

**What still does not fall.** The n-D declarations execute
<!-- r:multichannel.lines_nd -->134<!-- /r --> lines of the copy, against
<!-- r:automutation.lines_dsp -->132<!-- /r --> for the 1-D ones: the `axis` and n-D code of these
functions is short, and most of it is shared with the 1-D path. Of the
<!-- r:equivalent.upstream_only_not_reached -->113<!-- /r --> mutants on lines the 1-D declarations
never reach, only 8 were on n-D lines. The other 105 are on options and argument checks:

- `resample`: the spectral `window` (37) and the time vector `t` (22);
- `resample_poly`: a custom `window`, `padtype` and `cval` (31);
- `decimate`: a `dlti` filter, float16 inputs and the choice of `sos` (15).

That is idea 1.3 (drawing the options), not idea 1.2: [below](#drawn-options). The "reached but not seen" mutants of
`resample_poly` that still survive are of the same kind (`padtype`, argument checks), and the
release as reference does not kill them either.

## Drawn options

The declarations above call each function with its default options. The families of
`dsp_tests_options/` ([catalogue](relations.md#operator-families-dpfamily)) draw the options too,
with `dp.generators.windows` and `extension_modes`, and give each option the relation that its
documentation implies:

- `resample`, `window` and `domain`: `X = W * fft(x)`, computed by the two-sided FFT for complex
  inputs and the one-sided one for real inputs, so a real input gives the real part of the same
  input taken as complex, and an FFT passed with `domain='freq'` gives the output of its signal
  (windows by name, callable and array); `t`: the samples do not change and the timestamps are the
  documented `t[0] + T * n_x / num * np.arange(num)`; any ratio `num / n_x`, downsampling included;
- `resample_poly`, a custom FIR filter, any window and the linear `padtype`s: a linear resampler,
  periodically time-invariant with zero padding only (`zero_padded=False` otherwise); a centred
  unit impulse as filter with `up = 1` keeps every `down`-th sample; `cval` adds the response to a
  zero signal padded with `cval`; with `mean`, `median`, `minimum` and `maximum`, adding a constant
  to the signal adds it to the output; an integer input gives the output of the same values as
  floats;
- `decimate`: a `dlti` filter then every q-th sample (`lfilter(b, a, x)[::q]`), `zero_phase=True`
  as a linear resampler that keeps the output length, integer and float16 inputs as the same
  values in float64; the default axes are declared, as in `dsp_tests_nd/`.

`benchmarks/automutation/options.py` runs them on the
<!-- r:equivalent.dsp_survivors -->303<!-- /r --> mutants that the default declarations did not
kill, each mutant against the families that call its function (`decimate` calls `resample_poly`),
with the same inputs (30 then 200, derandomized) and no reference. **These families were written
after the runs above, with the list of the surviving mutants and of their lines known**: their kills
are reported here and not in the scores at the top. The unmutated copy passes them with 200 inputs
derandomized and with 2000 random inputs, three times.

| Mutants that the default declarations let through | Count | killed by the drawn options | with `channels` and `axis` | and the release as reference |
| --- | --- | --- | --- | --- |
| killed by SciPy's tests, on lines the declarations reach | <!-- r:equivalent.reached_not_seen -->64<!-- /r --> | <!-- r:options.reached_not_seen -->45<!-- /r --> | <!-- r:options.reached_not_seen.with_nd -->55<!-- /r --> | <!-- r:options.reached_not_seen.with_nd_released -->59<!-- /r --> |
| killed by SciPy's tests, on lines they never reach | <!-- r:equivalent.upstream_only_not_reached -->113<!-- /r --> | <!-- r:options.upstream_only_not_reached -->100<!-- /r --> | <!-- r:options.upstream_only_not_reached.with_nd -->100<!-- /r --> | <!-- r:options.upstream_only_not_reached.with_nd_released -->100<!-- /r --> |
| killed by neither | <!-- r:equivalent.neither -->126<!-- /r --> | <!-- r:options.neither -->32<!-- /r --> | <!-- r:options.neither.with_nd -->33<!-- /r --> | <!-- r:options.neither.with_nd_released -->50<!-- /r --> |
| all | <!-- r:equivalent.dsp_survivors -->303<!-- /r --> | <!-- r:options.dsp_survivors -->177<!-- /r --> | <!-- r:options.dsp_survivors.with_nd -->188<!-- /r --> | <!-- r:options.dsp_survivors.with_nd_released -->209<!-- /r --> |

dsp-props then kills <!-- r:options.dsp -->575<!-- /r --> mutants
(<!-- r:options.dsp_rate -->82 %<!-- /r -->, against
<!-- r:automutation.dsp_default_rate -->57 %<!-- /r --> with the default options only),
<!-- r:options.dsp_nd_rate -->84 %<!-- /r --> with the n-D declarations and
<!-- r:options.dsp_nd_released_rate -->87 %<!-- /r --> with the release as reference too. With
SciPy's tests: <!-- r:options.union_rate -->87 %<!-- /r -->, and
<!-- r:options.union_nd_released_rate -->89 %<!-- /r --> with everything. The families and the
default declarations together execute <!-- r:options.lines -->177<!-- /r --> lines of the copy,
against <!-- r:automutation.lines_dsp -->132<!-- /r --> for the default ones.

**What falls.** On the lines the default declarations never reach,
<!-- r:options.upstream_only_not_reached.resample -->61<!-- /r --> of the
<!-- r:options.upstream_only_not_reached.resample.mutants -->67<!-- /r --> mutants of `resample`
(the window, its folding for the one-sided FFT, `t`), all
<!-- r:options.upstream_only_not_reached.decimate -->15<!-- /r --> of `decimate` (`dlti` filters, FIR
or IIR, real or complex poles, float16 and integer inputs) and
<!-- r:options.upstream_only_not_reached.resample_poly -->24<!-- /r --> of the
<!-- r:options.upstream_only_not_reached.resample_poly.mutants -->31<!-- /r --> of `resample_poly`
(custom filters, the background of `mean` and the others, integer inputs). On reached lines, the
mutants that only the drawn options execute: the Nyquist bin of `resample` when it downsamples, the
`cval` default used by the statistics, `zero_phase=True`. And
<!-- r:options.neither -->32<!-- /r --> mutants that SciPy's tests miss too, mostly in the window
code of `resample` and in `resample_poly`'s padding.

**What still survives.** On the unreached lines,
<!-- r:options.upstream_only_not_reached.survivors -->13<!-- /r -->: 8 change the message of an
error that a correct call never raises (`"..." / ...` makes a `TypeError` of the `ValueError`), 3
give the same `half_len` for a custom filter of odd length (`(size - 0) // 2` for
`(size - 1) // 2`; the documentation centres the output on the filter without saying where the
centre of an even one is), and 2 compare the shape of a window in a way that a window of the
right shape passes (`is`, `<`). One mutant of `resample_poly` (`n_post_pad += 0`) loops forever
and counts as killed (timeout). On reached lines, <!-- r:options.reached_not_seen.survivors -->19<!-- /r -->,
argument checks (`up < int(up)`, `up < 1 and down < 1`), the length of the default filters
(`10 + max_rate`, `firwin(n + 2, ...)`, which only a reference sees), the batch shape of
`resample`'s two-sided path (`X.shape[:-2]`, which only n-D complex inputs see) and the 6 of
`hilbert`, whose only options are `N` and `axis`. A mutant of
the default axis of `resample_poly` crashes the interpreter (SIGFPE, below) and is counted as an
error, not a kill, as in `run.py`.

**Two faults of the released SciPy, found on the way.** The unmutated copy did not pass the first
version of the families:

- `upfirdn`, and so `resample_poly`, kills the interpreter with a floating-point exception on a
  one-sample signal with `mode="reflect"` or `"antireflect"` and a filter of two taps or more
  (`scipy.signal.upfirdn([1., 1.], [1.], mode="reflect")`): a modulo by `2 * (len_x - 1)` in
  `_upfirdn_apply.pyx`, still on `main`. `"line"` gives NaN there. The families draw at least two
  samples for these modes (`tests/test_options.py` checks that the crash is still there).
- `decimate` with a strictly proper `dlti` filter (more poles than zeros) loses its delay with
  `zero_phase=False`: `decimate(x, 2, ftype=dlti([0, 1], [1, 0.5]), zero_phase=False)` gives
  `lfilter([1], [1, 0.5], x)[::2]`, while `dlsim` of the same object gives the delayed output. A
  `dlti` holds its coefficients in powers of z, and `decimate` hands them, of different lengths, to
  `lfilter` (complex poles) or `zpk2sos` (real poles, scipy/scipy#26417), which read powers of 1/z:
  both drop deg(den) − deg(num) samples of delay. `filtfilt` cancels it when `zero_phase=True`.
  The families draw numerators as long as the denominators, so no delay.

Smaller, and left as is: a named window of `resample` is `fftshift(get_window(window, n_x))`, which
for an odd `n_x` peaks half a bin off zero, so a real signal taken as complex gives a complex
output (the one-sided path returns its real part); and `decimate` filters float16 inputs in float64
except for `sosfiltfilt`'s extension of the signal, computed in float16 (about 5e-5 relative with
`zero_phase=True`).

## What this changes

- A declaration is only as strong as the paths it draws. Options, `axis` and argument checks are
  where SciPy's example-based tests are better. A family per option closes most of the gap (the
  [drawn options](#drawn-options), written after the fact): what remains is argument checks and
  values that only a reference fixes.
- Where both reach the code, the two kinds of tests find different faults. SciPy's tests check
  values; the relations check structure across lengths that example tests rarely pick. Running both
  kills <!-- r:automutation.union_rate -->82 %<!-- /r --> of the mutants, against
  <!-- r:automutation.upstream_rate -->78 %<!-- /r --> for SciPy's tests alone. The companion
  article's comparison on 166 generated faults found the same complementarity.
