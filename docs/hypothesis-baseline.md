# What dsp-props adds to Hypothesis alone

Anyone who knows Hypothesis asks: why not write the properties by hand? This page measures it. The
same faults are checked by dsp-props and by tests written with Hypothesis alone, at a comparable
effort.

**Result.** On faults of structure, each side kills what its inputs reach, and neither is ahead
in general. Drawing the documented options, Hypothesis alone kills
<!-- r:baseline.rate -->64 %<!-- /r --> of the SciPy mutants, against
<!-- r:automutation.dsp_default_rate -->57 %<!-- /r --> for the dsp-props declarations of that
campaign, which did not draw options. With the options those declarations use, Hypothesis alone
kills <!-- r:baseline.options_off.rate -->42 %<!-- /r -->: dsp-props is then ahead, mostly because
it draws complex inputs for a transform, which reach a branch of `resample` that real-valued
inputs never enter. On the hand-written mutants both kill
<!-- r:baseline.hand.killed -->31<!-- /r -->/<!-- r:baseline.hand.total -->31<!-- /r -->, and the
hand-written tests run faster.

On the 12 historical bugs of the rediscovery campaign, Hypothesis alone finds
<!-- r:baseline.rediscovery.found -->5<!-- /r -->, dsp-props <!-- r:baseline.rediscovery.dsp_found -->7<!-- /r -->,
and every one of the five.

What dsp-props clearly adds is precision. With its default tolerance it catches an FFT that loses
<!-- r:baseline.precision.fft_twiddles.dsp -->90 ε<!-- /r -->, where a fixed `rtol=1e-7` needs
<!-- r:baseline.precision.fft_twiddles -->5.2e6 ε<!-- /r -->, and it sees accuracy losses of a
resampler or a block processor that the fixed tolerance never sees. It also costs fewer lines and
checks what a declaration states about the frequency response (DC gain, ripple).

So the answer to "why not Hypothesis alone?" is not detection power on faults of structure. It is
the tolerance, and the knowledge of what to draw and check (complex inputs, empty blocks, the DC
gain a resampler promises), packed into one decorator, with shrunk counterexamples and pytest
tooling around it.

## Protocol

The protocol was written and committed before the baseline was run on any mutant (git history of
this file and of `benchmarks/hypothesis_baseline/`).

- **Writer and knowledge.** One test file per campaign, written from the docstrings of the functions
  under test, as a developer who knows Hypothesis and basic DSP would write it: generic properties
  (output shape, linearity, round trip), the formulas the docstring states (timestamps of
  `resample`, real part and zeroed negative frequencies of `hilbert`, output lengths), and time
  shifts for filters. The writer had not looked at the mutants, the survivors or the faults. The
  writer did know the dsp-props catalogue, so the baseline is if anything better informed than a
  newcomer's: its score is an upper estimate of what Hypothesis alone gives at this effort.
  *Correction, written after the run:* for the SciPy campaign, the writer had read the summary of
  `docs/automutation.md` before writing the tests. It names the kinds of code the dsp-props
  declarations missed (argument checks, `axis`, and the options `window`, `padtype`, `domain`,
  `t`), so the choice to draw documented options may owe something to it. The ablation with the
  options fixed (below) measures how much of the score comes from them.
- **Effort.** At most about 20 lines per function, in one file. The dsp-props declarations of the
  same campaign take 4 to 6 lines per function.
- **Inputs.** 1-D float64 arrays, `st.floats(-1, 1)`, lengths from `st.integers(1, 128)` (64 to
  128 where `filtfilt` needs a minimum length), a scalar in `[-10, 10]` for linearity. Documented
  arguments with a small enumerated domain are drawn with `st.sampled_from` or `st.booleans`
  (`window`, `padtype`, `ftype`, `zero_phase`, `N`), as Hypothesis users usually do. No `axis`, no
  n-D input, no `dlti`, no array-valued window.
- **Tolerance.** `numpy.testing.assert_allclose(rtol=1e-7, atol=1e-9)` everywhere: NumPy's default
  relative tolerance, plus an absolute floor for outputs near zero.
- **Settings.** 200 inputs per test (the dsp-props default profile), derandomized, no example
  database, no deadline. A mutant is killed by a failing run, an import error or a timeout (120 s),
  as in `benchmarks/automutation/run.py`.
- **Calibration before the run.** The file was run on the unmutated code, then 2000 random inputs
  per test three times (`BASELINE_PROFILE=check`). Every change made at this step is listed under
  the campaign. After it the file was frozen.

## SciPy mutants (701 mutants of `resample`, `resample_poly`, `decimate`, `hilbert`)

Tests: `benchmarks/hypothesis_baseline/automutation/test_baseline.py` (5 tests). Run with
`python benchmarks/hypothesis_baseline/automutation_run.py` (SciPy 1.18.1, about 10 minutes with
4 workers); results in `benchmarks/hypothesis_baseline/automutation.json`.

Calibration changes, before any mutant: the `t` argument of `resample` was built with one
timestamp for one-sample inputs, while the docstring asks for at least two (a mistake of the test,
fixed); a line that read "the first sample of the returned vector is the same as the first sample
of the input" as a statement about values was removed (it is about the time grid). No false alarm
in 3 × 2000 inputs per test afterwards.

**Results.**

| Suite | Lines of code | Mutants killed | Share |
| --- | --- | --- | --- |
| SciPy's tests (254 tests) | | <!-- r:automutation.upstream -->550<!-- /r --> | <!-- r:automutation.upstream_rate -->78 %<!-- /r --> |
| dsp-props, declarations of the campaign | <!-- r:baseline.dsp_lines -->23<!-- /r --> | <!-- r:automutation.dsp_default -->398<!-- /r --> | <!-- r:automutation.dsp_default_rate -->57 %<!-- /r --> |
| Hypothesis alone | <!-- r:baseline.lines -->65<!-- /r --> | <!-- r:baseline.killed -->450<!-- /r --> | <!-- r:baseline.rate -->64 %<!-- /r --> |
| Hypothesis alone, options fixed (ablation) | same file | <!-- r:baseline.options_off.killed -->293<!-- /r --> | <!-- r:baseline.options_off.rate -->42 %<!-- /r --> |

Lines of code exclude blank lines, comments and docstrings; the baseline's count includes the two
lines of the ablation switch. By function:

| Function | Mutants | dsp-props | Hypothesis alone | options fixed |
| --- | --- | --- | --- | --- |
| `resample` | <!-- r:baseline.resample.mutants -->281<!-- /r --> | <!-- r:baseline.resample.dsp -->157<!-- /r --> | <!-- r:baseline.resample -->203<!-- /r --> | <!-- r:baseline.options_off.resample -->66<!-- /r --> |
| `resample_poly` | <!-- r:baseline.resample_poly.mutants -->206<!-- /r --> | <!-- r:baseline.resample_poly.dsp -->93<!-- /r --> | <!-- r:baseline.resample_poly -->101<!-- /r --> | <!-- r:baseline.options_off.resample_poly -->85<!-- /r --> |
| `decimate` | <!-- r:baseline.decimate.mutants -->121<!-- /r --> | <!-- r:baseline.decimate.dsp -->71<!-- /r --> | <!-- r:baseline.decimate -->69<!-- /r --> | <!-- r:baseline.options_off.decimate -->65<!-- /r --> |
| `hilbert` | <!-- r:baseline.hilbert.mutants -->93<!-- /r --> | <!-- r:baseline.hilbert.dsp -->77<!-- /r --> | <!-- r:baseline.hilbert -->77<!-- /r --> | <!-- r:baseline.options_off.hilbert -->77<!-- /r --> |

- With the options fixed at the values of the dsp-props declarations (`window=None`, no `t` or
  `domain`; `padtype="constant"` and the default window; `zero_phase=False`; `N=None`), Hypothesis
  alone kills <!-- r:baseline.options_off.killed -->293<!-- /r -->. dsp-props then kills
  <!-- r:baseline.options_off.dsp_only -->110<!-- /r --> mutants that it misses, and the reverse is
  <!-- r:baseline.options_off.hypothesis_only -->5<!-- /r -->. Most of the 110 are in the
  two-sided FFT branch of `resample`, taken for complex input: the dsp-props declaration of a
  transform draws complex signals unless it says `real_input_only=True`, while the baseline, like
  most hand-written tests, draws real floats. With options drawn, the baseline reaches that branch
  through `domain="freq"` instead.
- Hypothesis alone kills <!-- r:baseline.hypothesis_only -->68<!-- /r --> mutants that dsp-props
  misses, nearly all in code that only drawn options reach (`domain`, `t` and `window` of
  `resample`, `window` and `padtype` of `resample_poly`, `zero_phase=True` of `decimate`). These
  are the options that idea 1.3 later added to the dsp-props declarations
  ([automutation](automutation.md#drawn-options)), which brought dsp-props to
  <!-- r:options.dsp_rate -->82 %<!-- /r -->, but with declarations written after reading the
  survivors.
- dsp-props kills <!-- r:baseline.dsp_only -->16<!-- /r --> mutants that Hypothesis alone misses
  (<!-- r:baseline.dsp_only_list -->decimate:636, decimate:637, decimate:644, decimate:670, resample:278, resample:290, resample_poly:472, resample_poly:474, resample_poly:485, resample_poly:488<!-- /r -->). Most change the design of the filter (FIR
  order, Chebyshev ripple, normalisation of `b`, length of the default filter) or the alignment
  of the output: the result stays linear and shift-invariant, so the baseline's properties hold,
  while the DC gain and ripple that the dsp-props declarations state do not. A Hypothesis user who
  thought of a DC-gain test (the baseline has one for the hand-written resamplers below) would
  catch most of them.
- Against SciPy's tests and the baseline together, dsp-props kills
  <!-- r:baseline.dsp_only_vs_both -->2<!-- /r --> mutants alone. Hypothesis alone and SciPy's tests
  together reach <!-- r:baseline.hypothesis_or_upstream_rate -->82 %<!-- /r -->, like dsp-props
  and SciPy's tests (<!-- r:automutation.union_rate -->82 %<!-- /r -->); all three,
  <!-- r:baseline.any_rate -->82 %<!-- /r -->.
- Cost: median <!-- r:baseline.median_seconds -->5.3<!-- /r --> s per mutant (pytest start
  included), against <!-- r:baseline.dsp_median_seconds -->10.6<!-- /r --> s for dsp-props (30
  inputs, then 200 for the survivors); <!-- r:baseline.timeouts -->5<!-- /r --> timeouts.

## The 31 mutants of `mutants/`

Tests: `benchmarks/hypothesis_baseline/hand_tests.py`, one function per operator family, fed with
what the dsp-props declaration states and nothing else: the inverse of a transform, the transfer
function and causality of a filter, the rates of a resampler with its DC gain and antialiasing,
the `process` method of a block processor. Properties: linearity; round trip, energy, Hermitian
symmetry and the DFT of an impulse for transforms; `lfilter(b, a, x)` and causality for filters;
output length, shift by `down` samples, DC gain within 1 % and attenuation of a tone above the
output Nyquist frequency for resamplers; the same output whatever the cut into blocks
(`np.split` on a sorted `st.lists` of cut points) for block processors. Run with
`python benchmarks/hypothesis_baseline/hand_mutants.py` (a few minutes); results in
`benchmarks/hypothesis_baseline/hand_mutants.json`.

Unlike the SciPy campaign, the writer knew the names of these mutants before writing the tests,
because they are listed in the repository's notes. This makes the result an upper estimate.

Calibration changes, before any mutant: the resampler's DC test started at 32 samples, where the
default filter of `resample_poly` does not settle within 1 % (1.4 %): it now starts at 64; the
antialiasing tone started at the output Nyquist frequency, inside the transition band (0.38
amplitude at 0.34 cycles per sample for 2/3): it now starts 20 % above it. A filter declared
without a transfer function (the documented blind spot) gets linearity and causality only.
No false alarm in 3 × 2000 inputs per test on the six references and the blind spot afterwards.

**Results.** Hypothesis alone kills <!-- r:baseline.hand.killed -->31<!-- /r -->/<!-- r:baseline.hand.total -->31<!-- /r -->,
like dsp-props, with <!-- r:baseline.hand.false_alarms -->0<!-- /r --> false alarms, in
<!-- r:baseline.hand.seconds -->27<!-- /r --> s against <!-- r:baseline.hand.dsp_seconds -->189<!-- /r --> s
for `mutants/run_mutants.py` (both at 200 inputs per test). It takes
<!-- r:baseline.hand.lines -->89<!-- /r --> lines of code for the six families; dsp-props takes
one decorator per family. The mutants were written in the vocabulary of the dsp-props relations,
and the baseline tests the same claims, so this mostly says that those claims are easy to write
by hand once one knows them. Empty blocks are drawn by Hypothesis without asking:
`st.lists(st.integers(...))` repeats cut points, and `np.split` then gives empty blocks.

## Precision mutants

The same tests of `hand_tests.py`, with their fixed tolerance, against the precision mutants of
`benchmarks/precision_mutants.py`: each family keeps 53 − bits significand bits somewhere, 0 to 24
bits, and the loss of each level (in units of ε) and the dsp-props outcome with its default
tolerance come from `benchmarks/precision_mutants.json`. Three Hypothesis seeds per level, as for
dsp-props. Run with `python benchmarks/hypothesis_baseline/precision.py` (about 5 minutes);
results in `benchmarks/hypothesis_baseline/precision.json`.

Smallest loss from which every larger level is caught on every seed:

| Family | dsp-props, default tolerance | Hypothesis alone, `rtol=1e-7` |
| --- | --- | --- |
| FFT, rounded twiddle factors | <!-- r:baseline.precision.fft_twiddles.dsp -->90 ε<!-- /r --> | <!-- r:baseline.precision.fft_twiddles -->5.2e6 ε<!-- /r --> |
| IIR, rounded coefficients | <!-- r:baseline.precision.iir_coefficients.dsp -->7.1e5 ε<!-- /r --> | <!-- r:baseline.precision.iir_coefficients -->9.6e7 ε<!-- /r --> |
| IIR, narrow arithmetic | <!-- r:baseline.precision.iir_arithmetic.dsp -->3.0e6 ε<!-- /r --> | <!-- r:baseline.precision.iir_arithmetic -->2.0e8 ε<!-- /r --> |
| Resampler, rounded taps | <!-- r:baseline.precision.resampler_taps.dsp -->never<!-- /r --> | <!-- r:baseline.precision.resampler_taps -->never<!-- /r --> |
| Resampler, narrow arithmetic | <!-- r:baseline.precision.resampler_arithmetic.dsp -->1.1e5 ε<!-- /r --> | <!-- r:baseline.precision.resampler_arithmetic -->never<!-- /r --> |
| Block processor, rounded state | <!-- r:baseline.precision.streaming_state.dsp -->7.1e3 ε<!-- /r --> | <!-- r:baseline.precision.streaming_state -->never<!-- /r --> |

Realistic precision mutants: a direct DFT with unreduced arguments
(<!-- r:baseline.precision.fft_naive_dft_unreduced.loss -->800 ε<!-- /r -->) is caught by dsp-props
on <!-- r:baseline.precision.fft_naive_dft_unreduced.dsp -->3/3<!-- /r --> seeds and by the
baseline on <!-- r:baseline.precision.fft_naive_dft_unreduced -->0/3<!-- /r -->; Goertzel
(<!-- r:baseline.precision.fft_goertzel.loss -->1.4e4 ε<!-- /r -->):
<!-- r:baseline.precision.fft_goertzel.dsp -->3/3<!-- /r --> against
<!-- r:baseline.precision.fft_goertzel -->0/3<!-- /r -->. Both catch single-precision twiddles and
single-precision IIR coefficients; neither catches recursive twiddles
(<!-- r:baseline.precision.fft_radix2_recursive_twiddles.loss -->19 ε<!-- /r -->).

This is where dsp-props differs: a fixed `rtol=1e-7` sees an FFT only once it has lost about 7 of
its 16 significant digits. A Hypothesis user could tighten the tolerance, but then has to find, per operator
and length, a value that does not raise false alarms on correct code; that is what the tolerance
models and `dp.calibrate` do. The earlier ablation of `benchmarks/comparison` points the same
way from the other side: the dsp-props relations with uniform inputs and a fixed tolerance
("generic-pbt") caught almost as many functional faults as with the dsp-props generators and
tolerances.

## Historical bugs (rediscovery campaign)

This part was added after the first three (at clem's request, after reading their results), with
its protocol committed before the run.

- **Bugs and releases.** The 13 bugs of `benchmarks/bugcorpus/corpus.py`, each checked on the last
  release with the bug and the first that fixes it, in the environments of
  `benchmarks/rediscovery.py`; 12 are counted, our own `sosfilt` report apart, as in
  [the campaign](rediscovery.md). A bug is rediscovered on a seed when a test fails on the faulty
  release and passes on the fixed one; three Hypothesis seeds, 200 inputs per test.
- **Tests.** `benchmarks/hypothesis_baseline/rediscovery_tests.py`, one function per library
  function. To isolate the properties and the tolerance, each draws **the same parameters as the
  dsp-props declaration** of the campaign (rates, filter kinds, transform types and norms, window
  and hop, coefficients), with Hypothesis alone: no dsp-props strategy, filters from real roots in
  (−0.9, 0.9). The properties are what the documentation states: linearity, round trip with the
  documented inverse, `upfirdn`'s definition, the output length, causality and DC gain of
  `decimate`, interpolation of `resample`, preemphasis as `x[n] − c x[n−1]`, the same output
  whatever the cut into blocks (empty blocks included) for the streaming calls, and an input left
  unchanged by `deemphasis`. Inputs are real floats in [−1, 1], `rtol=1e-7, atol=1e-9`.
- **Knowledge.** Unlike the SciPy mutants, the writer knew every bug (its title and trigger are in
  the corpus) before writing the tests. Taking the parameters from the dsp-props declarations
  limits what this knowledge can change, but the choice of properties may still owe something to
  it (for example the in-place check of `deemphasis`): the score is an upper estimate.
- **Calibration**, on the fixed releases only: the check of `preemphasis` compared `y[0]` with a
  zero initial state, while librosa's documentation gives a default `zi` of `2 y[0] − y[1]`; it now
  checks `y[1:]` only. The block test of `preemphasis` still fails on the fixed release 0.8.0,
  because SciPy 1.4's `lfilter` raises on an empty block (scipy#22571, the bug of the
  `lfilter` entry): a real defect, kept and counted as failing on both releases, as dsp-props does.
- Run with `python benchmarks/hypothesis_baseline/rediscovery.py` (Linux or macOS, `uv`; a few
  minutes once the environments are built); results in
  `benchmarks/hypothesis_baseline/rediscovery.json`.

**Results.** Hypothesis alone rediscovers
<!-- r:baseline.rediscovery.found -->5<!-- /r -->/<!-- r:baseline.rediscovery.bugs -->12<!-- /r -->
bugs, dsp-props <!-- r:baseline.rediscovery.dsp_found -->7<!-- /r -->/12. Every bug the baseline
finds, dsp-props finds too (found by the baseline alone:
<!-- r:baseline.rediscovery.hypothesis_only -->none<!-- /r -->). The two found by dsp-props alone
(<!-- r:baseline.rediscovery.dsp_only -->scipy-decimate-dlti, scipy-resample-complex<!-- /r -->)
are the two kinds of advantage seen above:

- `decimate` with a FIR `dlti` (scipy#17845): the faulty release routes it through `zpk2sos` and
  loses accuracy. dsp-props sees it as a linearity error of about 2e-12 against a tolerance of
  about 8e-13; `rtol=1e-7` does not. A precision fault.
- `resample` of complex signals (scipy#22814): dsp-props draws complex inputs for a transform; the
  baseline, like most hand-written tests, draws real floats. A matter of inputs.

Both sides find the length of `upfirdn`, the `norm="ortho"` scaling of the DST, the empty blocks of
`lfilter` and `sosfilt` (our own report, counted apart), the warm-up of `preemphasis` and the
in-place `deemphasis` (also caught by the round trip, not only by the in-place check). Neither
finds the other five. Per bug and seed: `benchmarks/hypothesis_baseline/rediscovery.json`.

## What it means

- On faults of structure, the inputs decide: options drawn give the baseline its lead, complex
  inputs give dsp-props its lead when the options are fixed. Neither side reaches everything; all
  three suites together reach <!-- r:baseline.any_rate -->82 %<!-- /r -->.
- The relations are not hard to write. Someone who knows what to test writes them with Hypothesis
  in 60 to 90 lines and runs them faster. The value of the catalogue is knowing what to test
  (empty blocks, the DC gain and ripple a resampler promises, Hermitian bins), not writing it.
- Drawing documented options is easy with Hypothesis and pays. The dsp-props declarations can
  draw them too (`dp.family`), but only if the user thinks of it; dsp-props draws complex inputs,
  extreme amplitudes and pathological lengths without being asked.
- On the historical bugs, the same split: dsp-props finds two more of twelve, one by its
  tolerance, one by its inputs.
- Precision is the measurable advantage: one to five orders of magnitude on the losses caught,
  and losses of resamplers and block processors that a fixed tolerance never sees.
- Not measured here: the readability of counterexamples, and the time a user takes to write
  either version.
