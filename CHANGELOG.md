# Changelog

## Unreleased

- `dp.verify` no longer runs Hypothesis's `explain` phase, whose output dsp-props never shows. In
  Hypothesis 6.173.0 to 6.173.3 (11 to 14 December 2026) that phase changed the failure finally
  replayed, so a counterexample could be reported unshrunk: 127 samples instead of 1 in
  `test_equivalence.py`, which made the nightly CI fail under Python 3.13 and 3.12 from 11 December.
  Fixed upstream in 6.173.4; without the phase, every version gives the shrunk counterexample, and a
  failing relation takes fewer calls. No tolerance changed.

- Comparison with Hypothesis alone (`docs/hypothesis-baseline.md`, `benchmarks/hypothesis_baseline/`):
  hand-written Hypothesis tests with a fixed tolerance, protocol committed before the run, against
  the 701 SciPy mutants, the 31 mutants of `mutants/`, the precision mutants and the 12 historical
  bugs of the rediscovery campaign. No change to the
  library. `make_results.py` reads the new result files.

## 0.1.6 (2026-12-15)

- Both campaigns rerun after ideas 1.1 to 1.5 (idea 1.6), with the campaign declarations unchanged.
  Mutation: `benchmarks/automutation/rerun.py` reruns the dsp-props side of the 701 stored mutants
  without cosmic-ray; no outcome changed. Rediscovery: 7 of 12, unchanged; `rediscovery.py --profile
  nightly` (long inputs) on the five misses finds none. Apart, written after reading the bug:
  `bugcorpus/complex_filters.py` draws `decimate`'s `dlti` among complex filters (idea 1.4) and finds
  scipy#17881 on 3 of 3 seeds (`benchmarks/rediscovery_complex.py`). `make_results.py` reads the
  three new result files.

- Complex filters (idea 1.4): `iir_coefficients(complex_coefficients=True)` and
  `fir_taps(complex_coefficients=True)` draw filters with complex coefficients (each pole real,
  complex alone or in a conjugate pair, complex taps, `a[0]` possibly imaginary; real members too,
  towards which failures shrink), and `iir_coefficients(output="zpk")` returns `(z, p, k)` with the
  zeros drawn as roots (inside, on and outside the unit circle), so that real poles come with complex
  zeros and complex poles with real zeros, in either form. The draws of the existing calls are
  unchanged. `dp.lti_filter` accepts a complex `transfer`: `IIRTolerance` (both structures) accounts
  for complex arithmetic (γ_{m+2} for a sum of m products, on paper, checked against
  `longdouble_lfilter` in `clongdouble`), `tail_l1_bound` solves the complex Lyapunov equation, and
  `bounded gain` uses conj(h)/|h|. New `complex_input=` (default: `True` for a complex `transfer`):
  the relations draw complex signals and linearity complex scalars. Written to be general, not for
  the `decimate` miss of the rediscovery campaign, whose declaration is unchanged.

- Long inputs in the `nightly` profile (idea 1.5): after its 2000 inputs per relation, the
  profile draws 20 more of lengths beyond `max_n`, up to 2^16 (2^k ± 1 up to 65536, the largest
  primes below 2^13 and 2^16, uniform values), shrunk to the shortest long length that fails.
  Only declarations that leave `max_n` at its default get them: `max_n` now defaults to `None`
  (512, and long inputs in `nightly`), and an explicit `max_n` stays a ceiling in every profile.
  `dp.Profile` takes `long_max_n` and `long_examples`, and `verify(profile=)` takes a `Profile`.
  Relations without long inputs: the convolution theorem (O(N²) direct convolution) and the
  transfer function; the equivalence relation against the double-double DFT stops at 4096
  (`Reference.max_n`). White noise longer than 512 samples comes from a drawn seed (Hypothesis
  filled most of a long array with one value). Reports mark the relations that ran on long inputs.

- Drawn options (idea 1.3): new parameter strategies `dp.generators.windows()` (specifications for
  `get_window`, `"boxcar"` first) and `extension_modes()` (`padtype`/`mode`, zero padding first);
  `dp.resampler(zero_padded=False)` for a resampler that extends the signal with something other
  than zeros (the periodic time invariance is then not checked); `dp.equivalent(...,
  relative_to_input=True)` for an operator that may attenuate its input (errors relative to ‖x‖, as
  for filters). Families that draw the options of `resample` (`window`, `domain`, `t`),
  `resample_poly` (`window`, `padtype`, `cval`, integer inputs) and `decimate` (`dlti`,
  `zero_phase`, integer and float16 inputs), each with the relation its documentation gives
  (`benchmarks/automutation/options.py`), kill 177 of the 303 SciPy mutants that the default
  declarations let through, 100 of the 113 on lines those never reach: dsp-props goes from 57 % to
  82 % (87 % with the n-D declarations and the release as reference). Written after the campaign,
  with its survivors known, and reported apart. On the way, two faults of SciPy 1.18.1: `upfirdn`
  (and `resample_poly`) kills the interpreter on a one-sample signal with `mode="reflect"`, and
  `decimate` with a strictly proper `dlti` loses its delay with `zero_phase=False` (drafts in `papers/tickets-a-poster.md`).

- Multichannel inputs and `axis` (idea 1.2): every declaration takes `axis=` (the axis the operator
  works along when called without one) and `axis_arg=` (the name of its axis keyword). The
  `channels` relation checks, on 2-D and 3-D inputs (1 to 3 channels per dimension, an independent
  signal per channel, contiguous or strided), that each output channel is the output of that channel
  alone; the `axis` relation checks that `f(X, axis=k)` is the default-axis output of X with axis k
  moved there, moved back, for every valid k (negative ones and 1-D inputs too). Block processors
  (`dp.streaming(axis=)`, `dp.stateful(..., axis=)`) are built for the shape of the channels and
  checked in blocks, so a state of the wrong shape or shared by the channels shows. New generators
  `channel_shapes` and `multichannel`; reports show the shape of an n-D counterexample. Measured on
  the 303 SciPy mutants that the 1-D declarations let through (`benchmarks/automutation/multichannel.py`):
  39 killed, among them 8 of the 113 on lines the 1-D declarations never reach (the only ones on n-D
  code: the other 105 are on options, idea 1.3) and the 7 mutants of the default axes, 5 of which
  SciPy's tests also miss. dsp-props goes from 57 % to 62 % of the mutants (67 % with the release as
  reference too). The n-D declarations were written after the campaign; their first version, whose
  wrappers had their own default axis, killed 32 (`multichannel_v1.json`), and both are reported.
- Equivalence relation (idea 1.1): `dp.equivalent(reference)`, or `reference=` on every declaration,
  compares an operator's values with a reference implementation, an extended-precision computation
  or a closed form, on the drawn inputs, with the declaration's tolerance (or `tolerance=`), and
  shrinks the counterexample like any relation. Above another declaration it adds the relation
  (`dp.equivalent()` alone takes `extended_dft` or `longdouble_lfilter`, as `dp.calibrate` does);
  alone it declares an operator checked against the reference only (`dp.ReferenceSpec`). It is the
  relation that sees a wrong operator of the right class. Measured on the SciPy mutants that the
  structural relations let through (`benchmarks/automutation/equivalent.py`): of the 64 that
  SciPy's tests kill on lines the declarations reach, the released SciPy as reference kills 17 and
  references written from the documentation 3; the other 47 give the release's values on every drawn
  input (`axis`, argument checks, options not drawn). `fht` with an odd `n` (scipy#21668), missed by
  the rediscovery campaign, is found on 3 seeds out of 3 with the documented closed form as reference
  (`benchmarks/rediscovery_equivalent.py`). The references were written after reading the survivors
  and the bug; the campaign scores are unchanged and the new results are reported apart.

## 0.1.5 (2026-11-25)

- Frozen environment for reproducibility: `env/requirements-py312-linux.txt`, every development,
  documentation and benchmark dependency pinned with its hash (compiled by `env/lock.sh` from
  `env/requirements.in`), and a `Dockerfile` on a base image pinned by digest. The nightly CI job
  installs the lock and runs the tests in it.
- `test_torch_fft_precision` is skipped on machines where PyTorch's CPU FFT shows no accuracy gap at
  N = 596: the gap depends on the processor, not only on versions (1.6 ε on an AMD Ryzen 7 9800X3D
  with torch 2.15.0+cpu, against 195 ε in the committed profile). Paper and docs say so.
- `dp.array_api(func, xp=..., device=...)`: an operator written for PyTorch, CuPy, JAX or any Array
  API namespace takes and returns NumPy arrays, so that it can be declared like any other. Arguments
  and outputs are converted recursively (a `(y, state)` pair stays a pair), and dtypes are kept.
  `benchmarks/gpu_fft_profile.py` measures the FFT error of each GPU backend found (CUDA, MPS, CuPy,
  JAX) against an extended-precision DFT. First profile (CuPy on an RTX 5070): at most 3.6 ε in
  complex128, the same as NumPy on the CPU. Docs: `docs/array-api.md`.
- Automatic mutation of SciPy code (`benchmarks/automutation/`, `docs/automutation.md`): 701
  cosmic-ray mutants of a verbatim copy of `resample`, `resample_poly`, `decimate` and `hilbert`
  (SciPy 1.18.1), checked with SciPy's own tests and with dsp-props declarations. SciPy's tests kill
  78 % of them, dsp-props 57 %, and both together 82 %. Most of the mutants only SciPy's tests
  catch are on code that the declarations never execute (options, `axis`, argument checks); most
  of those only dsp-props catches are in the odd-length branch of `hilbert`.
- `min_n=` on every declaration (`transform`, `lti_filter`, `resampler`, `streaming`, `stateful`):
  the shortest input the operator accepts, for functions with a documented minimum length
  (`filtfilt` and its `padlen`, a short-time transform and its window). Every relation draws
  lengths in `[min_n, max_n]`; pathological lengths outside the range are dropped. Default 1.
- Fix: `dp.family` built a member inside a Hypothesis search that kept the default deadline, so a
  factory slower than 200 ms (a filter design, a remote call) raised `FlakyFailure` instead of
  checking the member.
- Rediscovery campaign (`benchmarks/rediscovery.py`, `docs/rediscovery.md`): a corpus of
  historical bugs of SciPy and librosa, mined mechanically from the projects' histories
  (`benchmarks/bugcorpus/`), each checked on the last faulty release and the first fixed one,
  installed in their own environments. By-product: `benchmarks/decimate_dlti_route.py` measures a
  remaining accuracy defect of `scipy.signal.decimate` with a real IIR `dlti` filter.

- `IIRTolerance(b, a, structure="df2t")`: a first-order bound for the transposed direct form II
  of `scipy.signal.lfilter` (three roundings per state instead of the length of the whole
  recursion), 1 to 3 times tighter than the direct form I bound on usual designs
  (`benchmarks/iir_structure.py`). The default stays `structure="df1"`, valid for any summation
  order. Docs: the remaining gap to the measured error is the worst-case assumption, and `c = 1000`
  is a guard, not a model, for resamplers and streaming processors.
- Fix: `IIRTolerance` computed the gain of 1/A(z) before normalising by `a[0]`, so its bound was
  `|a[0]|` times too small for a filter declared with `a[0] != 1` (too large when `|a[0]| < 1`).
- Task-oriented documentation: "Test your filter in 5 minutes" (`docs/quickstart.md`, one recipe
  per task) and a gallery of defects found in real libraries (`docs/gallery.md`: empty blocks in
  SciPy's `lfilter` and `sosfilt`, `filtfilt(method="gust")` with trailing zeros and with poles
  near zero, the precision of PyTorch's FFT), each with a script in `examples/gallery/` run by
  `tests/test_gallery.py`.
- Operator families: `@dp.family(params)` on a factory that returns a declared operator draws the
  parameters with the signals, and the counterexample is `(parameters, input)`, both shrunk.
  Parameter strategies in `dp.generators`: `iir_coefficients` (stable filters of order 0 up,
  numerators shorter or longer than the denominator, `a[0] != 1`), `fir_taps`, `rate_pairs`
  (coprime, `(1, 1)` included). The comparison benchmark gains the approach `dsp-props/params`.
- `float32=True` on any declaration (float64 precision) adds the `float32 consistency` relation:
  the output on a float32 signal agrees with the output on the same values in float64, to float32
  accuracy, and is at least float32. It catches a float32 path that differs from the float64 one
  (dtype-dependent branch, half-precision coefficients or input, float16 output).
- Versioned calibrations: `dsp-props calibrate TARGETS --tolerances tolerances.json` measures the
  declared operators against an extended-precision reference (extended DFT for `dft` and `rdft`
  transforms, `longdouble_lfilter` for LTI filters with `transfer=`) and stores the errors per
  length with the library versions (`dp.ToleranceFile`). `dp.verify(tolerances=...)`,
  `dsp-props check --tolerances`, `--dsp-props-tolerances` (pytest) and `DSP_PROPS_TOLERANCES` then
  use the stored calibration instead of the default model; a tolerance given in the declaration
  still wins. `Report.tolerance` says which applied.
- Precision regressions: `dsp-props calibrate ... --compare` (`ToleranceFile.compare`) measures
  again on the same probes and reports the lengths whose error grew by more than a factor (2).
- Regression tests from counterexamples: on failure, `--dsp-props-regressions [DIR]` (pytest),
  `dsp-props check --regressions DIR` or `dp.write_regression_tests` write
  `test_regression_<operator>.py`, one plain test per minimal counterexample, replayed exactly and
  without Hypothesis (`dsp_props.regression.replay`). A case is written only if replaying it from
  its source fails.
- `dp.verify` records each counterexample as drawn, before the operator runs, so an operator that
  writes into its input no longer reports the overwritten input.

## 0.1.4 (2026-11-18)

- pytest plugin (entry point `pytest11`): an operator declared in a test module becomes one test
  per relation (`test_x.py::my_fft::parseval`), with the minimal counterexample in the report
  (`docs/pytest.md`). `-p no:dsp_props` disables it.
- `dp.verify(relations=..., database=...)`: failing inputs are saved in Hypothesis's example
  database and replayed first.
- Cost profiles `fast` (30 inputs), `default` (200) and `nightly` (2000), chosen with `profile=`,
  `dp.set_profile`, `DSP_PROPS_PROFILE`, `dsp-props check --profile` or `--dsp-props-profile`.
- `benchmarks/make_results.py` generates `benchmarks/results.md` and `results.tex` from the
  benchmark results; the numbers quoted in the README, `CLAUDE.md` and the docs are checked
  against them in CI.
- CI: lint job (ruff, mypy on `src/`), coverage, internal suite on the `fast` profile, nightly run.
- Precision mutants (`mutants/precision_mutants.py`, `benchmarks/precision_mutants.py`): operators
  that keep every property but lose accuracy, graded from 0 to 24 dropped significand bits, and the
  smallest loss the relations detect for each operator class (`docs/blind-spots.md`).
- `benchmarks/precision_oracles.py` compares the relations with default, fixed (1e-7) and calibrated
  tolerances, and a differential `assert_allclose`, on the same precision mutants.
- `dp.calibrate(..., base=None)` keeps no analytic floor, so calibrating a trusted implementation
  gives a tolerance tighter than the default model. The default is unchanged.
- `benchmarks/calibrated_tolerance.py` checks other correct implementations against a tolerance
  calibrated on a trusted one, and measures detection thresholds on five filters and four ratios.
- CI: the macOS calibration job runs on `macos-15` (`macos-14` runners are no longer assigned).
- `benchmarks/campaign.py` uses the library's `block_splits` (arbitrary cuts up to max(N, 16)
  blocks, one-sample blocks, fixed-size blocks) instead of its own copy limited to nine blocks.
- `benchmarks/validation.json`: false-positive runs redone on the current code.

## 0.1.3 (2026-11-04)

Fixes found by the October 2026 reviews of the library and the article.

- The transfer-function check bounds the truncated tail of the impulse response. Filters with poles
  very close to the unit circle (a DC blocker with a pole at 0.9999, `butter(2, 5e-5)`) no longer
  raise a false alarm against a correct `scipy.signal.lfilter`.
- The expected precision comes from the input, not from the output: an operator that silently
  returns `complex64` for `complex128` input is now reported.
- `dp.calibrate` checks that `long double` is wider than `double` and otherwise calibrates against
  a double-double DFT (Windows, macOS arm64).
- Block-invariance draws splits with more than eight blocks, including all one-sample blocks.
- The README, the documentation and the papers describe the tolerances, block splits and upstream
  findings as the code and the trackers show them.

## 0.1.2 (2026-10-17)

- Unstable transfer functions are rejected at declaration time.
- Complex signals are fed to complex transforms.
- Documentation site on Read the Docs.

## 0.1.1 (2026-10-16)

- README in English.

## 0.1.0 (2026-10-14)

- First release on PyPI.
