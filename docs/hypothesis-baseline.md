# What dsp-props adds to Hypothesis alone

Anyone who knows Hypothesis asks: why not write the properties by hand? This page measures it. The
same faults are checked by dsp-props and by tests written with Hypothesis alone, at a comparable
effort.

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

Tests: `benchmarks/hypothesis_baseline/automutation/test_baseline.py` (78 lines, 5 tests). Run with
`python benchmarks/hypothesis_baseline/automutation_run.py` (SciPy 1.18.1, about 10 minutes with
4 workers); results in `benchmarks/hypothesis_baseline/automutation.json`.

Calibration changes, before any mutant: the `t` argument of `resample` was built with one
timestamp for one-sample inputs, while the docstring asks for at least two (a mistake of the test,
fixed); a line that read "the first sample of the returned vector is the same as the first sample
of the input" as a statement about values was removed (it is about the time grid). No false alarm
in 3 × 2000 inputs per test afterwards.

Results: to be filled in by the run.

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
