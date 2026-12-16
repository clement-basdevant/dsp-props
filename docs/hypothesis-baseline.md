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
