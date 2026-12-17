# dsp-props

[![PyPI](https://img.shields.io/pypi/v/dsp-props)](https://pypi.org/project/dsp-props/) [![CI](https://github.com/clement-basdevant/dsp-props/actions/workflows/ci.yml/badge.svg)](https://github.com/clement-basdevant/dsp-props/actions/workflows/ci.yml) [![Documentation](https://readthedocs.org/projects/dsp-props/badge/?version=latest)](https://dsp-props.readthedocs.io/) [![DOI](https://zenodo.org/badge/1418824686.svg)](https://doi.org/10.5281/zenodo.23437840)

**Property-based testing for digital signal processing code**

DSP code is usually tested by comparing its output with a reference (MATLAB, SciPy) on a few signals, with a hand-picked tolerance. `dsp-props` instead checks **relations that must always hold** (linearity, shift theorem, Parseval, Hermitian symmetry, invertibility, convolution theorem, causality, time invariance, consistency across block sizes), on **automatically generated signals** from [Hypothesis](https://hypothesis.works/), chosen to trip up DSP code: impulses, off-grid sinusoids, close tones, near-Nyquist tones, extreme amplitudes, lengths 1, 2, prime or 2^k ± 1 (about 15 % of the lengths drawn), empty and one-sample blocks. Tolerances scale with the operation instead of a fixed `atol`: c · ε · log N for an FFT, with an engineering constant (c = 20 for transforms, c = 1000 for filters without a declared transfer function, resamplers and streaming), a derived bound for direct-form I recursive filters, and `dp.calibrate` when you need a tight tolerance. Every failure is reported with a small counterexample.

> Status: alpha. The six phases of the [development plan](https://github.com/clement-basdevant/dsp-props/blob/main/docs/schema-directeur.md) (in French) are complete; version 0.1.6 on PyPI.

**Documentation:** [dsp-props.readthedocs.io](https://dsp-props.readthedocs.io/) (a 5-minute quickstart, tutorial, tolerance models, known blind spots, a gallery of real bugs, API reference).

## Example

```python
import numpy as np
import dsp_props as dp

@dp.transform(inverse=np.fft.ifft, parseval=True, real_input_hermitian=True)
def my_fft(x):
    return np.fft.fft(x)

print(dp.verify(my_fft))
```

```
dsp-props report for my_fft
  ok   linearity
  ok   circular shift
  ok   parseval
  ok   hermitian symmetry
  ok   inversibility
  ok   convolution theorem
```

On failure, `verify` raises `PropertyViolation` with, for each violated relation, the counterexample shrunk by Hypothesis.

Other declarations:

```python
# Real FFT: the inverse receives the length N
dp.transform(inverse=np.fft.irfft, kind="rdft", parseval=True)(np.fft.rfft)

# Any linear transform (DCT, wavelets...)
dp.transform(kind="generic", inverse=idct_ortho, parseval=True, parseval_scale=lambda n: 1.0)(dct_ortho)

# LTI filter: linearity, time invariance, causality, frequency response = B(z)/A(z).
# The tolerance follows the conditioning of the recursion (IIRTolerance, derived for direct form I).
dp.lti_filter(causal=True, transfer=(b, a))(lambda x: scipy.signal.lfilter(b, a, x))

# Bounded gain on N <= max_n: no input bounded by 1, of length up to max_n, may exceed the declared gain
# (the worst-case input is constructed); this is not a BIBO stability proof
dp.lti_filter(max_gain=l1_norm_of_h)(my_filter)

# Rational L/M resampler: linearity, a delay of M input samples = a delay of L output samples,
# length ceil(N L / M), DC gain, and alias rejection when decimating
dp.resampler(2, 3)(lambda x: scipy.signal.resample_poly(x, 2, 3))

# Block processing: splitting the input into blocks must give the same output as one call. The splits drawn
# are arbitrary cuts (up to max(N, 16) blocks, empty and one-sample blocks included), all blocks of one
# sample, and blocks of a fixed size
@dp.streaming()
class MyFilter:
    def process(self, block): ...

# Function with explicit state, for example lfilter with zi
dp.stateful(lambda block, z: scipy.signal.lfilter(b, a, block, zi=z), init_state=np.zeros(2))
```

## pytest

Installing dsp-props adds a pytest plugin: a declared operator in a test module becomes one test per relation (`test_filters.py::my_fft::parseval`), with its minimal counterexample in the pytest report. Cost profiles set the search depth (`--dsp-props-profile fast`, 30 inputs per relation, for every commit; `nightly`, 2000, then 20 inputs per relation up to 2^16 samples, for scheduled runs), failing inputs are saved in Hypothesis's example database and replayed first on the next run, and `--dsp-props-regressions` turns each minimal counterexample into a plain regression test to commit. `dsp-props calibrate` stores a calibrated tolerance per operator in a versioned `tolerances.json` that the checks then use, and `--compare` reports precision regressions after a library upgrade ([Choosing a tolerance](https://dsp-props.readthedocs.io/en/latest/tolerances/)). See [Running with pytest](https://dsp-props.readthedocs.io/en/latest/pytest/).

## Command line

`dsp-props check` finds every operator declared in a module or file and verifies it:

```
$ dsp-props check examples/filters.py --examples 100
FAIL examples/filters.py:buggy_fft  (4 relations, 3.4s)
      FAIL inversibility
           inversibility: L2 error 2.000e+00 exceeds tolerance 6.280e-15 (N=2, ref norm 1.414e+00)
           minimal input: [1, 1]
ok   examples/filters.py:fft  (6 relations, 6.5s)
ok   examples/filters.py:lowpass  (4 relations, 3.1s)
ok   examples/filters.py:resample_2_3  (5 relations, 2.8s)

3/4 operators pass
```

Targets: `package.module`, `file.py`, `module:operator`. Options: `--json`, `--markdown`, `--html`, `--examples N`, `--profile fast|default|nightly`, `--database DIR` (replay saved counterexamples), `--derandomize` (reproducible inputs in CI). The exit code is 1 if a relation fails, which is enough to block a CI run.

## C code

`dsp_props.adapters` loads a C function (shared library, through ctypes) and declares it like any other operator. Convention: `void f(const double *x, size_t n, double *y, double *state)`.

```python
from dsp_props.adapters import build_shared, c_function, c_block_processor

lib = build_shared("examples/c/biquad.c")
dp.verify(dp.lti_filter(transfer=(b, a))(c_function(lib, "biquad", state_size=2)))
dp.verify(dp.streaming()(c_block_processor(lib, "biquad", state_size=2)))
```

`examples/c/biquad.c` contains a correct biquad and two buggy variants. The one that forgets a state variable between blocks passes every test on a single call and is caught only by block invariance.

## Calibrated tolerances

A fixed ε · log N bound does not describe every library: over N = 2…<!-- r:profile.n_max -->1200<!-- /r -->, the PyTorch FFT (MKL) reaches <!-- r:profile.torch.worst -->195 ε<!-- /r --> against <!-- r:profile.numpy.worst -->4.1 ε<!-- /r --> for NumPy, depending on the factorisation of N. The default constants are wide on purpose, so an FFT a few tens of ε less accurate than NumPy still passes them (see [the blind spots](https://github.com/clement-basdevant/dsp-props/blob/main/docs/blind-spots.md)). `dp.calibrate` is the recommended path for a tight tolerance: it measures the actual error against an extended-precision reference (long double where it is extended, a double-double DFT elsewhere) and derives the tolerance from it:

```python
tol = dp.calibrate(torch_fft, lengths=range(1, 513))   # refuses a wrong operator
print(tol.summary())
dp.transform(inverse=torch_ifft, parseval=True, tolerance=tol)(torch_fft)
```

By default the calibrated tolerance never goes below the default model: calibration widens it where an implementation measures worse. To tighten it, calibrate a trusted implementation without analytic floor and check the operator under test with the result:

```python
tight = dp.calibrate(np.fft.fft, lengths=range(1, 513), base=None)
dp.transform(inverse=np.fft.ifft, parseval=True, tolerance=tight)(my_fft)
```

On the precision mutants, this catches an FFT from <!-- r:oracles.fft_twiddles.calibrated -->21 ε<!-- /r --> of error instead of <!-- r:precision.fft_twiddles.default -->90 ε<!-- /r -->, and filters and resamplers <!-- r:calibrated.gain_min -->7<!-- /r --> to <!-- r:calibrated.gain_max -->3400<!-- /r --> times earlier than the default models, with no false alarm on <!-- r:calibrated.correct_without_alarm -->13<!-- /r --> other correct implementations (`benchmarks/calibrated_tolerance.py`). It is an accuracy requirement: the PyTorch FFT, correct but up to <!-- r:calibrated.torch_fft -->156 ε<!-- /r --> where NumPy stays under <!-- r:calibrated.numpy_fft -->2.7 ε<!-- /r -->, does not meet one calibrated on NumPy.

`python benchmarks/error_profile.py` produces the full error profile (`benchmarks/error_profile.csv`), and `python benchmarks/plot_error_profile.py` the figure below.

![Relative FFT error as a function of N, NumPy against PyTorch](https://raw.githubusercontent.com/clement-basdevant/dsp-props/main/docs/figures/error_profile.png)

## Validating the tool: the mutant suite

`mutants/` contains <!-- r:mutants.total -->31<!-- /r --> deliberately buggy implementations, in six families. They were written by hand, by the author of the relations and in their vocabulary (each mutant breaks a structural property a relation states), so the mutation score measures that the relations catch the faults they were designed for, not their power on independent faults:

| Family | Mutants |
| --- | --- |
| Complex FFT | missing 1/N, missing conjugation, off-by-one index, wrong normalisation, float32 computation, twiddle sign, last sample ignored, constant offset |
| Real FFT (`rfft`) | one bin short, inverse that ignores N, Nyquist bin halved, conjugated spectrum, inverse without Hermitian symmetry |
| Orthonormal DCT-II | DC coefficient weight forgotten, inverse of the wrong type, float32 computation |
| IIR filter (order 4, resonant) | float32 recursion, filtfilt declared causal, coefficients that change midway, non-zero initial state, gain wrong by 1 % |
| 2/3 resampler | interpolation gain forgotten, anti-aliasing too weak, length rounded down, phase that depends on the parity of N, float32 filtering, global state leaking from one call to the next |
| Block streaming | state reset, history shifted by one sample, empty block that clears the state, short blocks left unfiltered |

```
python mutants/run_mutants.py
...
Mutation score: 31/31 (100%)
```

These mutants break properties. Precision mutants, which keep every property and lose accuracy (rounded twiddles, coefficients, arithmetic or state), are measured separately by `python benchmarks/precision_mutants.py`: with the default tolerances, an FFT is caught from about <!-- r:precision.fft_twiddles.default -->90 ε<!-- /r --> of error, a streaming processor from about <!-- r:precision.streaming_state.default -->7.1e3 ε<!-- /r -->, a resampler from <!-- r:precision.resampler_arithmetic.default -->1.1e5 ε<!-- /r --> and an IIR filter from <!-- r:precision.iir_coefficients.default -->7.1e5 ε<!-- /r --> to <!-- r:precision.iir_arithmetic.default -->3.0e6 ε<!-- /r -->, and a fault confined to undeclared filter coefficients is never caught (see [the blind spots](https://github.com/clement-basdevant/dsp-props/blob/main/docs/blind-spots.md#how-large-an-accuracy-loss-the-relations-detect)). `python benchmarks/precision_oracles.py` compares with other oracles: a fixed relative tolerance of 1e-7 catches none of these faults, and a tolerance calibrated on a trusted implementation (`dp.calibrate(..., base=None)`) lowers the thresholds to <!-- r:oracles.fft_twiddles.calibrated -->21 ε<!-- /r --> (FFT), <!-- r:oracles.streaming_state.calibrated -->28 ε<!-- /r --> (streaming), <!-- r:oracles.resampler_arithmetic.calibrated -->430 ε<!-- /r --> (resampler) and <!-- r:oracles.iir_coefficients.calibrated -->1.7e3 ε<!-- /r --> to <!-- r:oracles.iir_arithmetic.calibrated -->2.9e3 ε<!-- /r --> (IIR filter).

Counterexamples are tiny. In a run with every `dp.verify` seeded with 0, for 26 of 30 mutants (excluding `iir_wrong_gain`, detected on the impulse response) the signal shrunk by Hypothesis has at most 3 samples (median: 2), and 28 of 31 mutants fail within the first 3 generated inputs. The exceptions are expected: 15 samples for `filtfilt` declared causal, which falls back to `lfilter` on short inputs, 34 for a filter that changes after 64 samples (the time-invariance relation delays the input), and 192 for the DC-gain and aliasing relations, which need long signals. `mutants/run_mutants.py` fixes no seed, so these counts vary between runs (the run recorded in `benchmarks/mutant_results.json` gave <!-- r:mutants.small_counterexamples -->26<!-- /r --> and <!-- r:mutants.fail_within_3 -->26<!-- /r -->); `python mutants/run_mutants.py --json benchmarks/mutant_results.json` records a run.

**Compared with Hypothesis alone.** The same faults were checked with tests written by hand with Hypothesis and a fixed `rtol=1e-7` ([protocol and results](https://dsp-props.readthedocs.io/en/latest/hypothesis-baseline/)). On faults of structure, neither is ahead in general: both kill <!-- r:baseline.hand.killed -->31<!-- /r -->/<!-- r:baseline.hand.total -->31<!-- /r --> of the mutants above; on 701 automatic mutants of SciPy code, the hand-written tests kill <!-- r:baseline.rate -->64 %<!-- /r --> when they draw documented options and <!-- r:baseline.options_off.rate -->42 %<!-- /r --> when they don't, against <!-- r:automutation.dsp_default_rate -->57 %<!-- /r --> for the dsp-props declarations of that campaign (no options, but complex inputs drawn). On the 12 historical bugs of the rediscovery campaign, the hand-written tests find <!-- r:baseline.rediscovery.found -->5<!-- /r -->, dsp-props <!-- r:baseline.rediscovery.dsp_found -->7<!-- /r --> (one by its tolerance, one by drawing complex inputs). On precision, dsp-props is well ahead: the fixed tolerance catches an FFT from <!-- r:baseline.precision.fft_twiddles -->5.2e6 ε<!-- /r --> instead of <!-- r:baseline.precision.fft_twiddles.dsp -->90 ε<!-- /r -->, and never sees the losses of the resampler and the block processor. What dsp-props adds is the tolerance, the knowledge of what to draw and check, and the tooling, not detection power on faults of structure.

Every report gives the smallest input found and can be exported:

```python
report = dp.verify(my_fft, raise_on_failure=False)
print(report)              # FAIL inversibility ... minimal input: [1, 1]
report.to_json()           # for CI or a results table
report.to_markdown()       # for a PR or an issue
```

Known blind spot: a filter that is wrong but still linear, time-invariant and causal (gain multiplied by 1.01) passes every relation unless its transfer function is declared. With `transfer=(b, a)`, it is detected, and so it is with a reference implementation or closed form (`dp.equivalent(reference)`, or `reference=` on any declaration), which compares values on the drawn inputs.

## Bug hunting in real libraries

`benchmarks/campaign.py` applies the relations to SciPy, NumPy, PyTorch, librosa and torchaudio (46 targets). What it found, at its actual size:

- **`scipy.signal.lfilter` on an empty block with an initial state** returns an uninitialised final state for an IIR filter (and raises for a FIR one), so block processing goes silently wrong after an empty block. This is a **rediscovery**: it was already reported as [scipy/scipy#22571](https://github.com/scipy/scipy/issues/22571) and is fixed in the development version of SciPy. dsp-props found it independently, and the FIR case also affects librosa's streaming pre-emphasis.
- **`scipy.signal.sosfilt` on an empty block** is new, but it **raises an exception** (`ValueError`) on any input that is empty along the filtered axis; it does not diverge silently. Reported together with the `lfilter` case in [scipy/scipy#26406](https://github.com/scipy/scipy/issues/26406), and **fixed**: our fix for both cases ([scipy/scipy#26415](https://github.com/scipy/scipy/pull/26415)) was merged on October 23, 2026 and is scheduled for SciPy 2.0.0.
- **`scipy.signal.tf2sos` drops pure delays** ([scipy/scipy#26417](https://github.com/scipy/scipy/issues/26417)): a documented behaviour that is surprising, possibly a documentation issue rather than a bug.
- **torchaudio's `deemphasis` clamps its output to [-1, 1]** ([pytorch/audio#4238](https://github.com/pytorch/audio/issues/4238)): the clamp comes from `lfilter`'s documented default `clamp=True`, in a library now in maintenance mode.
- **`scipy.signal.filtfilt(method="gust")` depends on how the filter is written** ([scipy/scipy#26610](https://github.com/scipy/scipy/issues/26610)): trailing zeros in `a` or `b` change the output at both ends of the signal, by up to 0.54 on a unit-variance example. Found because the campaign's random filters sometimes have poles at zero.

The `tf2sos`, `deemphasis` and `filtfilt` reports had not been confirmed by a maintainer when this was written (October 2026). Detailed results are in `benchmarks/RESULTS-*.md` ([benchmarks/](https://github.com/clement-basdevant/dsp-props/tree/main/benchmarks)).

## Installation

From PyPI ([pypi.org/project/dsp-props](https://pypi.org/project/dsp-props/)):

```
python -m pip install "dsp-props[scipy]"   # [scipy] for IIR filters and transfer functions
```

For development:

```
git clone https://github.com/clement-basdevant/dsp-props
cd dsp-props
python -m pip install -e ".[dev]"
python -m pytest
```

### Frozen environment

To recompute the published numbers with the exact versions they were measured with (Python 3.12,
Linux x86-64), install the locked dependencies, every one pinned with its hash, then the package:

```
python -m pip install --require-hashes --no-deps -r env/requirements-py312-linux.txt
python -m pip install --no-deps --no-build-isolation .
```

The [`Dockerfile`](Dockerfile) does the same on a base image pinned by digest
(`docker build -t dsp-props .`, then `docker run --rm dsp-props python -m pytest -q`). The lock
covers the development, documentation and benchmark dependencies (PyTorch CPU, torchaudio,
librosa, mpmath, matplotlib). `env/requirements.in` lists them, and `env/lock.sh` recompiles the
lock with `uv`.

## Layout

| Folder | Content |
| --- | --- |
| `src/dsp_props/core/` | Tolerance models, robust comparison |
| `src/dsp_props/generators/` | Hypothesis strategies for signals |
| `src/dsp_props/relations/` | One metamorphic relation = one class |
| `mutants/` | Buggy implementations and mutation score |
| `tests/` | Tests of the tool itself |
| `benchmarks/` | Bug-hunting campaign, error profiles, evaluation of the article |
| `proofs/` | Coq proofs of the relations and of the IIR error bound |
| `docs/` | Development plan and documentation |
| `env/` | Frozen environment: locked dependencies with hashes (`Dockerfile` at the root) |
| `paper/`, `papers/` | Article, bibliography and drafts |

## Roadmap

The six phases of the [development plan](https://github.com/clement-basdevant/dsp-props/blob/main/docs/schema-directeur.md) (foundations, tolerance engine, advanced relations, mutant suite, shrinking and reporting, auto-discovery and C adapter) are done. Next:

1. **Regression tests generated from counterexamples**, replayed without Hypothesis.
2. **Calibration by default**, with a versioned tolerance profile and a mode that compares the accuracy of two versions of a library.
3. **Single against double precision** and subnormal inputs, which close the blind spot of rounded resampler coefficients.
4. **Generated parameters**: filter orders from 0 up, poles close to the unit circle, rates L/M with L = M = 1.
5. **External evidence**: a corpus of historical bugs in `numpy.fft`, `scipy.signal`, librosa and torchaudio, and automatic mutation of real DSP code.

## Measured numbers

The numbers this README and the documentation quote come from the result files of the benchmark scripts (`benchmarks/*.json`, `benchmarks/error_profile.csv`). `python benchmarks/make_results.py` turns them into [`benchmarks/results.md`](benchmarks/results.md) and `benchmarks/results.tex`, and rewrites every quoted number; CI runs it with `--check` and fails if a number copied into the text no longer matches its source.

## Citation

If you use `dsp-props`, please cite it with its DOI, [10.5281/zenodo.23437840](https://doi.org/10.5281/zenodo.23437840) (all versions; each release also has its own DOI on Zenodo), or with the metadata in [`CITATION.cff`](CITATION.cff) (GitHub's *Cite this repository* button).

## License

BSD-3-Clause, like NumPy and SciPy.
