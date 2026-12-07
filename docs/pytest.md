# Running the checks with pytest

dsp-props installs a pytest plugin. A declared operator in a test module
becomes one pytest test per relation, with no test function to write:

```python
# tests/test_my_filters.py
import numpy as np
from scipy import signal
import dsp_props as dp

b, a = signal.butter(4, 0.2)

@dp.lti_filter(transfer=(b, a))
def my_lowpass(x):
    return signal.lfilter(b, a, x)

@dp.transform(inverse=np.fft.ifft, parseval=True)
def my_fft(x):
    return np.fft.fft(x)
```

```
$ pytest tests/test_my_filters.py -v
tests/test_my_filters.py::my_lowpass::linearity PASSED
tests/test_my_filters.py::my_lowpass::time-invariance PASSED
tests/test_my_filters.py::my_lowpass::causality PASSED
tests/test_my_filters.py::my_lowpass::transfer-function PASSED
tests/test_my_filters.py::my_fft::linearity PASSED
...
```

A failing relation reports its minimal counterexample. Here, a block
processor built on `scipy.signal.lfilter` with `zi`, on SciPy 1.18, which
mishandles empty blocks ([scipy/scipy#22571](https://github.com/scipy/scipy/issues/22571)):

```
FAILED tests/test_my_filters.py::streamed::block-invariance
streamed violates block invariance
  block invariance (cuts=[1, 1]): L2 error 2.120e-01 exceeds tolerance 6.384e-14 (N=2, ref norm 2.875e-01)
  minimal input: ([1, 1], (1, 1))
  full input:    (array([1., 1.]), [1, 1])
  first failure after 16 generated input(s)
```

## What is collected

In test modules (the files pytest collects, `test_*.py` by default):

- operators declared **in the module itself**, and dictionaries of them
  (`FILTERS = {"butter2": ..., "butter4": ...}` gives `FILTERS[butter2]::linearity`...);
- everything listed in a module-level `dsp_props_operators` (a list or a
  dictionary), for operators defined elsewhere:

```python
from mypackage.filters import lowpass, highpass
dsp_props_operators = [lowpass, highpass]
```

Imported operators are not collected otherwise, so a test module can import a
deliberately wrong operator to check that `dp.verify` rejects it. Run one
relation with its node id (`pytest "tests/test_my_filters.py::my_fft::parseval"`)
or with `-k parseval`. `-p no:dsp_props` turns the plugin off.

## Cost profiles

How many inputs each relation sees is set by a profile:

| Profile | Inputs per relation | Use |
| --- | --- | --- |
| `fast` | 30 | every commit; a few seconds per operator |
| `default` | 200 | the default of `dp.verify` and `dsp-props check` |
| `nightly` | 2000, then 20 long inputs (N up to 2^16) | scheduled bug hunts |

Choose it with `--dsp-props-profile` (pytest), `--profile` (`dsp-props check`),
`profile=` (`dp.verify`), `dp.set_profile`, or the `DSP_PROPS_PROFILE`
environment variable. An explicit `max_examples` (or `--examples`) wins over
the profile. Most of the hand-written mutants of the repository fail within
the first three inputs, so `fast` catches structural faults; faults that
need a particular length or a long signal (DC gain, aliasing) need `default`
or more.

### Long inputs (`nightly`)

After its 2000 inputs per relation, the `nightly` profile draws 20 more, of
lengths beyond the declaration's `max_n` and up to 2^16: 2^k ± 1 from 1023
to 65537, the largest primes below 2^13 and 2^16, and uniform values. They
reach the code paths of long signals (FFT plans, block sizes, indices that
overflow at 2^15) that 512 samples never do, for a few seconds per operator
on NumPy and SciPy code. A failure shrinks to the shortest long length that
fails, and the report marks the relations that also ran on long inputs:

```text
  FAIL parseval (+20 inputs up to N=65536)
       parseval: ||f(x)||/sqrt(32768) = 9.999847e-01 but ||x|| = 1.000000e+00 (N=32768)
       minimal input: signal(N=32768, max|x|=1, 1 non-zero)
```

Only declarations that leave `max_n` at its default get long inputs: an
explicit `max_n` is the longest input the operator accepts, in every
profile. Long white noise comes from a drawn seed, so a long counterexample
is replayed exactly but not read sample by sample. The convolution theorem
and the transfer function have no long inputs; see
[known blind spots](blind-spots.md). A custom profile sets the ceiling and
the count: `dp.verify(op, profile=dp.Profile("long", 200, long_max_n=2**18,
long_examples=50))`. An explicit `max_examples` replaces the profile, long
inputs included.

## Replaying past counterexamples

Failing inputs are saved in Hypothesis's example database,
`.hypothesis/examples` under the pytest root directory, and replayed first
on the next run, so a failure found once by a nightly run fails again at the
first input in every later run until it is fixed. Keep that directory between
CI runs, for example with a cache:

```yaml
- uses: actions/cache@v4
  with:
    path: .hypothesis
    key: hypothesis-${{ github.run_id }}
    restore-keys: hypothesis-
```

`--dsp-props-database DIR` moves the database, `--dsp-props-database none`
disables it. Hypothesis neither saves nor replays examples when inputs are
derandomized (`--dsp-props-derandomize`, `derandomize=True`) or seeded
(`seed=`). `dp.verify(..., database="dir")` and `dsp-props check --database dir`
use the same mechanism outside pytest.

## Regression tests from counterexamples

The example database replays past failures, but it lives outside version
control and Hypothesis only consults it when it runs. To keep a found bug as
an ordinary test, ask for regression tests. Here `Streamed` is a block processor that resets its `lfilter` state on an
empty block:

```
$ pytest tests/test_my_filters.py --dsp-props-regressions
Streamed violates block invariance
  block invariance (cuts=[1, 1]): L2 error 3.603e-01 exceeds tolerance 8.512e-14 (N=2, ref norm 3.834e-01)
  minimal input: ([1, 0], (1, 1))
  full input:    (array([1., 0.]), [1, 1])
  first failure after 21 generated input(s)
  regression test written: tests/test_regression_streamed.py::test_block_invariance_21acb26e
```

Each failure adds one plain test function to `test_regression_<operator>.py`,
next to the test module (or in `DIR` with `--dsp-props-regressions DIR`, or the
`dsp_props_regressions` ini key):

```python
# dsp-props operator: test_my_filters:Streamed
from test_my_filters import Streamed as OPERATOR


# block invariance (cuts=[1, 1]): L2 error 3.603e-01 exceeds tolerance 8.512e-14 (N=2, ref norm
# 3.834e-01)
# found by dsp-props 0.1.4 on 2026-11-18
def test_block_invariance_21acb26e():
    inputs = (np.array([1.0, 0.0], dtype=np.float64), [1, 1])
    replay(OPERATOR, "block invariance", inputs)
```

The test calls the relation once on the minimal input, without Hypothesis:
it fails as long as the bug is there, passes once it is fixed, and costs one
call. The input is written exactly (every float, NaN, infinity and `-0.0`
round-trips bit for bit), and a case is only written if replaying it from
its source fails, so a non-reproducible failure (hidden state, randomness)
gives no test. Running again adds only new counterexamples. Commit the file;
delete a test once it no longer guards anything.

The operator is imported by name when the generated file can import its
module (a test module in the same directory, a package), and loaded from its
file with `dsp_props.regression.load_operator` otherwise. Outside pytest,
`dsp-props check mypkg --regressions tests/` and
`dp.write_regression_tests(op, dp.verify(op, raise_on_failure=False), "tests/")`
write the same files.

## Options

| Command line | `ini` key | Default |
| --- | --- | --- |
| `--dsp-props-profile` | `dsp_props_profile` | `DSP_PROPS_PROFILE`, else `default` |
| `--dsp-props-derandomize` | `dsp_props_derandomize` | off |
| `--dsp-props-database` | `dsp_props_database` | `.hypothesis/examples` |
| `--dsp-props-tolerances FILE` | `dsp_props_tolerances` | `DSP_PROPS_TOLERANCES`, else none ([calibrated tolerances](tolerances.md#a-versioned-calibration-tolerancesjson)) |
| `--dsp-props-regressions [DIR]` | `dsp_props_regressions` (`same` or a directory) | off |
