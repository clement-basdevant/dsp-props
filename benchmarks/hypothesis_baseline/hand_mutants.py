"""Hypothesis alone against the 31 mutants of mutants/ (docs/hypothesis-baseline.md).

Usage: python benchmarks/hypothesis_baseline/hand_mutants.py [--json hand_mutants.json]

Each mutant and each reference of ``mutants/`` is a declared operator; the tests of ``hand_tests.py``
get the bare function (and its declared inverse, transfer function or rates) and never call dsp-props.
The references and the blind spots must pass, or every kill is noise. The dsp-props outcome is that of
``mutants/run_mutants.py`` (all 31 killed with 200 inputs).
"""

import argparse
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(HERE)]

from hand_tests import fft_tests, filter_tests, resampler_tests, run, streaming_tests  # noqa: E402

from mutants import ALL_MUTANTS, BLIND_SPOTS, REFERENCES  # noqa: E402


def tests_for(operator):
    spec = operator.__dsp_props__
    kind = type(spec).__name__
    if kind == "TransformSpec":
        return fft_tests(spec.func, spec.inverse, real=spec.kind == "rdft", ortho=spec.kind == "generic")
    if kind == "LTISpec":
        return filter_tests(spec.func, *(spec.transfer or ()))
    if kind == "MultirateSpec":
        return resampler_tests(spec.func, spec.up, spec.down)
    return streaming_tests(spec.make)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=pathlib.Path, default=HERE / "hand_mutants.json")
    args = parser.parse_args()
    false_alarms = {}
    for name, op in {**{f"reference {k}": v for k, v in REFERENCES.items()},
                     **{f"blind spot {k}": v for k, v in BLIND_SPOTS.items()}}.items():
        failed = run(tests_for(op))
        print(f"{name:<40} {'FALSE ALARM ' + ', '.join(failed) if failed else 'ok'}")
        if failed:
            false_alarms[name] = failed
    rows = []
    for name, op in ALL_MUTANTS.items():
        t0 = time.perf_counter()
        failed = run(tests_for(op))
        rows.append({"mutant": name, "killed": bool(failed), "tests": failed, "seconds": round(time.perf_counter() - t0, 2)})
        print(f"{'killed  ' if failed else 'SURVIVED'} {name:<36} {rows[-1]['seconds']:6.1f}s  {', '.join(failed)}")
    killed = sum(r["killed"] for r in rows)
    print(f"\nHypothesis alone: {killed}/{len(rows)}; false alarms: {len(false_alarms)}")
    args.json.write_text(json.dumps({"killed": killed, "total": len(rows), "false_alarms": false_alarms,
                                     "mutants": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
