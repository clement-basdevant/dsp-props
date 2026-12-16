"""Hypothesis alone against the precision mutants of benchmarks/precision_mutants.py.

Usage: python benchmarks/hypothesis_baseline/precision.py [--seeds 3] [--json precision.json]

The graded families keep 53 - bits significand bits somewhere in the computation; the measured loss
of each level (in eps) is read from ``benchmarks/precision_mutants.json``, which also holds the
dsp-props outcome with its default tolerance. The tests are those of ``hand_tests.py`` (fixed
tolerance ``rtol=1e-7, atol=1e-9``), with 200 inputs and one Hypothesis seed per run.
"""

import argparse
import json
import pathlib
import sys

from hypothesis import seed, settings

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(HERE)]

import hand_tests  # noqa: E402
from hand_mutants import tests_for  # noqa: E402

from mutants import precision_mutants as pm  # noqa: E402


def caught_on(declared, seeds):
    """Number of seeds on which a test fails."""
    hand_tests.SETTINGS = settings(max_examples=200, database=None, deadline=None)
    count = 0
    for s in range(seeds):
        count += bool(hand_tests.run([seed(s)(t) for t in tests_for(declared)]))
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--json", type=pathlib.Path, default=HERE / "precision.json")
    args = parser.parse_args()
    dsp = json.loads((ROOT / "benchmarks" / "precision_mutants.json").read_text())
    out = {"seeds": args.seeds, "graded": {}, "threshold": {}, "realistic": {}}
    for family, make in pm.GRADED.items():
        rows = []
        for level in dsp["graded"][family]:
            n = caught_on(make(level["bits"]), args.seeds)
            rows.append({"bits": level["bits"], "loss_eps": level["loss_eps"], "hypothesis_seeds_failing": n,
                         "dsp_seeds_failing": level["seeds_failing"]})
            print(f"{family:<22} {level['bits']:3d} bits {level['loss_eps']:10.3g} eps  "
                  f"hypothesis {n}/{args.seeds}  dsp-props {level['seeds_failing']}/{dsp['seeds']}", flush=True)
        out["graded"][family] = rows
        first = None
        for r in reversed(rows):
            if r["hypothesis_seeds_failing"] != args.seeds:
                break
            first = r
        out["threshold"][family] = {"hypothesis_caught_from_loss_eps": first and first["loss_eps"],
                                    "hypothesis_caught_from_bits": first and first["bits"],
                                    "dsp_caught_from_loss_eps": dsp["threshold"][family]["caught_from_loss_eps"],
                                    "dsp_caught_from_bits": dsp["threshold"][family]["caught_from_bits"]}
    for name, declared in pm.REALISTIC.items():
        n = caught_on(declared, args.seeds)
        out["realistic"][name] = {"loss_eps": dsp["realistic"][name]["loss_eps"], "hypothesis_seeds_failing": n,
                                  "dsp_seeds_failing": dsp["realistic"][name]["seeds_failing"]}
        print(f"{name:<34} {dsp['realistic'][name]['loss_eps']:10.3g} eps  hypothesis {n}/{args.seeds}  "
              f"dsp-props {dsp['realistic'][name]['seeds_failing']}/{dsp['seeds']}", flush=True)
    args.json.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["threshold"], indent=1))


if __name__ == "__main__":
    main()
