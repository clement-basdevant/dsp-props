"""The rediscovery campaign's misses, checked again with the equivalence relation (idea 1.1).

Usage: python benchmarks/rediscovery_equivalent.py [--examples 200] [--seeds 0 1 2]

Runs the bugs of ``bugcorpus/corpus.py`` whose function has a reference in
``bugcorpus/references.py`` (today ``fht``, scipy#21668), on the faulty and the fixed release, with
the protocol and criterion of ``rediscovery.py``: a bug is rediscovered for a seed when a relation
fails on the faulty release and passes on the fixed one. The references were written after the
rediscovery run, so this is reported apart from it (``docs/rediscovery.md``). Results go to
``benchmarks/rediscovery_equivalent.json``.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmarks")]

from bugcorpus.corpus import BUGS  # noqa: E402
from bugcorpus.references import DECLARATIONS  # noqa: E402
from rediscovery import compare, run_version  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--json", type=pathlib.Path, default=ROOT / "benchmarks" / "rediscovery_equivalent.json")
    args = parser.parse_args()
    rows = []
    for bug in [b for b in BUGS if b.function in DECLARATIONS]:
        t0 = time.perf_counter()
        print(f"{bug.key}: {bug.title}", flush=True)
        v_bad, bad = run_version(bug, bug.faulty, args.examples, args.seeds, DECLARATIONS)
        v_good, good = run_version(bug, bug.fixed, args.examples, args.seeds, DECLARATIONS)
        seeds = compare(bad, good, args.seeds)
        found = sum(s["rediscovered"] for s in seeds)
        rows.append({"key": bug.key, "refs": list(bug.refs), "faulty_versions": v_bad, "fixed_versions": v_good,
                     "rediscovered_seeds": found, "seeds": seeds,
                     "seconds": round(time.perf_counter() - t0, 1), "faulty_runs": bad, "fixed_runs": good})
        print(f"  found {found}/{len(args.seeds)} ({rows[-1]['seconds']} s)", flush=True)
        for s in seeds:
            for key in ("faulty_only", "both", "fixed_only"):
                for e in s[key]:
                    print(f"    seed {s['seed']} {key}: {e['operator']} / {e['relation']}: {e['message'][:160]}")
    args.json.write_text(json.dumps({"examples": args.examples, "seeds": args.seeds, "bugs": rows},
                                    indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
