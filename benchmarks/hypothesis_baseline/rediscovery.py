"""Hypothesis alone against the historical bugs of the rediscovery campaign (docs/hypothesis-baseline.md).

Usage: python benchmarks/hypothesis_baseline/rediscovery.py [--seeds 0 1 2] [--only KEY] [--fixed-only]

For each bug of ``benchmarks/bugcorpus/corpus.py``, the tests of ``rediscovery_tests.py`` run on the
last release with the bug and on the first that fixes it (the environments of ``rediscovery.py``,
built with ``uv``), 200 inputs, one Hypothesis seed per run. As in ``rediscovery.py``, a bug is
rediscovered on a seed when a test fails on the faulty release and passes on the fixed one.
``--fixed-only`` runs the fixed releases alone (the false-alarm check of the protocol).
The dsp-props outcome is copied from ``benchmarks/rediscovery.json``. Linux or macOS (the
environments are virtualenvs with ``bin/python``).
"""

import argparse
import json
import pathlib
import sys
import time

from hypothesis import seed

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmarks"), str(HERE)]

from bugcorpus.corpus import BUGS  # noqa: E402
from bugcorpus.remote import Remote  # noqa: E402
from rediscovery import SETUP  # noqa: E402
from rediscovery_tests import TESTS  # noqa: E402


def run_version(bug, env, seeds):
    """Failing tests per seed: {test name: message}."""
    with Remote(env, SETUP[bug.library]) as remote:
        tests = TESTS[bug.function](remote)
        out = []
        for s in seeds:
            failed = {}
            for test in tests:
                try:
                    seed(s)(test)()
                except Exception as exc:  # noqa: BLE001 - a crash is a failing test too
                    failed[test.__name__] = f"{type(exc).__name__}: {str(exc)[:300]}"
            out.append(failed)
        return remote.versions, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--only")
    parser.add_argument("--fixed-only", action="store_true")
    parser.add_argument("--json", type=pathlib.Path, default=HERE / "rediscovery.json")
    args = parser.parse_args()
    dsp = {b["key"]: b for b in json.loads((ROOT / "benchmarks" / "rediscovery.json").read_text())["bugs"]}
    rows = []
    for bug in BUGS:
        if args.only and args.only not in bug.key:
            continue
        t0 = time.perf_counter()
        v_good, good = run_version(bug, bug.fixed, args.seeds)
        if args.fixed_only:
            print(f"{bug.key:<32} fixed release: {[sorted(g) for g in good]}", flush=True)
            continue
        v_bad, bad = run_version(bug, bug.faulty, args.seeds)
        per_seed = [{"seed": s, "faulty_only": sorted(set(b) - set(g)), "both": sorted(set(b) & set(g)),
                     "fixed_only": sorted(set(g) - set(b)), "messages": b}
                    for s, b, g in zip(args.seeds, bad, good)]
        found = sum(bool(p["faulty_only"]) for p in per_seed)
        rows.append({"key": bug.key, "function": bug.function, "ours": bug.ours, "faulty_versions": v_bad,
                     "fixed_versions": v_good, "rediscovered_seeds": found,
                     "dsp_rediscovered_seeds": dsp[bug.key]["rediscovered_seeds"],
                     "seconds": round(time.perf_counter() - t0, 1), "seeds": per_seed})
        print(f"{bug.key:<32} hypothesis {found}/{len(args.seeds)}  dsp-props "
              f"{dsp[bug.key]['rediscovered_seeds']}/3  {rows[-1]['seconds']} s  "
              f"{[p['faulty_only'] for p in per_seed]} both={[p['both'] for p in per_seed]}", flush=True)
    if args.fixed_only:
        return
    previous = json.loads(args.json.read_text())["bugs"] if args.only and args.json.exists() else []
    merged = {r["key"]: r for r in previous} | {r["key"]: r for r in rows}
    ordered = [merged[b.key] for b in BUGS if b.key in merged]
    args.json.write_text(json.dumps({"seeds": args.seeds, "examples": 200, "bugs": ordered}, indent=1, default=str) + "\n")
    counted = [r for r in ordered if not r["ours"]]
    print(f"\nHypothesis alone: {sum(r['rediscovered_seeds'] > 0 for r in counted)}/{len(counted)}; "
          f"dsp-props: {sum(r['dsp_rediscovered_seeds'] > 0 for r in counted)}/{len(counted)} (our own report excluded)")


if __name__ == "__main__":
    main()
