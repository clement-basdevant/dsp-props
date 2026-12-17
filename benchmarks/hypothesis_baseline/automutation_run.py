"""Hypothesis alone against the 701 SciPy mutants of the automatic mutation campaign.

Usage (SciPy 1.18.1, pytest, Hypothesis; neither cosmic-ray nor dsp-props is used by the tests):
    python benchmarks/hypothesis_baseline/automutation_run.py [--workers 4] [--limit N] [--options off]

Each mutant of ``benchmarks/automutation/results.json`` (a one-line diff) is applied to a private copy
of ``target/scipy_subset.py`` and checked by ``automutation/test_baseline.py``, the hand-written
Hypothesis tests of docs/hypothesis-baseline.md (200 inputs per test, derandomized). The unmutated
copy must pass first. A failing run, an import error or a timeout kills the mutant, as in ``run.py``.
Results go to ``automutation.json``: one row per mutant with the outcomes of SciPy's tests and of the
dsp-props declarations copied from ``results.json``, and the summary. ``--options off`` is the
ablation written after the run: the options stay at the values of the dsp-props declarations
(``automutation_options_off.json``).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
CAMPAIGN = HERE.parent / "automutation"
sys.path.insert(0, str(CAMPAIGN))

from equivalent import apply, setup  # noqa: E402
from run import killed  # noqa: E402

TESTS = HERE / "automutation"
PYTEST = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "-p", "scipy_patch",
          "-p", "no:dsp_props", str(TESTS)]
TIMEOUT = 120


def run_suite(workdir, options="on"):
    env = {**os.environ, "PYTHONPATH": str(workdir / "target"), "BASELINE_PROFILE": "baseline",
           "BASELINE_OPTIONS": options}
    t0 = time.perf_counter()
    try:
        code = subprocess.run(PYTEST, cwd=workdir, env=env, capture_output=True, text=True, timeout=TIMEOUT).returncode
        outcome = "survived" if code == 0 else "killed" if code in (1, 2) else f"error {code}"
    except subprocess.TimeoutExpired:
        outcome = "timeout"
    return outcome, round(time.perf_counter() - t0, 1)


def summary(rows):
    by = {}
    for r in rows:
        for key in (r["function"], "all"):
            s = by.setdefault(key, {"mutants": 0, "upstream": 0, "dsp": 0, "hypothesis": 0})
            up, dsp, hyp = killed(r["upstream"]), killed(r["dsp_default"]), killed(r["hypothesis"])
            s["mutants"] += 1
            s["upstream"] += up
            s["dsp"] += dsp
            s["hypothesis"] += hyp
            for name, hit in (("dsp_only_vs_hypothesis", dsp and not hyp), ("hypothesis_only_vs_dsp", hyp and not dsp),
                              ("dsp_and_hypothesis", dsp and hyp), ("hypothesis_or_upstream", hyp or up),
                              ("dsp_or_upstream", dsp or up), ("any", dsp or hyp or up),
                              ("dsp_only_vs_both", dsp and not hyp and not up)):
                s[name] = s.get(name, 0) + hit
    return by


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="first N mutants only (a quick check)")
    parser.add_argument("--options", choices=("on", "off"), default="on")
    parser.add_argument("--json", type=pathlib.Path)
    args = parser.parse_args()
    args.json = args.json or HERE / ("automutation.json" if args.options == "on" else "automutation_options_off.json")
    results = json.loads((CAMPAIGN / "results.json").read_text())
    todo = [r for r in results["mutants"] if r["function"]][: args.limit]
    t0 = time.perf_counter()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        workdirs = []
        for i in range(args.workers):
            w = pathlib.Path(tmp) / f"w{i}"
            setup(w)
            workdirs.append(w)
        outcome, _ = run_suite(workdirs[0], args.options)
        if outcome != "survived":
            sys.exit(f"the unmutated copy fails the baseline ({outcome})")

        def work(mutant, workdir):
            apply(mutant, workdir)
            row = {k: mutant[k] for k in ("id", "operator", "occurrence", "function", "line", "diff",
                                          "upstream", "dsp_default")}
            row["hypothesis"], row["hypothesis_seconds"] = run_suite(workdir, args.options)
            return row

        print(f"{len(todo)} mutants, {args.workers} workers", flush=True)
        free = list(workdirs)
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            futures, pending = {}, list(todo)
            while pending or futures:
                while pending and free:
                    w = free.pop()
                    futures[pool.submit(work, pending.pop(0), w)] = w
                done, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
                for f in done:
                    free.append(futures.pop(f))
                    rows.append(f.result())
                    if len(rows) % 50 == 0:
                        print(f"  {len(rows)} checked ({time.perf_counter() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda r: (r["function"], r["line"], r["operator"], r["occurrence"]))
    errors = sum(r["hypothesis"].startswith("error") for r in rows)
    out = {"scipy": results["scipy"], "suite": " ".join(PYTEST[1:]), "options": args.options, "errors": errors,
           "seconds": round(time.perf_counter() - t0), "summary": summary(rows), "mutants": rows}
    args.json.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["summary"]["all"], indent=1), "errors:", errors)


if __name__ == "__main__":
    main()
