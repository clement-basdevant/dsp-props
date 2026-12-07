"""Rerun the dsp-props side of ``run.py`` on the current library, without cosmic-ray (idea 1.6).

Usage (SciPy 1.18.1, pytest and dsp-props):
    python benchmarks/automutation/rerun.py [--workers 4] [--limit N] [--json rerun.json]

``run.py`` stored each of the 701 mutants as a one-line diff, with the outcome of SciPy's own tests
(``upstream``) and of the declarations of ``dsp_tests/`` (``dsp_fast``, then ``dsp_default`` for a
mutant that survived 30 inputs). SciPy's tests do not depend on dsp-props, so this script keeps their
outcome and reruns only ``dsp_fast`` and ``dsp_default``, with the same commands, on the library as it
is now. The declarations of ``dsp_tests/`` are those of the campaign, unchanged: a change of score
comes from the library (relations, generators, tolerances), not from the declarations.

Results go to ``rerun.json``: the new outcomes, the summary in the format of ``results.json``, and
the mutants whose outcome changed. ``--write-results`` also replaces the dsp-props outcomes in
``results.json`` (the survivors read by ``equivalent.py``, ``multichannel.py`` and ``options.py``).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from equivalent import apply, setup  # noqa: E402
from run import killed, run_suite, summary  # noqa: E402


def check(mutant, workdir):
    apply(mutant, workdir)
    row = {k: mutant[k] for k in ("id", "operator", "occurrence", "function", "line", "diff", "upstream")}
    row["dsp_fast"], row["dsp_fast_seconds"] = run_suite("dsp_fast", workdir)
    if row["dsp_fast"] == "survived":
        row["dsp_default"], row["dsp_default_seconds"] = run_suite("dsp_default", workdir)
    else:
        row["dsp_default"] = row["dsp_fast"]
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="first N mutants only (a quick check)")
    parser.add_argument("--json", type=pathlib.Path, default=HERE / "rerun.json")
    parser.add_argument("--write-results", action="store_true",
                        help="replace the dsp-props outcomes of results.json with the new ones")
    args = parser.parse_args()
    previous = json.loads((HERE / "results.json").read_text())
    todo = previous["mutants"][: args.limit]
    t0 = time.perf_counter()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        workdirs = []
        for i in range(args.workers):
            w = pathlib.Path(tmp) / f"w{i}"
            setup(w)
            workdirs.append(w)
        # the unmutated copy must pass first, as in the other scripts
        for suite in ("dsp_fast", "dsp_default"):
            outcome, _ = run_suite(suite, workdirs[0])
            assert outcome == "survived", f"unmutated copy: {suite} {outcome}"
        free = list(workdirs)
        print(f"{len(todo)} mutants, {args.workers} workers", flush=True)
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            futures, pending = {}, list(todo)
            while pending or futures:
                while pending and free:
                    w = free.pop()
                    futures[pool.submit(check, pending.pop(0), w)] = w
                done, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
                for f in done:
                    free.append(futures.pop(f))
                    rows.append(f.result())
                    if len(rows) % 25 == 0:
                        print(f"  {len(rows)} checked ({time.perf_counter() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda r: (r["function"] or "", r["line"], r["operator"], r["occurrence"]))
    before = {(m["operator"], m["occurrence"]): m for m in todo}
    changed = [{"operator": r["operator"], "occurrence": r["occurrence"], "function": r["function"],
                "line": r["line"], "diff": r["diff"],
                "before": before[(r["operator"], r["occurrence"])]["dsp_default"], "after": r["dsp_default"]}
               for r in rows
               if killed(r["dsp_default"]) != killed(before[(r["operator"], r["occurrence"])]["dsp_default"])]
    errors = [r for r in rows if r["dsp_default"].startswith("error")]
    result = {"scipy": previous["scipy"], "summary": summary(rows), "previous_summary": summary(todo),
              "changed": changed, "errors": len(errors), "seconds": round(time.perf_counter() - t0),
              "mutants": rows}
    args.json.write_text(json.dumps(result, indent=1) + "\n")
    print(f"changed: {len(changed)}, errors: {len(errors)}")
    for c in changed:
        print(f"  {c['function']}:{c['line']} {c['before']} -> {c['after']}  {c['diff'][1:]}")
    for key in ("all",):
        print("before", result["previous_summary"][key])
        print("now   ", result["summary"][key])
    if args.write_results and not args.limit:
        new = {(r["operator"], r["occurrence"]): r for r in rows}
        for m in previous["mutants"]:
            r = new[(m["operator"], m["occurrence"])]
            for k in ("dsp_fast", "dsp_fast_seconds", "dsp_default", "dsp_default_seconds"):
                if k in r:
                    m[k] = r[k]
                else:
                    m.pop(k, None)
        previous["summary"] = summary(previous["mutants"])
        (HERE / "results.json").write_text(json.dumps(previous, indent=1) + "\n")


if __name__ == "__main__":
    main()
