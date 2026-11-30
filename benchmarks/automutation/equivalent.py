"""The equivalence relation on the SciPy mutants that the structural relations let through (idea 1.1).

Usage (SciPy 1.18.1, pytest and dsp-props; cosmic-ray is not needed):
    python benchmarks/automutation/equivalent.py [--workers 4] [--limit N]

``run.py`` checked 701 mutants of ``resample``, ``resample_poly``, ``decimate`` and ``hilbert``.
This script takes the mutants that the declarations of ``dsp_tests/`` did not kill (``results.json``)
and checks the equivalence relation of the same declarations with a reference:

* ``documented``: a reference written from the documentation (``dsp_tests_reference/documented``),
  for ``resample``, ``decimate`` and ``hilbert``; the documentation does not define the output of
  ``resample_poly`` (the length of its default filter is not given);
* ``released``: the unmutated copy of SciPy 1.18.1 (``dsp_tests_reference/released``), the scenario
  of a refactoring checked against the previous release. A mutant that survives it gives the same
  values as the release on every drawn input.

Each mutant is a one-line change (the diff stored in ``results.json``), applied here without
cosmic-ray. Each suite runs like ``dsp_fast`` and then ``dsp_default`` in ``run.py`` (30 inputs, then
200 if the mutant survived, derandomized). The unmutated copy must pass both suites first. Results go
to ``equivalent.json``, read by ``benchmarks/make_results.py``.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
TARGET = HERE / "target"
TESTS = HERE / "dsp_tests_reference"
REFERENCES = ("documented", "released")
PYTEST = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "-p", "scipy_patch", "-k", "equivalence",
          "--dsp-props-derandomize", "--dsp-props-database", "none"]
PROFILES = (("fast", 120), ("default", 400))


def killed(outcome):
    return outcome in ("killed", "timeout")


def run_suite(reference, profile, timeout, workdir):
    cmd = PYTEST + [str(TESTS / reference), "--dsp-props-profile", profile]
    env = {**os.environ, "PYTHONPATH": str(workdir / "target")}
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True, timeout=timeout)
        code = proc.returncode
        outcome = "survived" if code == 0 else "killed" if code in (1, 2) else f"error {code}"
    except subprocess.TimeoutExpired:
        outcome = "timeout"
    return outcome, round(time.perf_counter() - t0, 1)


def check(reference, workdir):
    """``reference`` suite on the target in ``workdir``: fast, then default if the mutant survived."""
    outcome = "survived"
    for profile, timeout in PROFILES:
        outcome, seconds = run_suite(reference, profile, timeout, workdir)
        if outcome != "survived":
            return outcome, profile
    return outcome, None


def apply(mutant, workdir):
    """Write the target with the mutant's one-line change, and the unmutated release next to it."""
    lines = (TARGET / "scipy_subset.py").read_text().splitlines(keepends=True)
    header, old, new = mutant["diff"]
    assert header.startswith(f"@@ -{mutant['line']} ") and old[0] == "-" and new[0] == "+", mutant["diff"]
    i = mutant["line"] - 1
    assert lines[i].rstrip("\n") == old[1:], (lines[i], old)
    lines[i] = new[1:] + "\n"
    (workdir / "target" / "scipy_subset.py").write_text("".join(lines))


def setup(workdir):
    shutil.copytree(TARGET, workdir / "target")
    shutil.copy(TARGET / "scipy_subset.py", workdir / "target" / "scipy_released.py")


def summarise(rows):
    out = {}
    groups = {
        "dsp_survivors": rows,
        "reached_not_seen": [r for r in rows if r["group"] == "upstream_only_reached"],
        "upstream_only_not_reached": [r for r in rows if r["group"] == "upstream_only_not_reached"],
        "neither": [r for r in rows if r["group"] == "neither"],
    }
    for name, sel in groups.items():
        s = {"mutants": len(sel)}
        for ref in REFERENCES:
            s[ref] = sum(killed(r[ref]) for r in sel)
            s[ref + "_applicable"] = sum(r[ref] != "no reference" for r in sel)
        s["by_function"] = {}
        for fn in sorted({r["function"] for r in sel}):
            part = [r for r in sel if r["function"] == fn]
            s["by_function"][fn] = {"mutants": len(part), **{ref: sum(killed(r[ref]) for r in part)
                                                             for ref in REFERENCES}}
        out[name] = s
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="first N mutants only (a quick check)")
    parser.add_argument("--json", type=pathlib.Path, default=HERE / "equivalent.json")
    args = parser.parse_args()

    results = json.loads((HERE / "results.json").read_text())
    reached = set(json.loads((HERE / "lines_reached.json").read_text())["dsp_default"])
    todo = []
    for r in results["mutants"]:
        if not r["function"] or killed(r["dsp_default"]):
            continue
        if killed(r["upstream"]):
            group = "upstream_only_reached" if r["line"] in reached else "upstream_only_not_reached"
        else:
            group = "neither"
        todo.append({k: r[k] for k in ("id", "operator", "occurrence", "function", "line", "diff")} | {"group": group})
    todo = todo[: args.limit]

    with tempfile.TemporaryDirectory() as tmp:
        workdirs = []
        for i in range(args.workers):
            w = pathlib.Path(tmp) / f"w{i}"
            setup(w)
            workdirs.append(w)
        for ref in REFERENCES:  # the release must pass its own references, or every "kill" is noise
            outcome, _ = check(ref, workdirs[0])
            if outcome != "survived":
                sys.exit(f"the unmutated copy fails the {ref} references ({outcome})")
        print(f"{len(todo)} mutants, {args.workers} workers", flush=True)

        def work(mutant, workdir):
            apply(mutant, workdir)
            row = dict(mutant)
            for ref in REFERENCES:
                if ref == "documented" and mutant["function"] == "resample_poly":
                    row[ref], row[ref + "_profile"] = "no reference", None
                    continue
                row[ref], row[ref + "_profile"] = check(ref, workdir)
            return row

        rows = []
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
                    if len(rows) % 25 == 0:
                        print(f"  {len(rows)} checked", flush=True)
    rows.sort(key=lambda r: (r["function"], r["line"], r["operator"], r["occurrence"]))
    out = {"scipy": results["scipy"], "suites": {ref: " ".join(PYTEST[1:] + [f"dsp_tests_reference/{ref}"])
                                                 for ref in REFERENCES},
           "summary": summarise(rows), "mutants": rows}
    args.json.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["summary"], indent=1))
    survivors = collections.Counter((r["group"], r["function"]) for r in rows if not killed(r["released"]))
    print("survive the released reference:", dict(survivors))


if __name__ == "__main__":
    main()
