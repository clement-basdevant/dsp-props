"""Declarations that draw the options of the copied functions, on the mutants that the others let through (idea 1.3).

Usage (SciPy 1.18.1, pytest, coverage and dsp-props; cosmic-ray is not needed):
    python benchmarks/automutation/options.py [--workers 4] [--limit N]

``run.py`` checked 701 mutants of ``resample``, ``resample_poly``, ``decimate`` and ``hilbert`` with
declarations that call each function with its default options. This script takes the mutants those
declarations did not kill (``results.json``) and runs every relation of ``dsp_tests_options/``, whose
families draw the options too (``window``, ``domain`` and ``t`` of ``resample``; ``window``,
``padtype`` and ``cval`` of ``resample_poly``; a ``dlti`` filter, ``zero_phase`` and integer and
float16 inputs for ``decimate``), each with the relation its documentation gives.

As in ``multichannel.py``, each mutant is the one-line change stored in ``results.json``, the suite
runs with 30 inputs and then 200 if the mutant survived (derandomized), and the unmutated copy must
pass first. As in ``run.py``, a run that ends otherwise (a crash) is an error, not a kill. The script also
measures, with ``coverage`` on the unmutated copy, the lines that ``dsp_tests/`` and
``dsp_tests_options/`` execute together. Results go to ``options.json``, read by
``benchmarks/make_results.py``, with the kills of ``equivalent.json`` (the release as reference) and
``multichannel.json`` (``channels`` and ``axis``) next to them for the union.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from equivalent import apply, killed, setup  # noqa: E402

TESTS = HERE / "dsp_tests_options"
PYTEST = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "-p", "scipy_patch",
          "-W", "ignore", "--dsp-props-derandomize", "--dsp-props-database", "none"]
PROFILES = (("fast", 120), ("default", 400))
# The families that call each function: a mutant runs these only (decimate calls resample_poly for
# an FIR filter with zero_phase=True). No family draws an option of hilbert (it has only N and axis).
CALLERS = {"resample": "resample_window or resample_freq or resample_t",
           "resample_poly": "resample_poly or decimate", "decimate": "decimate", "hilbert": None}


def run_suite(profile, timeout, workdir, select=None):
    cmd = PYTEST + [str(TESTS), "--dsp-props-profile", profile] + (["-k", select] if select else [])
    env = {**os.environ, "PYTHONPATH": str(workdir / "target")}
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True, timeout=timeout)
        code = proc.returncode
        outcome = "survived" if code == 0 else "killed" if code in (1, 2) else f"error {code}"
    except subprocess.TimeoutExpired:
        outcome = "timeout"
    return outcome, round(time.perf_counter() - t0, 1)


def check(workdir, function=None):
    """The options suite on the target in ``workdir``: fast, then default if the mutant survived.

    With ``function``, only the families that call it (``CALLERS``); none for ``hilbert``.
    """
    select = CALLERS[function] if function else None
    if function and select is None:
        return "no family", None
    outcome = "survived"
    for profile, timeout in PROFILES:
        outcome, _ = run_suite(profile, timeout, workdir, select)
        if outcome != "survived":
            return outcome, profile
    return outcome, None


def lines_reached(workdir):
    """Lines of the unmutated copy executed by ``dsp_tests/`` and the options declarations (default profile)."""
    data = workdir / ".coverage.options"
    env = {"PYTHONPATH": str(workdir / "target"), "PATH": "/usr/bin:/bin", "COVERAGE_FILE": str(data)}
    args = ["-q", "-p", "no:cacheprovider", "-p", "scipy_patch", str(HERE / "dsp_tests"), str(TESTS),
            "--dsp-props-profile", "default", "--dsp-props-derandomize", "--dsp-props-database", "none"]
    subprocess.run([sys.executable, "-m", "coverage", "run", "--include", "*/scipy_subset.py", "-m", "pytest",
                    *args], cwd=workdir, env=env, capture_output=True, check=False)
    report = workdir / "options.json"
    subprocess.run([sys.executable, "-m", "coverage", "json", "-o", str(report)], cwd=workdir, env=env,
                   capture_output=True, check=True)
    (info,) = json.loads(report.read_text())["files"].values()
    return sorted(info["executed_lines"])


def others():
    """Ids of the mutants killed by the release as reference (equivalent.json) and by channels and axis."""
    equivalent = json.loads((HERE / "equivalent.json").read_text())
    multichannel = json.loads((HERE / "multichannel.json").read_text())
    released = {r["id"] for r in equivalent["mutants"] if killed(r["released"])}
    nd = {r["id"] for r in multichannel["mutants"] if killed(r["multichannel"])}
    return released, nd


def summarise(rows, reached_opt, released, nd):
    out = {}
    groups = {
        "dsp_survivors": rows,
        "reached_not_seen": [r for r in rows if r["group"] == "upstream_only_reached"],
        "upstream_only_not_reached": [r for r in rows if r["group"] == "upstream_only_not_reached"],
        "neither": [r for r in rows if r["group"] == "neither"],
    }
    for name, sel in groups.items():
        s = {
            "mutants": len(sel),
            "reached_options": sum(r["line"] in reached_opt for r in sel),
            "options": sum(killed(r["options"]) for r in sel),
            # with the n-D declarations (multichannel.json) and the release as reference (equivalent.json)
            "with_nd": sum(killed(r["options"]) or r["id"] in nd for r in sel),
            "with_nd_released": sum(killed(r["options"]) or r["id"] in nd or r["id"] in released for r in sel),
        }
        s["by_function"] = {}
        for fn in sorted({r["function"] for r in sel}):
            part = [r for r in sel if r["function"] == fn]
            s["by_function"][fn] = {"mutants": len(part), "options": sum(killed(r["options"]) for r in part)}
        out[name] = s
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="first N mutants only (a quick check)")
    parser.add_argument("--json", type=pathlib.Path, default=HERE / "options.json")
    parser.add_argument("--lines-only", action="store_true",
                        help="measure the lines reached again and update the summary of an existing --json")
    args = parser.parse_args()
    if args.lines_only:
        out = json.loads(args.json.read_text())
        released, nd = others()
        with tempfile.TemporaryDirectory() as tmp:
            w = pathlib.Path(tmp) / "w"
            setup(w)
            reached_opt = lines_reached(w)
        out["totals"]["lines_options"] = len(reached_opt)
        out["lines_reached_options"] = reached_opt
        out["summary"] = summarise(out["mutants"], set(reached_opt), released, nd)
        args.json.write_text(json.dumps(out, indent=1) + "\n")
        print(f"{len(reached_opt)} lines reached")
        return

    results = json.loads((HERE / "results.json").read_text())
    reached = set(json.loads((HERE / "lines_reached.json").read_text())["dsp_default"])
    released, nd = others()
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
        outcome, _ = check(workdirs[0])  # the release must pass, or every "kill" is noise
        if outcome != "survived":
            sys.exit(f"the unmutated copy fails the options declarations ({outcome})")
        reached_opt = lines_reached(workdirs[0])
        print(f"{len(reached_opt)} lines reached by the default and options declarations; "
              f"{len(todo)} mutants, {args.workers} workers", flush=True)

        def work(mutant, workdir):
            apply(mutant, workdir)
            row = dict(mutant)
            row["options"], row["options_profile"] = check(workdir, mutant["function"])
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
    totals = {"mutants": sum(1 for r in results["mutants"] if r["function"]), "lines_options": len(reached_opt)}
    out = {"scipy": results["scipy"], "suite": " ".join(PYTEST[1:] + ["dsp_tests_options"]), "totals": totals,
           "lines_reached_options": reached_opt, "summary": summarise(rows, set(reached_opt), released, nd),
           "mutants": rows}
    args.json.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["summary"], indent=1))
    kills = collections.Counter((r["group"], r["function"]) for r in rows if killed(r["options"]))
    print("killed by the options declarations:", dict(kills))


if __name__ == "__main__":
    main()
