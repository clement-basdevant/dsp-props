"""The channels and axis relations on the SciPy mutants that the 1-D declarations let through (idea 1.2).

Usage (SciPy 1.18.1, pytest, coverage and dsp-props; cosmic-ray is not needed):
    python benchmarks/automutation/multichannel.py [--workers 4] [--limit N]

``run.py`` checked 701 mutants of ``resample``, ``resample_poly``, ``decimate`` and ``hilbert`` with
declarations that draw 1-D signals only. This script takes the mutants those declarations did not
kill (``results.json``) and checks the two relations for n-D inputs, ``channels`` and ``axis``, of
the same declarations with the documented default axis declared (``dsp_tests_nd/``). The other
relations are those of ``dsp_tests/`` and draw the same 1-D inputs, so they are not run again.

As in ``equivalent.py``, each mutant is the one-line change stored in ``results.json``, the suite
runs with 30 inputs and then 200 if the mutant survived (derandomized), and the unmutated copy must
pass first. The script also measures, with ``coverage`` on the unmutated copy, the lines that the
n-D declarations execute (``dsp_tests/`` and ``dsp_tests_nd/`` together). Results go to
``multichannel.json``, read by ``benchmarks/make_results.py``.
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

TESTS = HERE / "dsp_tests_nd"
PYTEST = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "-p", "scipy_patch",
          "-k", "channels or axis", "--dsp-props-derandomize", "--dsp-props-database", "none"]
PROFILES = (("fast", 120), ("default", 400))


def run_suite(profile, timeout, workdir):
    cmd = PYTEST + [str(TESTS), "--dsp-props-profile", profile]
    env = {**os.environ, "PYTHONPATH": str(workdir / "target")}
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True, timeout=timeout)
        code = proc.returncode
        outcome = "survived" if code == 0 else "killed" if code in (1, 2) else f"error {code}"
    except subprocess.TimeoutExpired:
        outcome = "timeout"
    return outcome, round(time.perf_counter() - t0, 1)


def check(workdir):
    """The n-D suite on the target in ``workdir``: fast, then default if the mutant survived."""
    outcome = "survived"
    for profile, timeout in PROFILES:
        outcome, _ = run_suite(profile, timeout, workdir)
        if outcome != "survived":
            return outcome, profile
    return outcome, None


def lines_reached(workdir):
    """Lines of the unmutated copy executed by the 1-D and n-D declarations together (default profile)."""
    data = workdir / ".coverage.nd"
    env = {"PYTHONPATH": str(workdir / "target"), "PATH": "/usr/bin:/bin", "COVERAGE_FILE": str(data)}
    args = ["-q", "-p", "no:cacheprovider", "-p", "scipy_patch", str(HERE / "dsp_tests"), str(TESTS),
            "--dsp-props-profile", "default", "--dsp-props-derandomize", "--dsp-props-database", "none"]
    subprocess.run([sys.executable, "-m", "coverage", "run", "--include", "*/scipy_subset.py", "-m", "pytest",
                    *args], cwd=workdir, env=env, capture_output=True, check=False)
    report = workdir / "nd.json"
    subprocess.run([sys.executable, "-m", "coverage", "json", "-o", str(report)], cwd=workdir, env=env,
                   capture_output=True, check=True)
    (info,) = json.loads(report.read_text())["files"].values()
    return sorted(info["executed_lines"])


def summarise(rows, reached_nd, released):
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
            "reached_nd": sum(r["line"] in reached_nd for r in sel),
            "multichannel": sum(killed(r["multichannel"]) for r in sel),
            # with the released SciPy as reference too (equivalent.json): either kills
            "with_released": sum(killed(r["multichannel"]) or r["id"] in released for r in sel),
        }
        s["by_function"] = {}
        for fn in sorted({r["function"] for r in sel}):
            part = [r for r in sel if r["function"] == fn]
            s["by_function"][fn] = {"mutants": len(part), "multichannel": sum(killed(r["multichannel"]) for r in part)}
        out[name] = s
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="first N mutants only (a quick check)")
    parser.add_argument("--json", type=pathlib.Path, default=HERE / "multichannel.json")
    parser.add_argument("--lines-only", action="store_true",
                        help="measure the lines reached again and update the summary of an existing --json")
    args = parser.parse_args()
    if args.lines_only:
        out = json.loads(args.json.read_text())
        equivalent = json.loads((HERE / "equivalent.json").read_text())
        released = {r["id"] for r in equivalent["mutants"] if killed(r["released"])}
        with tempfile.TemporaryDirectory() as tmp:
            w = pathlib.Path(tmp) / "w"
            setup(w)
            reached_nd = lines_reached(w)
        out["totals"]["lines_nd"] = len(reached_nd)
        out["lines_reached_nd"] = reached_nd
        out["summary"] = summarise(out["mutants"], set(reached_nd), released)
        args.json.write_text(json.dumps(out, indent=1) + "\n")
        print(f"{len(reached_nd)} lines reached")
        return

    results = json.loads((HERE / "results.json").read_text())
    reached = set(json.loads((HERE / "lines_reached.json").read_text())["dsp_default"])
    equivalent = json.loads((HERE / "equivalent.json").read_text())
    released = {r["id"] for r in equivalent["mutants"] if killed(r["released"])}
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
            sys.exit(f"the unmutated copy fails the n-D declarations ({outcome})")
        reached_nd = lines_reached(workdirs[0])
        print(f"{len(reached_nd)} lines reached by the 1-D and n-D declarations; "
              f"{len(todo)} mutants, {args.workers} workers", flush=True)

        def work(mutant, workdir):
            apply(mutant, workdir)
            row = dict(mutant)
            row["multichannel"], row["multichannel_profile"] = check(workdir)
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
    totals = {"mutants": sum(1 for r in results["mutants"] if r["function"]), "lines_nd": len(reached_nd)}
    out = {"scipy": results["scipy"], "suite": " ".join(PYTEST[1:] + ["dsp_tests_nd"]), "totals": totals,
           "lines_reached_nd": reached_nd, "summary": summarise(rows, set(reached_nd), released), "mutants": rows}
    args.json.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["summary"], indent=1))
    kills = collections.Counter((r["group"], r["function"]) for r in rows if killed(r["multichannel"]))
    print("killed by the n-D relations:", dict(kills))


if __name__ == "__main__":
    main()
