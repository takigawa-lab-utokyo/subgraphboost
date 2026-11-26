#!/usr/bin/env python3
"""Run the pruning on/off training grid of App. B.4 (resumable).

Repetition 0 records pattern visits and node logs and, for the depth given in
grid.json, captures node states for bound_gap/run.py.  Repetitions 1 to 3
are timing runs.  Within a repetition the two runs of a condition are started
back to back, in alternating order.  A run whose status.json says ok is
skipped; failed and timed-out runs are run again, and the script exits
with status 1 if any run is not ok.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
# argv: limit-in-bytes script args...  macOS rejects an address-space limit,
# so there the fit runs without one.
LAUNCHER = """
import os, resource, sys
limit = int(sys.argv[1])
try:
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
except (ValueError, OSError) as error:
    print(f"memory limit not set: {error}", file=sys.stderr)
os.execv(sys.executable, [sys.executable, *sys.argv[2:]])
"""


def tag(seed, edges, depth, pruning):
    return f"s{seed}-k{edges}-d{depth}-p{pruning}"


def jobs(grid, rep):
    out = []
    for edges in grid["max_pattern_edges"]:
        for depth in grid["max_depth"]:
            for seed in grid["subsample_seeds"]:
                for pruning in ((1, 0) if rep % 2 else (0, 1)):
                    capture = rep == 0 and pruning == 1 and depth == grid["capture"]["max_depth"]
                    out.append((seed, edges, depth, pruning, capture))
    return out


def run_one(grid, a, rep, seed, edges, depth, pruning, capture):
    run_dir = a.out / f"rep{rep}" / tag(seed, edges, depth, pruning)
    status_path = run_dir / "status.json"
    if status_path.exists():
        record = json.loads(status_path.read_text())
        if record["status"] == "ok":
            return record  # failed and timed-out runs are run again
    run_dir.mkdir(parents=True, exist_ok=True)
    # The memory cap is set by a small launcher that then execs fit.py:
    # preexec_fn is not safe in a process that runs threads.
    limit = int(grid["memory_gib"]) << 30
    argv = [
        sys.executable, "-c", LAUNCHER, str(limit), str(HERE / "fit.py"),
        "--data-dir", str(a.data_dir),
        "--subsample", str(a.subsample_dir / f"subsample-s{seed}.json"),
        "--max-pattern-edges", str(edges), "--max-depth", str(depth),
        "--pruning", str(pruning), "--rounds", str(grid["rounds"]),
        "--learning-rate", str(grid["learning_rate"]),
        "--reg-lambda", str(grid["reg_lambda"]), "--min-child-size", str(grid["min_child_size"]),
        "--cache-mb", str(grid["cache_mb"]),
        "--output", str(run_dir / "summary.json"),
        "--node-log", str(run_dir / "nodes.jsonl"),
        "--round-log", str(run_dir / "rounds.jsonl"),
    ]
    if a.library:
        argv += ["--library", str(a.library)]
    if capture:
        argv += ["--capture-rounds", ",".join(map(str, grid["capture"]["rounds"])),
                 "--capture-dir", str(run_dir / "states")]
    started = time.monotonic()
    with (run_dir / "stdout.txt").open("w") as out, (run_dir / "stderr.txt").open("w") as err:
        try:
            code = subprocess.run(argv, stdout=out, stderr=err,
                                  timeout=grid["timeout_seconds"]).returncode
            status = "ok" if code == 0 else "error"
        except subprocess.TimeoutExpired:
            status = "timeout"
    record = {"status": status, "wall_seconds": time.monotonic() - started, "rep": rep,
              "subsample_seed": seed, "max_pattern_edges": edges, "max_depth": depth,
              "pruning": pruning}
    status_path.write_text(json.dumps(record, sort_keys=True) + "\n")
    print(json.dumps(record), flush=True)
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--data-dir", type=Path, required=True)
    cli.add_argument("--subsample-dir", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--rep", type=int, required=True)
    cli.add_argument("--jobs", type=int, required=True)
    cli.add_argument("--grid", type=Path, default=HERE / "grid.json")
    cli.add_argument("--library", type=Path, default=None)
    a = cli.parse_args()
    grid = json.loads(a.grid.read_text())
    todo = jobs(grid, a.rep)
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        records = list(pool.map(lambda job: run_one(grid, a, a.rep, *job), todo))
    failed = [r for r in records if r["status"] != "ok"]
    print(f"{len(records)} runs, {len(failed)} not ok", flush=True)
    if failed:
        for r in failed:
            print("not ok:", tag(r["subsample_seed"], r["max_pattern_edges"], r["max_depth"],
                                 r["pruning"]), r["status"], file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
