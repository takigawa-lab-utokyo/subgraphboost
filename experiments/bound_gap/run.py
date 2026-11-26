#!/usr/bin/env python3
"""Bound gap on the nodes saved by pruning/run_grid.py (App. B.5).

Targets: every searched node of the captured rounds of each captured run
(pruning on, depth 4; every subsample seed and K of the grid).  Each node is
searched at the K of the run it came from.

Per node:
  1. an exhaustive search (--bound-tightness-dump) that writes one record per
     pattern (support bound B and attainable gains) to a dump file and counts
     the attainable gains above B;
  2. the ordinary pruned search on the same node, whose visited count and
     optimum are compared with the replay of the dump under the support bound
     (metrics.replay) and with the gain logged by the training run;
  3. metrics.analyse on the dump (replay with the attainable gains).  The dump is
     deleted afterwards unless --keep-dumps; the dump of a search that did not
     finish is always deleted.  The output of both searches is kept in --out/work
     only for a node that did not finish or fails a check.

Each result is one line of --out/results.jsonl.  On restart a node is skipped
when its last line there is ok and passes every consistency check.  The script exits with
status 1 if a node did not finish or fails a check, or if a captured run is
missing or not ok.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metrics as dump_metrics  # noqa: E402
import search_cli  # noqa: E402
import states as states_module  # noqa: E402


def discover(runs_rep0, grid, rounds):
    """[(seed, K, round, state, logged_row)] for every node saved in rounds, and
    the captured runs of the grid that are missing or did not finish."""
    nodes, missing = [], []
    depth = grid["capture"]["max_depth"]
    for edges in grid["max_pattern_edges"]:
        for seed in grid["subsample_seeds"]:
            run_dir = runs_rep0 / f"s{seed}-k{edges}-d{depth}-p1"
            status = run_dir / "status.json"
            paths = [run_dir / "states" / f"states-r{r}.json" for r in rounds]
            if (not status.exists() or json.loads(status.read_text())["status"] != "ok"
                    or not all(path.exists() for path in paths)):
                missing.append(run_dir.name)
                continue
            logged = {}
            for line in (run_dir / "nodes.jsonl").read_text().splitlines():
                row = json.loads(line)
                logged[(row["round"], row["path"])] = row
            for r, path in zip(rounds, paths):
                states, _ = states_module.read_states(path)
                for state in sorted(states, key=lambda s: (s.depth, s.node_path)):
                    nodes.append((seed, edges, r, state, logged[(r, state.node_path)]))
    return nodes, missing


def constraints(state, edges):
    saved = state.settings
    return {
        "reg_lambda": float(saved["reg_lambda"]),
        "gamma": float(saved["gamma"]),
        "min_child_hessian": float(saved["min_child_hessian"]),
        "min_child_size": int(saved["min_child_size"]),
        "max_pattern_edges": int(edges),
    }


def bound_violations(tightness):
    """Patterns whose attainable gain exceeds the support bound."""
    return int(tightness["inclusive_above_bound"]) + int(tightness["proper_above_bound"])


def exhaustive_search(settings, state, edges, work):
    corpus_size = int(state.inputs["corpus_size"])
    gradients, hessians = state.dense(corpus_size)
    tag = f"{state.state_id}.k{edges}"
    (work / "states").mkdir(parents=True, exist_ok=True)
    stats_path = search_cli.write_stats_file(
        work / "states" / f"{tag}.stats.tsv",
        state.active_ids, gradients, hessians)
    raw = work / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    stdout_path = raw / f"{tag}.stdout.json"
    stderr_path = raw / f"{tag}.stderr.txt"
    constraint = constraints(state, edges)
    argv = search_cli.search_argv(settings["binary"], settings["graphs"], stats_path,
                                  mode="count", pruning=False, constraints=constraint)
    argv[-2:-2] = ["--bound-tightness-dump", str(raw / f"{tag}.dump")]
    measured = search_cli.run(argv, stdout_path=stdout_path, stderr_path=stderr_path,
                              timeout=settings["timeout_seconds"])
    stats_path.unlink(missing_ok=True)
    record = {
        "state_id": state.state_id, "state_sha256": state.state_sha256,
        "round": state.round, "depth": state.depth, "node_path": state.node_path,
        "active_samples": len(state.active_ids), "max_pattern_edges": int(edges),
        "mode": "count", "constraints": constraint,
        "status": measured["status"], "exit_code": measured["exit_code"],
        "wall_seconds": measured["wall_seconds"],
        "stdout_file": stdout_path.name, "stderr_file": stderr_path.name,
    }
    if measured["status"] != "ok":
        return record
    try:
        report = json.loads(stdout_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        record.update({"status": "error", "parse_error": str(error)})
        return record
    tightness = report.get("bound_tightness")
    if not isinstance(tightness, dict):
        record.update({"status": "error", "parse_error": "search report omitted bound_tightness"})
        return record
    violations = bound_violations(tightness)
    if report.get("pruning") is not False:
        raise RuntimeError("--bound-tightness-dump unexpectedly enabled pruning")
    if int(report["bound_checks"]) != int(tightness["tightness_patterns"]):
        raise RuntimeError("--bound-tightness-dump pattern and bound-check counts disagree")
    record.update({
        "search_wall_seconds": float(report["search_wall_seconds"]),
        "visited_patterns": int(report["visited_patterns"]),
        "count_vectors_materialized": int(report["count_vectors_materialized"]),
        "bound_checks": int(report["bound_checks"]),
        "best_exists": bool(report["best_exists"]),
        "best_gain": float(report["best_gain"]),
        "best_pattern": report["best_pattern"],
        "best_threshold": int(report["best_threshold"]),
        "bound_violations": violations,
        "bound_tightness": tightness,
    })
    if violations:
        record["status"] = "invalid"
    return record


def pruned_search(settings, state, edges, work):
    corpus = int(state.inputs["corpus_size"])
    g, h = state.dense(corpus)
    tag = f"{state.state_id}.k{edges}"
    stats = search_cli.write_stats_file(work / f"{tag}.pruned.stats.tsv",
                                        state.active_ids, g, h)
    argv = search_cli.search_argv(settings["binary"], settings["graphs"], stats,
                                  mode="count", pruning=True,
                                  constraints=constraints(state, edges))
    out, err = work / f"{tag}.pruned.stdout.json", work / f"{tag}.pruned.stderr.txt"
    measured = search_cli.run(argv, stdout_path=out, stderr_path=err,
                              timeout=settings["timeout_seconds"])
    stats.unlink(missing_ok=True)
    if measured["status"] != "ok":
        return {"status": measured["status"]}
    report = json.loads(out.read_text())
    return {"status": "ok", "wall_seconds": measured["wall_seconds"],
            **{k: report.get(k) for k in (
                "visited_patterns", "count_vectors_materialized", "bound_checks",
                "pruned_bound_subtrees", "pruned_support_subtrees", "best_exists",
                "best_gain", "best_pattern", "best_threshold", "pruning", "mode")}}


def measure_node(settings, state, logged, edges, out_dir, keep_dumps):
    work = out_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    dump = work / "raw" / f"{state.state_id}.k{edges}.dump"
    record = None
    try:
        record = measure_dump(settings, state, logged, edges, work, dump)
    finally:
        # --keep-dumps keeps only complete dumps, those that were analysed.
        if not (keep_dumps and record and "replay" in record):
            dump.unlink(missing_ok=True)
    return record


def measure_dump(settings, state, logged, edges, work, dump):
    record = exhaustive_search(settings, state, edges, work)
    record["logged_best_gain"] = logged["best_gain"]
    record["logged_visited_patterns"] = logged["visited_patterns"]
    if record["status"] != "ok":
        return record
    metrics = dump_metrics.analyse(str(dump), record["bound_tightness"]["node_hopeless"])
    record["replay"] = metrics
    pruned = pruned_search(settings, state, edges, work)
    record["pruned_search"] = pruned
    if pruned["status"] != "ok":
        record["status"] = "pruned_search_" + pruned["status"]
    else:
        record["checks"] = {
            # The dump holds support-feasible patterns only; the pruned search's visited
            # count also includes the patterns cut by the support threshold.
            "replay_reached_plus_support_pruned_eq_pruned_visited":
                metrics["support"]["reached"] + pruned["pruned_support_subtrees"]
                == pruned["visited_patterns"],
            "pruned_visited_eq_training_visited":
                pruned["visited_patterns"] == logged["visited_patterns"],
            "replay_counted_eq_pruned_materialized":
                metrics["support"]["counted"] == pruned["count_vectors_materialized"],
            "exhaustive_gain_eq_pruned_gain":
                abs((record["best_gain"] or 0) - (pruned["best_gain"] or 0))
                <= 1e-9 * (1 + abs(pruned["best_gain"] or 0)),
            "exhaustive_gain_eq_training_gain":
                abs((record["best_gain"] or 0) - (logged["best_gain"] or 0))
                <= 1e-9 * (1 + abs(logged["best_gain"] or 0)),
        }
    return record


def read_latest(results_path):
    """The last record of each (node, K) in results.jsonl; a rerun appends."""
    latest = {}
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                latest[(row["state_id"], row["max_pattern_edges"])] = row
    return latest


def passed(row):
    return row["status"] == "ok" and bool(row.get("checks")) and all(row["checks"].values())


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--runs", type=Path, required=True, help="rep0 directory of pruning/run_grid.py")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--search-binary", type=Path, required=True, help="build/native/subgraph_split")
    cli.add_argument("--graphs", type=Path, required=True)
    cli.add_argument("--rounds", default="1,10,20,30")
    cli.add_argument("--timeout", type=float, default=3600.0, help="seconds per node")
    cli.add_argument("--jobs", type=int, required=True)
    cli.add_argument("--keep-dumps", action="store_true")
    cli.add_argument("--grid", type=Path, default=HERE.parent / "pruning" / "grid.json")
    a = cli.parse_args()
    settings = {"binary": a.search_binary, "graphs": a.graphs, "timeout_seconds": a.timeout}
    grid = json.loads(a.grid.read_text())
    nodes, missing = discover(a.runs, grid, [int(v) for v in a.rounds.split(",")])
    a.out.mkdir(parents=True, exist_ok=True)
    results_path = a.out / "results.jsonl"
    # As in summarize.py the last record of a node counts.  A node is done when
    # it finished and passed every consistency check; failed, timed-out,
    # unchecked and inconsistent nodes are run again.
    done = {key for key, row in read_latest(results_path).items() if passed(row)}
    lock = threading.Lock()
    writer = results_path.open("a", buffering=1)

    def run(node):
        seed, edges, round_number, state, logged = node
        try:
            record = measure_node(settings, state, logged, edges, a.out, a.keep_dumps)
        except Exception as error:  # written to results.jsonl, so it is not lost
            record = {"state_id": state.state_id, "max_pattern_edges": edges,
                      "status": "error", "exception": repr(error)}
        record.update(seed=seed, round=round_number)
        if passed(record):
            tag = f"{state.state_id}.k{edges}"
            work = a.out / "work"
            for path in (work / "raw" / f"{tag}.stdout.json", work / "raw" / f"{tag}.stderr.txt",
                         work / f"{tag}.pruned.stdout.json", work / f"{tag}.pruned.stderr.txt"):
                path.unlink(missing_ok=True)
            record.pop("stdout_file", None)
            record.pop("stderr_file", None)
        with lock:
            writer.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        print(json.dumps({k: record.get(k) for k in ("state_id", "status", "wall_seconds")}),
              flush=True)

    todo = [n for n in nodes if (n[3].state_id, n[1]) not in done]
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(run, todo))
    writer.close()
    print(f"{len(nodes)} nodes, {len(todo)} run now", flush=True)
    latest = read_latest(results_path)
    unfinished = [key for key in ((n[3].state_id, n[1]) for n in nodes)
                  if not (latest[key]["status"] == "ok" and latest[key].get("checks"))]
    failed = [key for key in latest if latest[key].get("checks")
              and not all(latest[key]["checks"].values())]
    if unfinished:
        print(f"{len(unfinished)} nodes did not finish; run again to retry them",
              file=sys.stderr)
    if failed:
        print(f"{len(failed)} nodes fail a consistency check", file=sys.stderr)
    if missing:
        # The nodes of the other runs are measured; these need pruning rerun first.
        print("captured runs missing or not ok (rerun 'reproduce.py pruning'):",
              ", ".join(missing), file=sys.stderr)
    if unfinished or failed or missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
