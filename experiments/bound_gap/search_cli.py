"""Running the standalone split search binary on one saved node state."""

from pathlib import Path
import subprocess
import time


def run(argv, *, stdout_path, stderr_path, timeout=None):
    """Run argv with stdout and stderr written to files.

    A timeout kills the search and is returned as a status, not raised.
    """
    started = time.perf_counter()
    with open(stdout_path, "w") as out, open(stderr_path, "w") as err:
        try:
            code = subprocess.run([str(part) for part in argv], stdout=out, stderr=err,
                                  timeout=timeout).returncode
            status = "ok" if code == 0 else "error"
        except subprocess.TimeoutExpired:
            code, status = None, "timeout"
    return {"status": status, "exit_code": code, "wall_seconds": time.perf_counter() - started}


def search_argv(binary, graphs, stats, *, mode, pruning, constraints):
    """Command line of the standalone split search for one node."""
    argv = [
        str(binary), "--timing", "--mode", mode,
        "--lambda", repr(float(constraints["reg_lambda"])),
        "--gamma", repr(float(constraints["gamma"])),
        "--min-child-hessian", repr(float(constraints["min_child_hessian"])),
        "--min-child-size", str(constraints["min_child_size"]),
        "--max-pattern-edges", str(constraints["max_pattern_edges"]),
    ]
    if not pruning:
        argv.append("--no-prune")
    argv.extend(["--backend", "gaston"])
    argv.extend([str(graphs), str(stats)])
    return argv


def write_stats_file(path, active_ids, gradients, hessians):
    """Write one node state as ``graph_id<TAB>g<TAB>h`` lines.

    Seventeen significant digits round-trip a double exactly.
    """
    lines = [f"{graph_id}\t{gradients[graph_id]:.17g}\t{hessians[graph_id]:.17g}"
             for graph_id in active_ids]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(path)
