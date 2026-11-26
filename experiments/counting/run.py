#!/usr/bin/env python3
"""Substructure counting (Table 1, Table 2): run the grid, select, print the table.

For each dataset (1 = Erdos-Renyi, 2 = random regular), target and mode, all
twelve configurations K in {3,4,5,6} x l in {1,5,20} are fitted; the one with
the lowest validation MSE is selected and its test error reported.  Finished
cells are not refitted.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DATASETS = {1: "Erdos-Renyi", 2: "random regular"}
TARGETS = ("triangle", "star")
MODES = ("presence", "count")
GRID = [(k, l) for k in (3, 4, 5, 6) for l in (1, 5, 20)]

# Paper, Table 2: normalized test MSE, normalized train MSE, K, l, round.
PAPER = {
    (1, "triangle", "presence"): (1.71e-1, 1.5e-1, 6, 5, 111),
    (1, "star", "presence"): (1.83e-1, 1.6e-1, 6, 1, 48),
    (2, "triangle", "presence"): (1.79e-1, 1.6e-1, 6, 1, 52),
    (2, "star", "presence"): (5.65e-1, 5.6e-1, 6, 1, 11),
    (1, "triangle", "count"): (6.53e-4, 7.6e-21, 3, 1, 150),
    (1, "star", "count"): (4.71e-4, 1.2e-7, 3, 1, 149),
    (2, "triangle", "count"): (1.11e-4, 1.6e-4, 3, 1, 14),
    (2, "star", "count"): (3.62e-5, 8.0e-8, 3, 1, 150),
}


def cell_name(dataset, target, mode, k, l):
    return f"d{dataset}-{target}-{mode}-k{k}-l{l}.json"


def fit(a, dataset, target, mode, k, l):
    output = a.out / cell_name(dataset, target, mode, k, l)
    if output.exists():
        return
    argv = [sys.executable, str(HERE / "fit.py"),
            "--data-dir", str(a.data_root / f"dataset{dataset}"),
            "--target", target, "--mode", mode,
            "--max-pattern-edges", str(k), "--min-child-size", str(l),
            "--output", str(output)]
    if a.cache_mb:
        argv += ["--cache-mb", str(a.cache_mb)]
    if a.library:
        argv += ["--library", str(a.library)]
    subprocess.run(argv, check=True)
    print("done", output.name, flush=True)


def summarize(out):
    lines = ["dataset         target    mode      test nMSE (paper)        train nMSE (paper)       K,l,round (paper)"]
    rows = []
    for (dataset, target, mode), paper in PAPER.items():
        cells = [json.loads((out / cell_name(dataset, target, mode, k, l)).read_text()) for k, l in GRID]
        best = min(cells, key=lambda c: (c["metrics"]["valid"]["mse"], c["max_pattern_edges"], c["min_child_size"]))
        variance = best["label_variance"]
        test = best["metrics"]["test"]["mse"] / variance
        train = best["metrics"]["train"]["mse"] / variance
        chosen = (best["max_pattern_edges"], best["min_child_size"], best["best_round"])
        rows.append({"dataset": dataset, "target": target, "mode": mode, "test_nmse": test,
                     "train_nmse": train, "max_pattern_edges": chosen[0], "min_child_size": chosen[1],
                     "round": chosen[2], "paper": dict(zip(("test_nmse", "train_nmse", "max_pattern_edges",
                                                             "min_child_size", "round"), paper))})
        lines.append(f"{DATASETS[dataset]:15} {target:9} {mode:9} {test:.2e} ({paper[0]:.2e})"
                     f"      {train:.1e} ({paper[1]:.1e})        {chosen} ({paper[2]}, {paper[3]}, {paper[4]})")
    (out / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("\n".join(lines))


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--data-root", type=Path, required=True, help="directory with dataset1/ and dataset2/")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=8)
    cli.add_argument("--cache-mb", type=int, default=None,
                     help="retained patterns per fit in MB (default: fit.py's)")
    cli.add_argument("--library", type=Path, default=None)
    a = cli.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cells = [(d, t, m, k, l) for d in DATASETS for t in TARGETS for m in MODES for k, l in GRID]
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(lambda cell: fit(a, *cell), cells))
    summarize(a.out)


if __name__ == "__main__":
    main()
