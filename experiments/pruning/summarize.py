#!/usr/bin/env python3
"""Pruning comparison (Sec. 5.2, Fig. 1; App. B.4, Fig. 4) from run_grid.py output.

Pattern visits are deterministic and taken from repetition 0.  Training-time
ratios are the median, over repetitions 1 to 3, of the unpruned/pruned ratio
within a repetition.  Per condition (subsample seed, K, depth) the script also
checks that the pruned and unpruned runs fit identical trees and choose the
same split at every node.  Writes pairs.csv and, if Matplotlib is installed,
fig1_pruning.pdf and fig4_time_breakdown.pdf into --out.
"""

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

PHASES = ("time_enumeration", "time_counts", "time_bound",
          "time_evaluate", "time_prepare")
# Paper, Fig. 1 (Sec. 5.2 quotes K = 8): median over subsamples and depths of the visit reduction and
# the training speedup, per K.  App. B.4 also states that for K <= 3 half or more
# of the training time is spent outside split search, and that for K >= 5
# enumeration is the largest part of it, 58-69% without and 41-48% with pruning.
PAPER = {2: (1.38, 0.98), 3: (2.18, 1.05), 4: (3.67, 1.25), 5: (5.47, 1.60),
         6: (7.63, 2.18), 8: (13.81, 4.13)}


def load(run_dir):
    status = json.loads((run_dir / "status.json").read_text())
    if status["status"] != "ok":
        return None
    summary = json.loads((run_dir / "summary.json").read_text())
    totals = summary["totals"]
    return {"fit_seconds": summary["fit_wall_seconds"],
            "search_seconds": totals["search_wall_seconds"],
            "visited": int(totals["visited_patterns"]),
            "tree_sha256": summary["tree_sha256"],
            "score_sha256": summary["prediction_score_sha256"],
            **{k: totals[k] for k in PHASES}}


def nodes(run_dir):
    with (run_dir / "nodes.jsonl").open() as handle:
        return [json.loads(line) for line in handle]


def same_splits(on, off):
    if len(on) != len(off):
        return False
    for a, b in zip(on, off):
        if (a["round"], a["path"], a["best_pattern"], a["best_threshold"]) != \
           (b["round"], b["path"], b["best_pattern"], b["best_threshold"]):
            return False
        if abs((a["best_gain"] or 0) - (b["best_gain"] or 0)) > 1e-9 * (1 + abs(b["best_gain"] or 0)):
            return False
    return True


def pairs(root, grid, missing):
    """Rows of the conditions whose two repetition-0 runs are ok; the tags of
    the others are appended to missing."""
    rows = []
    for edges in grid["max_pattern_edges"]:
        for depth in grid["max_depth"]:
            for seed in grid["subsample_seeds"]:
                tag = f"s{seed}-k{edges}-d{depth}"
                runs = {(rep, p): load(root / f"rep{rep}" / f"{tag}-p{p}")
                        for rep in (0, 1, 2, 3) for p in (0, 1)
                        if (root / f"rep{rep}" / f"{tag}-p{p}" / "status.json").exists()}
                off, on = runs.get((0, 0)), runs.get((0, 1))
                if not (off and on):
                    missing.append(tag)
                    continue
                timed = [(runs[(r, 0)], runs[(r, 1)]) for r in (1, 2, 3)
                         if runs.get((r, 0)) and runs.get((r, 1))]
                row = {"subsample_seed": seed, "max_pattern_edges": edges, "max_depth": depth,
                       "visited_off": off["visited"], "visited_on": on["visited"],
                       "visited_ratio": off["visited"] / on["visited"],
                       "trees_identical": off["tree_sha256"] == on["tree_sha256"],
                       "scores_identical": off["score_sha256"] == on["score_sha256"],
                       "splits_identical": same_splits(nodes(root / "rep0" / f"{tag}-p1"),
                                                       nodes(root / "rep0" / f"{tag}-p0")),
                       "timing_reps": len(timed)}
                if timed:
                    row["time_ratio"] = statistics.median(a["fit_seconds"] / b["fit_seconds"]
                                                          for a, b in timed)
                    for arm, i in (("off", 0), ("on", 1)):
                        for key in ("fit_seconds", "search_seconds") + PHASES:
                            row[f"{key}_{arm}"] = statistics.median(t[i][key] for t in timed)
                rows.append(row)
    return rows


def figures(rows, grid, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker
    except ImportError:
        print("Matplotlib not installed; figures skipped")
        return
    sizes = grid["max_pattern_edges"]
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.65), constrained_layout=True)
    for ax, column, label in zip(axes, ("visited_ratio", "time_ratio"),
                                 ("Visit reduction (x)", "Speedup (x)")):
        for depth, marker in zip(grid["max_depth"], "os^"):
            values = [[r[column] for r in rows if r["max_pattern_edges"] == k
                       and r["max_depth"] == depth and column in r] for k in sizes]
            mid = [statistics.median(v) for v in values]
            err = [[m - min(v) for m, v in zip(mid, values)], [max(v) - m for m, v in zip(mid, values)]]
            ax.errorbar(sizes, mid, yerr=err, marker=marker, capsize=2, label=f"Depth {depth}")
        ax.axhline(1, color="grey", linewidth=0.8, linestyle="--")
        ax.set_xticks(sizes)
        ax.set_xlabel("Maximum pattern edges")
        ax.set_ylabel(label)
    axes[0].set_yscale("log")
    for axis in (axes[0].yaxis.set_major_formatter, axes[0].yaxis.set_minor_formatter):
        axis(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].legend(frameon=False)
    fig.savefig(out / "fig1_pruning.pdf")
    plt.close(fig)

    depth = grid["capture"]["max_depth"]
    parts = (("Enumeration", ("time_enumeration",)), ("Count vectors", ("time_counts",)),
             ("Bound", ("time_bound",)), ("Other split search", ("time_evaluate", "time_prepare")),
             ("Outside split search", None))
    fig, ax = plt.subplots(figsize=(5.6, 2.6), constrained_layout=True)
    width = 0.36
    for i, k in enumerate(sizes):
        sub = [r for r in rows if r["max_pattern_edges"] == k and r["max_depth"] == depth
               and "fit_seconds_off" in r]
        scale = statistics.fmean(r["fit_seconds_off"] for r in sub)
        for arm, shift in (("off", -width / 2 - 0.02), ("on", width / 2 + 0.02)):
            bottom = 0.0
            for j, (name, keys) in enumerate(parts):
                if keys is None:
                    value = statistics.fmean(r[f"fit_seconds_{arm}"] - r[f"search_seconds_{arm}"] for r in sub)
                else:
                    value = statistics.fmean(sum(r[f"{key}_{arm}"] for key in keys) for r in sub)
                ax.bar(i + shift, value / scale, width, bottom=bottom, color=f"C{j}",
                       label=name if i == 0 and arm == "off" else None)
                bottom += value / scale
            ax.text(i + shift, bottom + 0.02, "U" if arm == "off" else "P", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels(sizes)
    ax.set_xlabel("Maximum pattern edges")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Training time\n(unpruned = 1)")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(out / "fig4_time_breakdown.pdf")
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--runs", type=Path, required=True, help="--out of run_grid.py")
    cli.add_argument("--grid", type=Path, default=Path(__file__).resolve().parent / "grid.json")
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    grid = json.loads(a.grid.read_text())
    missing = []
    rows = pairs(a.runs, grid, missing)
    a.out.mkdir(parents=True, exist_ok=True)
    keys = []
    for row in rows:
        keys += [k for k in row if k not in keys]
    with (a.out / "pairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print("K   visit reduction (paper)   training speedup (paper)   conditions")
    for k in grid["max_pattern_edges"]:
        sub = [r for r in rows if r["max_pattern_edges"] == k]
        timed = [r["time_ratio"] for r in sub if "time_ratio" in r]
        visits = statistics.median(r["visited_ratio"] for r in sub) if sub else float("nan")
        speed = statistics.median(timed) if timed else float("nan")
        paper = PAPER.get(k, (float("nan"),) * 2)
        print(f"{k:<3} {visits:6.2f} ({paper[0]:5.2f})            {speed:5.2f} ({paper[1]:4.2f})"
              f"                {len(sub)}")
    # App. B.4: share of training time outside split search and in enumeration,
    # at the depth of Fig. 4, over the subsamples.
    depth = grid["capture"]["max_depth"]
    print(f"K   share of training time at depth {depth}: outside split search (U / P)"
          "   enumeration (U / P)")
    for k in grid["max_pattern_edges"]:
        sub = [r for r in rows if r["max_pattern_edges"] == k and r["max_depth"] == depth
               and "fit_seconds_off" in r]
        if not sub:
            continue
        share = {}
        for arm in ("off", "on"):
            fit = statistics.fmean(r[f"fit_seconds_{arm}"] for r in sub)
            share[arm] = (1 - statistics.fmean(r[f"search_seconds_{arm}"] for r in sub) / fit,
                          statistics.fmean(r[f"time_enumeration_{arm}"] for r in sub) / fit)
        print(f"{k:<3} {100 * share['off'][0]:5.1f}% / {100 * share['on'][0]:5.1f}%"
              f"                                  {100 * share['off'][1]:5.1f}% / "
              f"{100 * share['on'][1]:5.1f}%")
    bad = [r for r in rows if not (r["trees_identical"] and r["scores_identical"] and r["splits_identical"])]
    print(f"pruned and unpruned fits identical in {len(rows) - len(bad)} of {len(rows)} conditions")
    untimed = [r for r in rows if r["timing_reps"] < 3]
    if missing or untimed:
        print(f"incomplete: {len(missing)} conditions without both repetition-0 runs"
              f"{': ' + ', '.join(missing) if missing else ''}; "
              f"{len(untimed)} conditions with fewer than 3 timing repetitions; figures skipped")
    if bad:
        print("pruned and unpruned fits differ in", ", ".join(
            f"s{r['subsample_seed']}-k{r['max_pattern_edges']}-d{r['max_depth']}" for r in bad))
    if missing or untimed or bad:
        sys.exit(1)
    figures(rows, grid, a.out)


if __name__ == "__main__":
    main()
