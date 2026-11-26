#!/usr/bin/env python3
"""ogbg-molhiv (Tables 3 and 4) from the selected configurations.

For each configuration in configs/ (one per mode and sampler seed, chosen by
tune.py), the five inner folds are fitted for 100 rounds; the round that
maximizes the mean fold ROC-AUC is the configuration's CV value and round.
The model is then refitted on the whole official training split for that many
rounds and evaluated on the official test split.  A finished fit is reused
only if it was made with the same configuration, fold and rounds; a fit made
with other settings stops the run, so --out must be cleared or changed.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
FOLDS = 5
CV_ROUNDS = 100
# Paper, Table 3: CV, train, test ROC-AUC (%) and refit rounds.
PAPER = {
    "presence-seed0": (80.37, 94.44, 77.05, 94), "presence-seed1": (80.46, 93.84, 78.35, 88),
    "presence-seed2": (80.20, 91.29, 75.93, 97), "presence-seed3": (79.99, 92.55, 75.85, 99),
    "presence-seed4": (80.07, 91.96, 73.91, 100),
    "count-seed0": (80.55, 93.73, 75.85, 100), "count-seed1": (79.99, 91.26, 75.80, 97),
    "count-seed2": (80.11, 92.63, 78.82, 95), "count-seed3": (80.33, 93.92, 76.80, 100),
    "count-seed4": (80.04, 91.16, 76.32, 96),
}
# Paper, App. B.3: count minus presence test ROC-AUC (points) with its 95%
# paired t-interval, and the internal nodes of the count refits with tau > 0.
PAPER_DIFFERENCE = (0.50, -2.39, 3.39)
PAPER_THRESHOLDS = (1229, 3957)
T_975 = {4: 2.7764451051977987}  # Student t quantile for the five seeds


def internal_nodes(tree):
    if "leaf" in tree:
        return []
    return [tree] + internal_nodes(tree["left"]) + internal_nodes(tree["right"])


def fit(a, name, fold, rounds, output):
    config = json.loads((a.configs / f"{name}.json").read_text())
    if output.exists():
        record = json.loads(output.read_text())
        if (record.get("config"), record.get("fold"), record.get("rounds")) != (config, fold, rounds):
            raise SystemExit(f"{output} was fitted with another configuration, fold or number of"
                             f" rounds than {a.configs / (name + '.json')} asks for now; clear"
                             " --out or choose another one")
        return record
    extra = ["--refit"] if fold is None else ["--fold", str(fold)]
    extra += ["--rounds", str(rounds)]
    argv = [sys.executable, str(HERE / "fit.py"), "--config", str(a.configs / f"{name}.json"),
            "--data-dir", str(a.data_dir), "--output", str(output)] + extra
    if a.cache_mb:
        argv += ["--cache-mb", str(a.cache_mb)]
    if a.library:
        argv += ["--library", str(a.library)]
    subprocess.run(argv, check=True)
    print("done", output.name, flush=True)
    return json.loads(output.read_text())


def cross_validate(a, name):
    curves = [fit(a, name, k, CV_ROUNDS, a.out / f"{name}-fold{k}.json")["valid_roc_auc_curve"]
              for k in range(FOLDS)]
    means = [statistics.fmean(curve[t] for curve in curves) for t in range(CV_ROUNDS)]
    best = max(range(CV_ROUNDS), key=lambda t: (means[t], -t))
    return means[best], best + 1


def evaluate(a, name):
    cv, rounds = cross_validate(a, name)
    refit = fit(a, name, None, rounds, a.out / f"{name}-refit.json")
    nodes = [node for tree in refit["trees"] for node in internal_nodes(tree)]
    return {"name": name, "cv": 100 * cv, "rounds": rounds,
            "train": 100 * refit["metrics"]["train"]["roc_auc"],
            "test": 100 * refit["metrics"]["test"]["roc_auc"],
            "internal_nodes": len(nodes),
            "positive_thresholds": sum(node["threshold"] > 0 for node in nodes)}


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--data-dir", type=Path, required=True, help="output of prepare.py")
    cli.add_argument("--configs", type=Path, default=HERE / "configs")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=10, help="configurations in parallel")
    cli.add_argument("--cache-mb", type=int, default=None,
                     help="retained patterns per fit in MB (default: fit.py's)")
    cli.add_argument("--library", type=Path, default=None)
    a = cli.parse_args()
    if not a.configs.is_dir():
        sys.exit(f"--configs {a.configs} is not a directory")
    names = sorted(p.stem for p in a.configs.glob("*.json"))
    if not names:
        sys.exit(f"--configs {a.configs} holds no configuration (*.json)")
    a.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        rows = list(pool.map(lambda name: evaluate(a, name), names))
    (a.out / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    print("configuration    CV (paper)       round (paper)  train (paper)    test (paper)")
    for row in rows:
        p = PAPER.get(row["name"], (float("nan"),) * 4)
        print(f"{row['name']:16} {row['cv']:.2f} ({p[0]:.2f})   {row['rounds']:3d} ({p[3]:3d})"
              f"      {row['train']:.2f} ({p[1]:.2f})   {row['test']:.2f} ({p[2]:.2f})")
    for mode in ("presence", "count"):
        mine = [r for r in rows if r["name"].startswith(mode)]
        if len(mine) > 1:
            print(f"{mode}: train {statistics.fmean(r['train'] for r in mine):.2f}"
                  f" +- {statistics.stdev(r['train'] for r in mine):.2f},"
                  f" test {statistics.fmean(r['test'] for r in mine):.2f}"
                  f" +- {statistics.stdev(r['test'] for r in mine):.2f}")
    by_name = {r["name"]: r for r in rows}
    seeds = sorted(int(n.rsplit("seed", 1)[1]) for n in by_name if n.startswith("count-"))
    paired = [by_name[f"count-seed{s}"]["test"] - by_name[f"presence-seed{s}"]["test"]
              for s in seeds if f"presence-seed{s}" in by_name]
    if len(paired) - 1 in T_975:
        mean = statistics.fmean(paired)
        half = T_975[len(paired) - 1] * statistics.stdev(paired) / len(paired) ** 0.5
        p = PAPER_DIFFERENCE
        print(f"count - presence, test: {mean:+.2f} [{mean - half:+.2f}, {mean + half:+.2f}]"
              f" (paper {p[0]:+.2f} [{p[1]:+.2f}, {p[2]:+.2f}])")
    count_rows = [r for r in rows if r["name"].startswith("count-")]
    positive = sum(r["positive_thresholds"] for r in count_rows)
    total = sum(r["internal_nodes"] for r in count_rows)
    print(f"count models: {positive} of {total} internal nodes use tau > 0"
          f" (paper {PAPER_THRESHOLDS[0]} of {PAPER_THRESHOLDS[1]})")


if __name__ == "__main__":
    main()
