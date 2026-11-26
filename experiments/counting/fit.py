#!/usr/bin/env python3
"""Fit one substructure-counting configuration (paper Sec. 5.1, App. B.2).

One run = one (dataset, target, mode, K, l) cell: squared loss, 150 rounds,
depth 4, learning rate 0.3, lambda 1, gamma 0.  The round with the lowest
validation MSE is kept; run.py then picks the configuration per
(dataset, target, mode) by validation MSE.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from subgraphboost import SplitSearch, TrainConfig, make_loss, train  # noqa: E402
from subgraphboost.data import load_labels  # noqa: E402


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--data-dir", type=Path, required=True, help="output of prepare.py for one dataset")
    cli.add_argument("--target", choices=("triangle", "star"), required=True)
    cli.add_argument("--mode", choices=("presence", "count"), required=True)
    cli.add_argument("--max-pattern-edges", type=int, required=True)
    cli.add_argument("--min-child-size", type=int, required=True, help="l")
    cli.add_argument("--rounds", type=int, default=150)
    cli.add_argument("--cache-mb", type=int, default=32768,
                     help="retained patterns in MB; only speed depends on it")
    cli.add_argument("--library", type=Path, default=None)
    cli.add_argument("--output", type=Path, required=True)
    a = cli.parse_args()

    metadata = json.loads((a.data_dir / "metadata.json").read_text())
    task = metadata["tasks"][a.target]
    loss = make_loss("squared")
    labels = load_labels(a.data_dir / task["labels"], loss.label_kind)
    split = json.loads((a.data_dir / "splits.json").read_text())["splits"][0]
    config = TrainConfig(
        mode=a.mode,
        max_pattern_edges=a.max_pattern_edges,
        min_child_size=a.min_child_size,
        max_depth=4,
        learning_rate=0.3,
        reg_lambda=1.0,
        gamma=0.0,
        rounds=a.rounds,
        cache_mb=a.cache_mb,
        checkpoint_selection="best",
        selection_metric="mse",
    )
    graphs = (a.data_dir / task["graphs"]).resolve()
    with SplitSearch(config, loss, graphs, len(labels), a.library) as search:
        run = train(config, labels, split, loss, search)
    record = {
        "dataset": metadata["dataset"],
        "target": a.target,
        "mode": a.mode,
        "max_pattern_edges": a.max_pattern_edges,
        "min_child_size": a.min_child_size,
        "rounds": a.rounds,
        "label_variance": task["variance"],
        "best_round": run["best_round"],
        "metrics": run["metrics"],
        "valid_mse_curve": [h["metrics"]["valid"]["mse"] for h in run["history"]],
        "fit_wall_seconds": run["runtime"]["fit_wall_seconds"],
        "trees": run["trees"],
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    partial = a.output.with_name(a.output.name + ".partial")
    partial.write_text(json.dumps(record, sort_keys=True) + "\n")
    partial.replace(a.output)  # an interrupted fit leaves no truncated output


if __name__ == "__main__":
    main()
