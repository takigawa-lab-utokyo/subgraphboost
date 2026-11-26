#!/usr/bin/env python3
"""Fit one ogbg-molhiv configuration (App. B.3).

  --fold k   train on inner fold k of the official training molecules for
             100 rounds and record the validation ROC-AUC after every round
             (the cross-validation value of a configuration);
  --refit    train on the whole official training split for --rounds rounds
             and evaluate train and test ROC-AUC once.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from subgraphboost import SplitSearch, TrainConfig, make_loss, train  # noqa: E402
from subgraphboost.data import load_labels  # noqa: E402

PARAMETERS = (
    "mode",
    "max_pattern_edges",
    "min_child_size",
    "max_depth",
    "learning_rate",
    "reg_lambda",
    "gamma",
    "min_child_hessian",
)


def fit(params, data_dir, split, rounds, evaluate_test, cache_mb, library=None):
    loss = make_loss("logistic")
    labels = load_labels(data_dir / "labels.tsv")
    config = TrainConfig(
        **{name: params[name] for name in PARAMETERS},
        rounds=rounds,
        checkpoint_selection="last",
        selection_metric="roc_auc",
        evaluate_test=evaluate_test,
        cache_mb=cache_mb,
    )
    graphs = (data_dir / "graphs.gsp").resolve()
    with SplitSearch(config, loss, graphs, len(labels), library) as search:
        return train(config, labels, split, loss, search)


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--config", type=Path, required=True, help="JSON with the parameters")
    cli.add_argument("--data-dir", type=Path, required=True, help="output of prepare.py")
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--fold", type=int)
    group.add_argument("--refit", action="store_true")
    cli.add_argument("--rounds", type=int, default=100)
    # With K=5 and a small l the retained patterns outgrow 256 MB, and the
    # search then enumerates them again at every node.
    cli.add_argument("--cache-mb", type=int, default=16384,
                     help="retained patterns in MB; only speed depends on it")
    cli.add_argument("--library", type=Path, default=None)
    cli.add_argument("--output", type=Path, required=True)
    a = cli.parse_args()

    params = json.loads(a.config.read_text())
    if a.refit:
        split = json.loads((a.data_dir / "splits.json").read_text())["splits"][0]
    else:
        split = json.loads((a.data_dir / "inner-scaffold-5fold.json").read_text())["splits"][a.fold]
    run = fit(params, a.data_dir, split, a.rounds, a.refit, a.cache_mb, a.library)
    record = {
        "config": params,
        "fold": a.fold,
        "rounds": a.rounds,
        "metrics": run["metrics"],
        "valid_roc_auc_curve": [h["metrics"]["valid"]["roc_auc"] for h in run["history"]],
        "fit_wall_seconds": run["runtime"]["fit_wall_seconds"],
        "cache_mb": a.cache_mb,
        "cache_drops": sum(node.get("cache_drops", 0) for h in run["history"] for node in h["search"]),
    }
    if a.refit:
        record["trees"] = run["trees"]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    partial = a.output.with_name(a.output.name + ".partial")
    partial.write_text(json.dumps(record, sort_keys=True) + "\n")
    partial.replace(a.output)  # an interrupted fit leaves no truncated output


if __name__ == "__main__":
    main()
