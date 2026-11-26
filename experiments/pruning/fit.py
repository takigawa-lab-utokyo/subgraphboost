#!/usr/bin/env python3
"""One training run of the pruning comparison (paper Sec. 5.2, App. B.4).

Trains count models on ogbg-molhiv (or a training subsample) for a fixed
number of rounds, with or without the support bound, and writes

  --output      summary: total pattern visits and count vectors, per-phase
                search time, training time, digests of the trees and scores;
  --node-log    one line per split search (round, node, counters, chosen split);
  --round-log   one line per fitted tree;
  --capture-dir with --capture-rounds, the examples, gradients and Hessians of
                every searched node in those rounds (input of bound_gap/run.py).
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments" / "bound_gap"))
from subgraphboost import SplitSearch, TrainConfig, make_loss, train  # noqa: E402
from subgraphboost.boosting import strip_counts  # noqa: E402
from subgraphboost.data import load_labels, sha256  # noqa: E402
import states  # noqa: E402

COUNTERS = (
    "visited_patterns",
    "count_vectors_materialized",
    "count_cache_hits",
    "cache_drops",
    "bound_checks",
    "pruned_bound_subtrees",
    "pruned_support_subtrees",
    "valid_splits_evaluated",
    "search_wall_seconds",
    "time_query",
    "time_prepare",
    "time_enumeration",
    "time_bound",
    "time_counts",
    "time_evaluate",
)


def digest(value):
    text = json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--data-dir", type=Path, required=True)
    cli.add_argument("--max-pattern-edges", type=int, required=True)
    cli.add_argument("--max-depth", type=int, required=True)
    cli.add_argument("--pruning", type=int, choices=(0, 1), required=True)
    cli.add_argument("--rounds", type=int, default=30)
    cli.add_argument("--learning-rate", type=float, default=0.1)
    cli.add_argument("--reg-lambda", type=float, default=1.0)
    cli.add_argument("--min-child-size", type=int, default=10, help="l")
    cli.add_argument("--subsample", type=Path, default=None)
    cli.add_argument("--cache-mb", type=int, default=256,
                     help="memory for the patterns retained across the nodes of the fit")
    cli.add_argument("--capture-rounds", default="", help="comma-separated, 1-based")
    cli.add_argument("--capture-dir", type=Path, default=None)
    cli.add_argument("--library", type=Path, default=None)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--node-log", type=Path, required=True)
    cli.add_argument("--round-log", type=Path, required=True)
    a = cli.parse_args()

    labels = load_labels(a.data_dir / "labels.tsv")
    split = dict(json.loads((a.data_dir / "splits.json").read_text())["splits"][0])
    subsample_seed = None
    if a.subsample is not None:
        subsample = json.loads(a.subsample.read_text())
        if not set(subsample["train"]) <= set(split["train"]):
            raise SystemExit("subsample is not a subset of the official training split")
        split["train"] = list(subsample["train"])
        subsample_seed = subsample["seed"]
    capture_rounds = {int(v) for v in a.capture_rounds.split(",") if v}
    if capture_rounds and a.capture_dir is None:
        raise SystemExit("--capture-rounds needs --capture-dir")

    config = TrainConfig(
        mode="count",
        max_pattern_edges=a.max_pattern_edges,
        min_child_size=a.min_child_size,
        max_depth=a.max_depth,
        learning_rate=a.learning_rate,
        reg_lambda=a.reg_lambda,
        rounds=a.rounds,
        pruning=bool(a.pruning),
        timing=True,
        cache_mb=a.cache_mb,
        checkpoint_selection="last",
        selection_metric="roc_auc",
        evaluate_test=False,
    )
    settings = {
        "mode": "count", "loss": "logistic", "reg_lambda": a.reg_lambda, "gamma": 0.0,
        "min_child_hessian": 0.0, "min_child_size": a.min_child_size,
        "max_pattern_edges": a.max_pattern_edges, "max_depth": a.max_depth,
        "learning_rate": a.learning_rate, "rounds": a.rounds, "pruning": bool(a.pruning),
    }
    inputs = {
        "graphs_sha256": sha256(a.data_dir / "graphs.gsp"),
        "labels_sha256": sha256(a.data_dir / "labels.tsv"),
        "subsample_sha256": sha256(a.subsample) if a.subsample else None,
        "corpus_size": len(labels),
        "train_size": len(split["train"]),
    }
    dataset = "ogbg-molhiv" + (f".sub{subsample_seed}" if a.subsample else "")
    loss = make_loss("logistic")

    for path in (a.node_log, a.round_log, a.output):
        path.parent.mkdir(parents=True, exist_ok=True)
    node_log = a.node_log.open("w", buffering=1)
    round_log = a.round_log.open("w", buffering=1)
    totals = {name: 0.0 for name in COUNTERS}
    totals["queries"] = 0
    captured = []

    def on_node(round_number, path, ids, gradients, hessians, result):
        totals["queries"] += 1
        for name in COUNTERS:
            totals[name] += float(result.get(name, 0) or 0)
        row = {
            "round": round_number, "path": path or "root", "depth": len(path),
            "active": len(ids), "wall_seconds": result["wall_seconds"],
            "best_exists": bool(result.get("best_exists")),
            "best_gain": result.get("best_gain"),
            "best_pattern": result.get("best_pattern"),
            "best_threshold": result.get("best_threshold"),
        }
        row.update({name: result.get(name) for name in COUNTERS})
        node_log.write(json.dumps(row, sort_keys=True) + "\n")
        if round_number in capture_rounds:
            captured.append(states.NodeState(
                dataset=dataset, split_seed=subsample_seed or 0, round_index=round_number,
                depth=len(path), node_path=path or "root", active_ids=list(ids),
                gradients=[gradients[i] for i in ids], hessians=[hessians[i] for i in ids],
                settings=settings, inputs=inputs))

    def on_round(round_number, tree):
        stripped = strip_counts(tree)
        round_log.write(json.dumps({"round": round_number, "tree": stripped,
                                    "tree_sha256": digest(stripped)}, sort_keys=True) + "\n")
        if captured:
            a.capture_dir.mkdir(parents=True, exist_ok=True)
            states.write_states(a.capture_dir / f"states-r{round_number}.json", captured,
                                provenance={"inputs": inputs, "settings": settings})
            captured.clear()

    graphs = (a.data_dir / "graphs.gsp").resolve()
    with SplitSearch(config, loss, graphs, len(labels), a.library) as search:
        started = time.monotonic()
        run = train(config, labels, split, loss, search, on_node, on_round)
        fit_seconds = time.monotonic() - started
    node_log.close()
    round_log.close()

    record = {
        "settings": settings,
        "subsample_seed": subsample_seed,
        "inputs": inputs,
        "fit_wall_seconds": fit_seconds,
        "cache_mb": a.cache_mb,
        "totals": totals,
        "tree_sha256": digest(run["trees"]),
        "prediction_score_sha256": run["prediction_score_sha256"],
        "metrics": run["metrics"],
    }
    a.output.write_text(json.dumps(record, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
