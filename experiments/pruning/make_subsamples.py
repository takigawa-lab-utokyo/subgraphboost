#!/usr/bin/env python3
"""Stratified 80% subsamples of the official ogbg-molhiv train partition.

For each seed, draw without replacement round(0.8 * n_c) training graphs from
each label class c, so the class ratio of the official train partition is
kept.  valid/test are not touched (this experiment does not measure accuracy).

Usage: make_subsamples.py --data-dir D --out-dir O [--fraction 0.8] [--seeds 0 1 2]
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from subgraphboost.data import load_labels  # noqa: E402


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--data-dir", type=Path, required=True)
    cli.add_argument("--out-dir", type=Path, required=True)
    cli.add_argument("--fraction", type=float, default=0.8)
    cli.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = cli.parse_args()

    labels = load_labels(a.data_dir / "labels.tsv")
    splits_path = a.data_dir / "splits.json"
    train = json.loads(splits_path.read_text())["splits"][0]["train"]
    by_class = {}
    for graph_id in sorted(train):
        by_class.setdefault(int(labels[graph_id]), []).append(graph_id)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        rng = random.Random(seed)
        chosen = []
        for label in sorted(by_class):
            members = by_class[label]
            chosen.extend(rng.sample(members, round(a.fraction * len(members))))
        chosen.sort()
        document = {
            "seed": seed, "fraction": a.fraction,
            "method": "per-class sampling without replacement (random.Random(seed).sample)",
            "source_splits_sha256": hashlib.sha256(splits_path.read_bytes()).hexdigest(),
            "official_train_size": len(train),
            "class_sizes": {str(k): len(v) for k, v in by_class.items()},
            "sampled_class_sizes": {str(k): sum(1 for i in chosen if labels[i] == k)
                                    for k in by_class},
            "train": chosen,
        }
        path = a.out_dir / f"subsample-s{seed}.json"
        partial = path.with_suffix(".json.part")
        partial.write_text(json.dumps(document) + "\n")
        partial.replace(path)  # an interrupted run leaves no truncated subsample
        print(path, len(chosen), document["sampled_class_sizes"])


if __name__ == "__main__":
    main()
