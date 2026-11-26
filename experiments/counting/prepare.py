"""Convert one substructure-counting dataset of Chen et al. (2020).

The archive datasetN.bin and the index files datasetN_{train,val,test}.txt are
published at

    https://github.com/leichen2018/GNN-Substructure-Counting/tree/main/synthetic/data

(`python reproduce.py data` fetches them).  Their SHA-256 digests are checked.
The graphs and the train/validation/test index files are used as released; the
graphs are written in gSpan format with every node and edge labelled 0, and the
triangle and 3-star counts become graph_id/label tables after they are
recomputed from the graphs and compared with the released labels.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from subgraphboost.data import sha256  # noqa: E402

import dgl_bin  # noqa: E402
import patterns  # noqa: E402

#: How each dataset was generated (Chen et al., 2020, Appendix M.2.1).
GENERATORS = {
    1: "Erdos-Renyi ER(m, p) with m = 10 nodes and edge probability p = 0.3",
    2: "random regular RG(m, d) with (m, d) drawn uniformly from "
       "{(10, 6), (15, 6), (20, 5), (30, 5)}, then m edges deleted at random",
}

#: SHA-256 of the published files, as fetched from the repository's main branch.
#: Both datasets use the same index files.
KNOWN_SHA256 = {
    "dataset1.bin":
        "7c108a7d2afe97613278ddccdff65700c2e7df3d6384b585571c61648f337c36",
    "dataset2.bin":
        "4da766210c577d612f3872088e57494a1d4c6819e6d3bd43aae3f4c41bd97840",
    "dataset1_train.txt":
        "525a9a9ad2d106ffca0588cc1cd4bb8560d55cbfe0ca7ebb252a186feebc5e48",
    "dataset1_val.txt":
        "c7f2857fc3dd695191f8908fe02a85573ae3f55f0687f5ad7aeaea14c0e9bb92",
    "dataset1_test.txt":
        "7d5e258d1155bd3936ba4c71ed2153942fb4f718eb7653a973e89204c5681ac1",
    "dataset2_train.txt":
        "525a9a9ad2d106ffca0588cc1cd4bb8560d55cbfe0ca7ebb252a186feebc5e48",
    "dataset2_val.txt":
        "c7f2857fc3dd695191f8908fe02a85573ae3f55f0687f5ad7aeaea14c0e9bb92",
    "dataset2_test.txt":
        "7d5e258d1155bd3936ba4c71ed2153942fb4f718eb7653a973e89204c5681ac1",
}

PARTITIONS = ("train", "valid", "test")

#: The released index files name the validation partition "val".
INDEX_SUFFIX = {"train": "train", "valid": "val", "test": "test"}


def read_index(path, graph_count):
    values = [int(line) for line in path.read_text(encoding="utf-8").split()]
    if len(values) != len(set(values)) or any(not 0 <= v < graph_count for v in values):
        raise ValueError(f"{path.name}: repeated or out-of-range graph id")
    return values


def write_gsp(destination, graphs):
    with destination.open("w", encoding="utf-8", newline="\n") as output:
        for graph_id, (node_count, edges) in enumerate(graphs):
            output.write(f"t # {graph_id}\n")
            for node in range(node_count):
                output.write(f"v {node} 0\n")
            for tail, head in edges:
                output.write(f"e {tail} {head} 0\n")
            output.write("\n")  # the gSpan parser ends a graph at a blank line


def write_labels(destination, counts):
    with destination.open("w", encoding="utf-8", newline="\n") as output:
        output.write("graph_id\tlabel\n")
        for graph_id, count in enumerate(counts):
            output.write(f"{graph_id}\t{count}\n")


def population_variance(values):
    """Variance over all graphs, the normalizer of the reported MSE (as in Chen et al.)."""
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values) / len(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=int, choices=(1, 2), required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    prefix = f"dataset{args.dataset}"
    sources = {"archive": args.source_dir / f"{prefix}.bin"}
    for partition in PARTITIONS:
        sources[partition] = args.source_dir / f"{prefix}_{INDEX_SUFFIX[partition]}.txt"
    for path in sources.values():
        if sha256(path) != KNOWN_SHA256[path.name]:
            raise SystemExit(f"{path} is not the published file (SHA-256 differs)")

    graphs, released = dgl_bin.load(sources["archive"])
    neighbourhoods = [dgl_bin.adjacency(graph) for graph in graphs]
    counts = {}
    for target, counter in patterns.COUNTERS.items():
        counts[target] = [counter(neighbours) for neighbours in neighbourhoods]
        if counts[target] != [int(value) for value in released[target]]:
            raise SystemExit(f"recomputed {target} counts differ from the released labels")
    index = {partition: read_index(sources[partition], len(graphs)) for partition in PARTITIONS}
    if sorted(sum(index.values(), [])) != list(range(len(graphs))):
        raise SystemExit("the index files do not partition the graphs")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_gsp(out / "graphs.gsp", graphs)
    for target, values in counts.items():
        write_labels(out / f"labels_{target}.tsv", values)
    (out / "splits.json").write_text(json.dumps({"splits": [{"seed": 0, **index}]}, indent=2) + "\n")
    metadata = {
        "dataset": args.dataset,
        "generator": GENERATORS[args.dataset],
        "graph_count": len(graphs),
        "tasks": {
            target: {"graphs": "graphs.gsp", "labels": f"labels_{target}.tsv",
                     "variance": population_variance(values)}
            for target, values in counts.items()
        },
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(f"dataset {args.dataset}: {len(graphs)} graphs written to {out}")


if __name__ == "__main__":
    main()
