#!/usr/bin/env python3
"""Convert the official ogbg-molhiv raw ZIP to this repository's inputs."""

import argparse
import csv
import gzip
import io
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from subgraphboost.data import sha256  # noqa: E402


DATASET = "ogbg-molhiv"
EXPECTED_GRAPHS = 41127
KNOWN_ARCHIVE_SHA256 = "47d747664b9e1653de5aac99bf26c015d88a3daa474f5a32f3fe5c014111375b"


def member_name(archive, suffix):
    matches = [name for name in archive.namelist() if name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"expected one ZIP member ending in {suffix!r}, found {matches}")
    return matches[0]


@contextmanager
def csv_rows(archive, suffix):
    raw = archive.open(member_name(archive, suffix))
    compressed = gzip.GzipFile(fileobj=raw)
    text = io.TextIOWrapper(compressed, encoding="utf-8", newline="")
    try:
        yield csv.reader(text)
    finally:
        text.close()


def read_single_ints(archive, suffix):
    with csv_rows(archive, suffix) as rows:
        values = []
        for row_number, row in enumerate(rows, 1):
            if len(row) != 1:
                raise ValueError(f"{suffix}:{row_number}: expected one column")
            values.append(int(row[0]))
        return values


def take_row(rows, width, source, row_number):
    try:
        row = next(rows)
    except StopIteration as error:
        raise ValueError(f"{source}: ended before row {row_number}") from error
    if len(row) != width:
        raise ValueError(f"{source}:{row_number}: expected {width} columns, got {len(row)}")
    return tuple(int(value) for value in row)


def ensure_exhausted(rows, source):
    try:
        extra = next(rows)
    except StopIteration:
        return
    raise ValueError(f"{source}: unexpected trailing row {extra!r}")


def encode(value, vocabulary):
    if value not in vocabulary:
        vocabulary[value] = len(vocabulary)
    return vocabulary[value]


def write_graphs(archive, destination, node_counts, edge_counts):
    node_vocabulary = {}
    edge_vocabulary = {}
    node_row = edge_row = 0
    with ExitStack() as stack:
        node_rows = stack.enter_context(csv_rows(archive, "/raw/node-feat.csv.gz"))
        edge_rows = stack.enter_context(csv_rows(archive, "/raw/edge.csv.gz"))
        edge_feature_rows = stack.enter_context(csv_rows(archive, "/raw/edge-feat.csv.gz"))
        output = stack.enter_context(destination.open("w", encoding="utf-8", newline="\n"))
        for graph_id, (num_nodes, num_edges) in enumerate(zip(node_counts, edge_counts)):
            output.write(f"t # {graph_id}\n")
            for local_node in range(num_nodes):
                node_row += 1
                features = take_row(node_rows, 9, "node-feat.csv.gz", node_row)
                output.write(f"v {local_node} {encode(features, node_vocabulary)}\n")
            seen_edges = set()
            for _ in range(num_edges):
                edge_row += 1
                endpoints = take_row(edge_rows, 2, "edge.csv.gz", edge_row)
                features = take_row(
                    edge_feature_rows, 3, "edge-feat.csv.gz", edge_row)
                source, target = endpoints
                if not (0 <= source < num_nodes and 0 <= target < num_nodes):
                    raise ValueError(
                        f"edge.csv.gz:{edge_row}: endpoint outside graph {graph_id}")
                if source == target:
                    raise ValueError(f"edge.csv.gz:{edge_row}: self-loop is unsupported")
                undirected = tuple(sorted(endpoints))
                if undirected in seen_edges:
                    raise ValueError(
                        f"edge.csv.gz:{edge_row}: duplicate undirected edge in graph {graph_id}")
                seen_edges.add(undirected)
                output.write(
                    f"e {source} {target} {encode(features, edge_vocabulary)}\n")
            # read_graphs() ends a graph at a blank line.
            output.write("\n")
        ensure_exhausted(node_rows, "node-feat.csv.gz")
        ensure_exhausted(edge_rows, "edge.csv.gz")
        ensure_exhausted(edge_feature_rows, "edge-feat.csv.gz")
    return node_vocabulary, edge_vocabulary


def write_labels(archive, destination, graph_count):
    labels = read_single_ints(archive, "/raw/graph-label.csv.gz")
    if len(labels) != graph_count or any(label not in (0, 1) for label in labels):
        raise ValueError("graph-label.csv.gz is not a complete binary label vector")
    with destination.open("w", encoding="utf-8", newline="\n") as output:
        output.write("graph_id\tlabel\n")
        for graph_id, label in enumerate(labels):
            output.write(f"{graph_id}\t{label}\n")
    return labels


def write_split(archive, destination, graph_count):
    split = {
        name: read_single_ints(archive, f"/split/scaffold/{name}.csv.gz")
        for name in ("train", "valid", "test")
    }
    parts = [set(split[name]) for name in ("train", "valid", "test")]
    if any(len(split[name]) != len(parts[index])
           for index, name in enumerate(("train", "valid", "test"))):
        raise ValueError("official scaffold split contains duplicate graph IDs")
    if parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]:
        raise ValueError("official scaffold split partitions overlap")
    if set.union(*parts) != set(range(graph_count)):
        raise ValueError("official scaffold split does not partition the graph corpus")
    payload = {
        "protocol": "OGB official ogbg-molhiv scaffold split",
        "splits": [{"seed": 0, **split}],
    }
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return split


def vocabulary_rows(vocabulary):
    return [list(value) for value, _ in sorted(vocabulary.items(), key=lambda item: item[1])]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True, help="official hiv.zip")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    archive_path = args.archive.resolve()
    archive_digest = sha256(archive_path)
    if archive_digest != KNOWN_ARCHIVE_SHA256:
        raise SystemExit("archive SHA-256 is not the verified official hiv.zip")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "graphs": output_dir / "graphs.gsp",
        "labels": output_dir / "labels.tsv",
        "splits": output_dir / "splits.json",
        "metadata": output_dir / "metadata.json",
    }
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite existing outputs: {existing}")

    try:
        with zipfile.ZipFile(archive_path) as archive:
            node_counts = read_single_ints(archive, "/raw/num-node-list.csv.gz")
            edge_counts = read_single_ints(archive, "/raw/num-edge-list.csv.gz")
            if len(node_counts) != len(edge_counts):
                raise ValueError("node and edge count vectors have different lengths")
            if archive_digest == KNOWN_ARCHIVE_SHA256 and len(node_counts) != EXPECTED_GRAPHS:
                raise ValueError(f"official archive has {len(node_counts)} graphs, expected 41127")
            node_vocab, edge_vocab = write_graphs(
                archive, paths["graphs"], node_counts, edge_counts)
            labels = write_labels(archive, paths["labels"], len(node_counts))
            split = write_split(archive, paths["splits"], len(node_counts))

        metadata = {
            "schema": "ogbg-molhiv/1",
            "dataset": DATASET,
            "source_archive": str(archive_path),
            "source_archive_sha256": archive_digest,
            "graph_count": len(node_counts),
            "node_count": sum(node_counts),
            "edge_count": sum(edge_counts),
            "positive_labels": sum(labels),
            "split_sizes": {name: len(ids) for name, ids in split.items()},
            "node_label_encoding": {
                "source_columns": "all 9 OGB atom features, exact tuple",
                "id_to_tuple": vocabulary_rows(node_vocab),
            },
            "edge_label_encoding": {
                "source_columns": "all 3 OGB bond features, exact tuple",
                "id_to_tuple": vocabulary_rows(edge_vocab),
            },
            "outputs_sha256": {
                name: sha256(path) for name, path in paths.items() if name != "metadata"
            },
        }
        paths["metadata"].write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except BaseException:  # also Ctrl-C, so no partial graphs.gsp is left behind
        for path in paths.values():
            path.unlink(missing_ok=True)
        raise
    print(json.dumps({
        "status": "complete", "output_dir": str(output_dir),
        "graphs": len(node_counts), "positive_labels": sum(labels),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
