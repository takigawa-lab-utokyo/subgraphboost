"""Reading labels and checksums."""

import csv
import hashlib
import math


def load_labels(path, kind="binary"):
    """Read a TSV with columns graph_id and label; ids must be 0..n-1.

    kind is "binary" (labels 0/1) or "real" (finite floats).
    """
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    ids = [int(row["graph_id"]) for row in rows]
    if sorted(ids) != list(range(len(rows))):
        raise ValueError("graph ids must be unique and contiguous from zero")
    labels = [None] * len(rows)
    if kind == "real":
        for row in rows:
            labels[int(row["graph_id"])] = float(row["label"])
        if not all(math.isfinite(label) for label in labels):
            raise ValueError("labels must be finite")
        return labels
    if kind != "binary":
        raise ValueError(f"unknown label kind: {kind!r}")
    for row in rows:
        labels[int(row["graph_id"])] = int(row["label"])
    if any(label not in (0, 1) for label in labels):
        raise ValueError("binary labels must be 0 or 1")
    return labels


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
