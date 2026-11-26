"""Bound-gap metrics from the per-pattern dump of an exhaustive search.

Each dump holds one record per pattern in traversal (preorder) order:
u32 pattern edges, u32 support size, f64 support bound B, the best feasible
split gain of the pattern itself, its attainable gains: over the pattern and
its extensions, and over its proper extensions only, and u64 the index of
the pattern's first record.  The GASTON traversal (src/gaston/retained.inc)
reaches some cyclic patterns a second time; such a copy is recorded again,
with the index of the first copy, and the attainable gains of the first copy
also cover the extensions below the later one.

analyse() replays the pruned search with the support bound B, and with the
attainable gains (the inclusive one before counting a pattern, the proper one
after), both updating the best gain in traversal order as SplitSearch does.
As in the enumerator, the first copy of a pattern that the replay reaches is
evaluated, and every later copy takes its decision without being reached or
counted again.  A node whose bound over all its samples rules out every split
is skipped by the pruned search before the traversal; the search report of the
exhaustive search records this (bound_tightness.node_hopeless), and the replay
with B then reaches no pattern.  The replay with the attainable gains has no
such test: in a node where no split has a positive gain it reaches the
patterns of the first level, as App. B.5 counts them.
"""

import numpy as np

RECORD = np.dtype([("pattern_edges", "<u4"), ("support", "<u4"), ("bound", "<f8"),
                   ("gain", "<f8"), ("attainable", "<f8"), ("attainable_proper", "<f8"),
                   ("first", "<u8")])


def tolerance(bound, best):
    if not np.isfinite(bound):
        return 0.0
    return 1e-12 * (1.0 + max(abs(bound), abs(best)))


def replay(edges, first, before, after, gain):
    """Pruned traversal: prune before counting if before <= best, after
    counting if after <= best.  A copy of a pattern already reached takes the
    decision made there.  Returns (reached, counted, expanded) masks."""
    n = len(edges)
    reached = np.zeros(n, bool)
    counted = np.zeros(n, bool)
    expanded = np.zeros(n, bool)
    decided = {}  # first record of a pattern -> whether its subtree is expanded
    best = 0.0
    suppressed = -1
    for i in range(n):
        d = edges[i]
        if suppressed >= 0:
            if d > suppressed:
                continue
            suppressed = -1
        f = first[i]
        if f in decided:
            if not decided[f]:
                suppressed = d
            continue
        reached[i] = True
        decided[f] = False
        b = before[i]
        if b + tolerance(b, best) <= best:
            suppressed = d
            continue
        counted[i] = True
        if gain[i] > best:
            best = gain[i]
        a = after[i]
        if a + tolerance(a, best) <= best:
            suppressed = d
            continue
        expanded[i] = True
        decided[f] = True
    return reached, counted, expanded


def analyse(path, node_hopeless):
    r = np.fromfile(path, dtype=RECORD)
    edges = r["pattern_edges"].astype(np.int64)
    first = r["first"].tolist()
    bound, gain = r["bound"], r["gain"]
    inclusive, proper = r["attainable"], r["attainable_proper"]
    neg = -np.inf
    # A support bound of -inf (no feasible split) prunes before counting.
    ours = (np.zeros(len(r), bool),) * 3 if node_hopeless else \
        replay(edges, first, bound, bound, gain)
    attainable = replay(edges, first, np.where(np.isfinite(inclusive), inclusive, neg),
                        np.where(np.isfinite(proper), proper, neg), gain)
    return {
        "dump": path.rsplit("/", 1)[-1],
        "patterns": int((r["first"] == np.arange(len(r))).sum()),
        "support": {"reached": int(ours[0].sum()), "counted": int(ours[1].sum()),
                    "expanded": int(ours[2].sum())},
        "attainable": {"reached": int(attainable[0].sum()),
                       "counted": int(attainable[1].sum()),
                       "expanded": int(attainable[2].sum())},
    }
