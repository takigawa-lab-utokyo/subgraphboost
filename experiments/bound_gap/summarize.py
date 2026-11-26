#!/usr/bin/env python3
"""Support bound versus attainable gains (App. B.5) from run.py's results.jsonl.

For each K, the total number of patterns reached over all nodes when pruning
with the support bound, divided by the total when pruning with the attainable
gains.  Also reports the nodes that did not finish, bound violations (an
attainable gain above the support bound) and failed consistency checks.
"""

import argparse
import json
from pathlib import Path
import sys

# Paper, App. B.5: reached-pattern ratio per K; 778 nodes in total.
PAPER = {2: 3.62, 3: 8.07, 4: 13.25, 5: 19.48, 6: 27.77, 8: 35.44}


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--results", type=Path, required=True, help="run.py --out/results.jsonl")
    a = cli.parse_args()
    rows = [json.loads(line) for line in a.results.read_text().splitlines() if line.strip()]
    latest = {}
    for r in rows:  # a rerun appends a new line; the last one counts
        if "state_id" in r:
            latest[(r["state_id"], r["max_pattern_edges"])] = r
    nodes = list(latest.values())
    ok = [r for r in nodes if r["status"] == "ok"]
    print(f"{len(nodes)} nodes, {len(ok)} finished (paper: 778)")
    print("K   reached with support bound / with attainable gains (paper)   nodes")
    for k in sorted({r["max_pattern_edges"] for r in ok}):
        sub = [r for r in ok if r["max_pattern_edges"] == k]
        support = sum(r["replay"]["support"]["reached"] for r in sub)
        attainable = sum(r["replay"]["attainable"]["reached"] for r in sub)
        print(f"{k:<3} {support / attainable:6.2f} ({PAPER.get(k, float('nan')):5.2f})"
              f"                                     {len(sub)}")
    violations = sum(r.get("bound_violations", 0) for r in nodes)
    failed = sum(1 for r in ok if not r.get("checks") or not all(r["checks"].values()))
    print(f"patterns with an attainable gain above the support bound: {violations}")
    print(f"nodes failing a consistency check: {failed}")
    if len(ok) < len(nodes) or violations or failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
