"""ctypes binding of the C++ split search (build/native/libsubgraphboost.so).

One SplitSearch loads the graph corpus once and answers one query per tree
node: given the node's examples and their gradients and Hessians, it returns
the best subgraph-count split.  Patterns expanded by earlier queries are kept
in memory (up to cache_mb) and reused by later ones.
"""

import ctypes as ct
import json
import math
import time
from pathlib import Path


def library_path(explicit=None):
    if explicit is not None:
        path = Path(explicit).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    root = Path(__file__).resolve().parents[2]
    path = root / "build" / "native" / "libsubgraphboost.so"
    if not path.is_file():
        raise FileNotFoundError("C++ library not built: run make")
    return path


def min_size_for_hessian(config, loss):
    """Smallest child size that can reach the minimum child Hessian.

    Each example's Hessian is at most loss.max_hessian, so a child with fewer
    than min_child_hessian / max_hessian examples can never be feasible.
    """
    if not config.min_child_hessian > 0 or not loss.max_hessian:
        return 1
    return max(1, math.ceil(config.min_child_hessian / loss.max_hessian * (1 - 1e-9)))


def search_arguments(config, loss):
    """Command-line style arguments that configure the C++ split search."""
    floor = min_size_for_hessian(config, loss)
    args = [
        "--mode", config.mode,
        "--lambda", str(config.reg_lambda),
        "--gamma", str(config.gamma),
        "--min-child-hessian", str(config.min_child_hessian),
        "--min-child-size", str(max(config.min_child_size, floor)),
        "--cache-mb", str(config.cache_mb),
        "--max-pattern-edges", str(config.max_pattern_edges),
        "--backend", config.backend,
    ]
    if config.bound != "support":
        args += ["--bound", config.bound]
    if not config.pruning:
        args.append("--no-prune")
    if config.timing:
        args.append("--timing")
    return args


class SplitSearch:
    def __init__(self, config, loss, graphs, graph_count, library=None):
        self.graph_count = graph_count
        self.lib = ct.CDLL(str(library_path(library)))
        self.lib.subgraphboost_create.argtypes = [ct.c_int, ct.POINTER(ct.c_char_p)]
        self.lib.subgraphboost_create.restype = ct.c_void_p
        self.lib.subgraphboost_destroy.argtypes = [ct.c_void_p]
        self.lib.subgraphboost_destroy.restype = None
        self.lib.subgraphboost_last_error.argtypes = []
        self.lib.subgraphboost_last_error.restype = ct.c_char_p
        self.lib.subgraphboost_query.argtypes = [
            ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_uint),
            ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
        ]
        self.lib.subgraphboost_query.restype = ct.c_char_p
        tokens = ["subgraphboost"] + search_arguments(config, loss) + [str(graphs)]
        argv = (ct.c_char_p * len(tokens))(*(t.encode() for t in tokens))
        self.handle = self.lib.subgraphboost_create(len(tokens), argv)
        if not self.handle:
            raise RuntimeError(self.lib.subgraphboost_last_error().decode())

    def close(self):
        if self.handle:
            self.lib.subgraphboost_destroy(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __call__(self, ids, gradients, hessians):
        n = len(ids)
        c_ids = (ct.c_uint * n)(*ids)
        g = (ct.c_double * n)(*(gradients[i] for i in ids))
        h = (ct.c_double * n)(*(hessians[i] for i in ids))
        started = time.monotonic()
        raw = self.lib.subgraphboost_query(self.handle, n, c_ids, g, h)
        if raw is None:
            raise RuntimeError(self.lib.subgraphboost_last_error().decode())
        result = json.loads(raw)
        if result["graphs"] != self.graph_count:
            raise RuntimeError("corpus size differs from the number of labels")
        result["wall_seconds"] = time.monotonic() - started
        return result
