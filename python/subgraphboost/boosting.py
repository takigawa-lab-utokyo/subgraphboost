"""Newton boosting of depth-limited trees whose splits are c(p) > tau."""

from dataclasses import dataclass
import hashlib
import time

from .metrics import evaluate


@dataclass
class TrainConfig:
    mode: str = "count"            # "count" (any threshold) or "presence" (tau = 0)
    max_pattern_edges: int = 3     # K
    min_child_size: int = 1        # l: both children hold at least l examples
    max_depth: int = 4
    learning_rate: float = 0.3
    reg_lambda: float = 1.0
    gamma: float = 0.0
    min_child_hessian: float = 0.0
    rounds: int = 100
    backend: str = "gaston"        # "gaston" or "gspan"
    bound: str = "support"         # "support" (B of the paper) or "hessian-weight"
    pruning: bool = True
    timing: bool = False
    cache_mb: int = 256
    # Round selection: "best" keeps the round with the best validation metric,
    # "last" the last round; every round is fitted either way.
    checkpoint_selection: str = "best"
    selection_metric: str = None   # defaults to the loss's metric
    evaluate_test: bool = True


# Per-node statistics of the C++ search kept in the training history.
SEARCH_STATS = (
    "visited_patterns",
    "pruned_support_subtrees",
    "pruned_bound_subtrees",
    "count_vectors_materialized",
    "count_cache_hits",
    "cache_drops",
    "valid_splits_evaluated",
    "wall_seconds",
    "search_wall_seconds",
    "time_query",
    "time_prepare",
    "time_enumeration",
    "time_bound",
    "time_counts",
    "time_evaluate",
)


def too_little_hessian(config, ids, hessians):
    """Whether no split of ids can give both children the minimum child Hessian."""
    limit = config.min_child_hessian
    return limit > 0 and sum(hessians[i] for i in ids) * (1 + 1e-9) < 2 * limit


def leaf_weight(config, ids, gradients, hessians):
    return -sum(gradients[i] for i in ids) / (sum(hessians[i] for i in ids) + config.reg_lambda)


def build_tree(config, search, ids, gradients, hessians, depth, stats, path="", on_node=None):
    """Grow one tree; path is the node's position ("" root, then "L"/"R" steps)."""
    if (
        depth >= config.max_depth
        or len(ids) < 2 * config.min_child_size
        or too_little_hessian(config, ids, hessians)
    ):
        return {"leaf": leaf_weight(config, ids, gradients, hessians)}
    result = search(ids, gradients, hessians)
    if on_node is not None:
        on_node(path, ids, gradients, hessians, result)
    stats.append({key: result[key] for key in SEARCH_STATS if key in result})
    if not result["best_exists"] or result["best_gain"] <= 0.0:
        return {"leaf": leaf_weight(config, ids, gradients, hessians)}
    counts, threshold = result["best_counts"], result["best_threshold"]
    right = [i for i in ids if counts[i] > threshold]
    left = [i for i in ids if counts[i] <= threshold]
    if min(len(left), len(right)) < config.min_child_size:
        raise RuntimeError("split search returned a child below the minimum size")
    return {
        "pattern": result["best_pattern"],
        "threshold": threshold,
        "gain": result["best_gain"],
        "counts": counts,
        "left": build_tree(config, search, left, gradients, hessians, depth + 1, stats,
                           path + "L", on_node),
        "right": build_tree(config, search, right, gradients, hessians, depth + 1, stats,
                            path + "R", on_node),
    }


def predict_tree(tree, graph_id):
    """Leaf value for graph_id; needs the count vectors that train() strips."""
    node = tree
    while "leaf" not in node:
        node = node["right"] if node["counts"][graph_id] > node["threshold"] else node["left"]
    return node["leaf"]


def train(config, labels, split, loss, search, on_node=None, on_round=None):
    """Boost on split["train"], tracking split["valid"] (and test) every round.

    on_node(round, path, ids, gradients, hessians, result) is called after each
    split search and on_round(round, tree) after each tree is fitted.
    """
    metric = config.selection_metric or loss.selection_metric
    started = time.monotonic()
    n = len(labels)
    train_ids = split["train"]
    base = loss.initial_score(labels, train_ids)
    scores = [base] * n
    trees, history = [], []
    best_round, best_scores = -1, list(scores)
    best_value = evaluate(labels, scores, split["valid"], loss)[metric]
    higher_is_better = metric == "roc_auc"

    for round_index in range(config.rounds):
        gradients, hessians = loss.derivatives(labels, scores, train_ids)
        stats = []
        node_hook = None
        if on_node is not None:
            def node_hook(path, ids, g, h, result, round_number=round_index + 1):
                on_node(round_number, path, ids, g, h, result)
        tree = build_tree(config, search, train_ids, gradients, hessians, 0, stats, "", node_hook)
        if on_round is not None:
            on_round(round_index + 1, tree)
        for i in range(n):
            scores[i] += config.learning_rate * predict_tree(tree, i)
        # The scores now carry this tree; its per-graph counts are not needed.
        trees.append(strip_counts(tree))
        metrics = {part: evaluate(labels, scores, split[part], loss) for part in ("train", "valid")}
        history.append({"round": round_index + 1, "metrics": metrics, "search": stats})
        value = metrics["valid"][metric]
        improved = value > best_value + 1e-12 if higher_is_better else value < best_value - 1e-12
        if improved:
            best_value, best_round, best_scores = value, round_index, list(scores)

    if config.checkpoint_selection == "last":
        best_round, best_scores = len(history) - 1, list(scores)
    parts = ["train", "valid"] + (["test"] if config.evaluate_test else [])
    fitted = trees[: best_round + 1]
    return {
        "seed": split.get("seed"),
        "best_round": best_round + 1,
        "base_score": base,
        "prediction_score_sha256": score_digest(best_scores),
        "runtime": {
            "fit_wall_seconds": time.monotonic() - started,
            "search_wall_seconds": sum(
                node.get("wall_seconds", 0.0) for record in history for node in record["search"]
            ),
        },
        "metrics": {part: evaluate(labels, best_scores, split[part], loss) for part in parts},
        "history": history,
        "trees": fitted,
    }


def score_digest(values):
    material = "\x1f".join(f"{value:.17g}" for value in values).encode("ascii")
    return hashlib.sha256(material).hexdigest()


def strip_counts(tree):
    """Drop the per-graph count vectors stored at internal nodes."""
    if "leaf" in tree:
        return tree
    return {
        key: (strip_counts(value) if key in ("left", "right") else value)
        for key, value in tree.items()
        if key != "counts"
    }
