"""Node states saved during training: the input of one split search.

A node state is everything the split search sees at one tree node of one
boosting round: the active graph ids with their full-precision gradients and
Hessians, plus the training settings and input digests.  run.py replays the
search on these states.
"""

import hashlib
import json
import math
from pathlib import Path

SCHEMA = "node-state/1"


class NodeState:
    """One captured node state, serializable without loss of precision."""

    __slots__ = ("dataset", "split_seed", "round", "depth", "node_path", "active_ids",
                 "gradients", "hessians", "settings", "inputs")

    def __init__(self, *, dataset, split_seed, round_index, depth, node_path,
                 active_ids, gradients, hessians, settings, inputs):
        active_ids = [int(value) for value in active_ids]
        if len(active_ids) != len(set(active_ids)):
            raise ValueError("a state repeats an active graph id")
        if len(gradients) != len(active_ids) or len(hessians) != len(active_ids):
            raise ValueError("gradients and Hessians must be aligned with active ids")
        if any(not math.isfinite(value) for value in gradients):
            raise ValueError("a state carries a non-finite gradient")
        if any(not math.isfinite(value) or value < 0.0 for value in hessians):
            raise ValueError("a state carries a negative or non-finite Hessian")
        self.dataset = dataset
        self.split_seed = split_seed
        self.round = int(round_index)
        self.depth = int(depth)
        self.node_path = node_path
        self.active_ids = active_ids
        self.gradients = [float(value) for value in gradients]
        self.hessians = [float(value) for value in hessians]
        self.settings = dict(settings)
        self.inputs = dict(inputs)

    @property
    def state_id(self):
        """A stable identifier: dataset, split, round and node path."""
        return (f"{self.dataset}.s{self.split_seed}.r{self.round}"
                f".d{self.depth}.{self.node_path}")

    @property
    def state_sha256(self):
        """Digest of the numbers the split search consumes."""
        material = json.dumps(
            {"ids": self.active_ids,
             "g": [f"{value:.17g}" for value in self.gradients],
             "h": [f"{value:.17g}" for value in self.hessians]},
            sort_keys=True, separators=(",", ":")).encode("ascii")
        return hashlib.sha256(material).hexdigest()

    def dense(self, corpus_size):
        """Corpus-sized gradient/Hessian arrays, zero outside the active set."""
        gradients = [0.0] * corpus_size
        hessians = [0.0] * corpus_size
        for position, graph_id in enumerate(self.active_ids):
            if graph_id >= corpus_size:
                raise ValueError(
                    f"state {self.state_id} references graph {graph_id} outside a "
                    f"corpus of {corpus_size} graphs")
            gradients[graph_id] = self.gradients[position]
            hessians[graph_id] = self.hessians[position]
        return gradients, hessians

    def to_json(self):
        return {
            "schema": SCHEMA,
            "state_id": self.state_id,
            "state_sha256": self.state_sha256,
            "dataset": self.dataset,
            "split_seed": self.split_seed,
            "round": self.round,
            "depth": self.depth,
            "node_path": self.node_path,
            "active_ids": self.active_ids,
            # Serialized as strings so that no JSON writer can shorten a double.
            "gradients": [f"{value:.17g}" for value in self.gradients],
            "hessians": [f"{value:.17g}" for value in self.hessians],
            "settings": self.settings,
            "inputs": self.inputs,
        }

    @staticmethod
    def from_json(payload):
        if payload.get("schema") != SCHEMA:
            raise ValueError(f"unsupported state schema: {payload.get('schema')!r}")
        state = NodeState(
            dataset=payload["dataset"], split_seed=payload["split_seed"],
            round_index=payload["round"], depth=payload["depth"],
            node_path=payload["node_path"], active_ids=payload["active_ids"],
            gradients=[float(value) for value in payload["gradients"]],
            hessians=[float(value) for value in payload["hessians"]],
            settings=payload["settings"], inputs=payload["inputs"])
        if payload.get("state_sha256") and payload["state_sha256"] != state.state_sha256:
            raise ValueError(f"state {state.state_id} failed its own checksum")
        return state


def write_states(path, states, *, provenance=None):
    """Write a state collection as one JSON document."""
    document = {
        "schema": SCHEMA,
        "provenance": provenance or {},
        "states": [state.to_json() for state in states],
    }
    Path(path).write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return Path(path)


def read_states(path):
    """Read a state collection, verifying every per-state checksum."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("schema") != SCHEMA:
        raise ValueError(f"{Path(path).name}: unsupported schema "
                         f"{document.get('schema')!r}")
    states = [NodeState.from_json(payload) for payload in document["states"]]
    identifiers = [state.state_id for state in states]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError(f"{Path(path).name}: duplicate state ids")
    return states, document.get("provenance", {})
