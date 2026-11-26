"""Losses: gradients, Hessians, initial score and validation loss."""

import math


def sigmoid(value):
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def clipped_rate(labels, ids):
    rate = sum(labels[i] for i in ids) / len(ids)
    return min(max(rate, 1e-12), 1.0 - 1e-12)


class LogisticLoss:
    """Binary log loss on 0/1 labels; the score is the log-odds."""

    name = "logistic"
    label_kind = "binary"
    # Largest per-example Hessian p(1-p); turns a minimum child Hessian into a
    # minimum child size.
    max_hessian = 0.25
    selection_metric = "logloss"

    def probability(self, score):
        return sigmoid(score)

    def derivatives(self, labels, scores, ids):
        gradients = [0.0] * len(labels)
        hessians = [0.0] * len(labels)
        for i in ids:
            p = self.probability(scores[i])
            gradients[i] = p - labels[i]
            hessians[i] = max(p * (1.0 - p), 1e-12)
        return gradients, hessians

    def initial_score(self, labels, train):
        rate = clipped_rate(labels, train)
        return math.log(rate / (1.0 - rate))

    def validation_loss(self, labels, scores, ids):
        total = 0.0
        for i in ids:
            p = min(max(self.probability(scores[i]), 1e-15), 1.0 - 1e-15)
            total -= labels[i] * math.log(p) + (1 - labels[i]) * math.log(1.0 - p)
        return total / len(ids)


class SquaredLoss:
    """Half squared error (F - y)^2 / 2 on real-valued labels."""

    name = "squared"
    label_kind = "real"
    max_hessian = 1.0
    selection_metric = "mse"

    def derivatives(self, labels, scores, ids):
        gradients = [0.0] * len(labels)
        hessians = [0.0] * len(labels)
        for i in ids:
            gradients[i] = scores[i] - labels[i]
            hessians[i] = 1.0
        return gradients, hessians

    def initial_score(self, labels, train):
        return sum(labels[i] for i in train) / len(train)

    def validation_loss(self, labels, scores, ids):
        return sum((scores[i] - labels[i]) ** 2 for i in ids) / len(ids)


def make_loss(name):
    losses = {"logistic": LogisticLoss, "squared": SquaredLoss}
    if name not in losses:
        raise ValueError(f"unknown loss: {name}")
    return losses[name]()
