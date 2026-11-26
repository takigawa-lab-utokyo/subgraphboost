"""Evaluation metrics."""


def accuracy(labels, scores, ids):
    return sum((scores[i] >= 0.0) == (labels[i] == 1) for i in ids) / len(ids)


def balanced_accuracy(labels, scores, ids):
    recalls = []
    for label in (0, 1):
        members = [i for i in ids if labels[i] == label]
        recalls.append(sum((scores[i] >= 0.0) == (label == 1) for i in members) / len(members))
    return sum(recalls) / 2.0


def roc_auc(labels, scores, ids):
    """Area under the ROC curve; tied scores get their average rank."""
    ordered = sorted(ids, key=lambda i: scores[i])
    positives = sum(labels[i] == 1 for i in ids)
    negatives = len(ids) - positives
    rank_sum, position = 0.0, 0
    while position < len(ordered):
        end = position + 1
        while end < len(ordered) and scores[ordered[end]] == scores[ordered[position]]:
            end += 1
        average_rank = (position + 1 + end) / 2.0
        rank_sum += average_rank * sum(labels[ordered[j]] == 1 for j in range(position, end))
        position = end
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def mean_squared_error(labels, predictions, ids):
    return sum((predictions[i] - labels[i]) ** 2 for i in ids) / len(ids)


def mean_absolute_error(labels, predictions, ids):
    return sum(abs(predictions[i] - labels[i]) for i in ids) / len(ids)


def evaluate(labels, scores, ids, loss):
    if loss.label_kind == "real":
        return {
            "mse": mean_squared_error(labels, scores, ids),
            "mae": mean_absolute_error(labels, scores, ids),
        }
    return {
        "accuracy": accuracy(labels, scores, ids),
        "balanced_accuracy": balanced_accuracy(labels, scores, ids),
        "roc_auc": roc_auc(labels, scores, ids),
        loss.selection_metric: loss.validation_loss(labels, scores, ids),
    }
