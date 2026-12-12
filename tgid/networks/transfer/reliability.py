from scipy.special import expit
import numpy as np
from tgid.networks.transfer.relations import (
    predict_from_margins as target_spectral_geometry_predict_from_margins,
)


def _slope(gradient, curvature, folds, mask):

    def estimate(active, weight):
        g = (gradient * active).sum(0) * weight
        h = (curvature * active).sum(0) * weight
        return g / (1 + h)

    full = estimate(mask, 1.0)
    deleted = np.stack([estimate(mask & (folds[:, None] != k), 1.25) for k in range(5)])
    stderr = np.sqrt(0.8 * np.square(deleted - deleted.mean(0)).sum(0))
    return (np.clip(full - stderr, 0.0, 2.0), np.clip(full, 0.0, 2.0))


def conditional_reliability(held, query, statistical, labels, edges, folds):
    a, b = edges.T
    endpoint = labels[:, None] == a
    eligible = endpoint | (labels[:, None] == b)
    if any(
        (not np.all((eligible & (folds[:, None] == i)).sum(0) == 2) for i in range(5))
    ):
        raise ValueError(
            "Every held fold must contain both endpoints of each class pair"
        )
    prior = expit(statistical)
    shift = 4 * np.tanh((held["adapted"] - held["source"]) / 4)
    delta = 4 * np.tanh((query["adapted"] - query["source"]) / 4)
    gradient = shift * (endpoint - prior)
    curvature = np.square(shift) * prior * (1 - prior)
    left, left_open = _slope(gradient, curvature, folds, eligible & (shift > 0))
    right, right_open = _slope(gradient, curvature, folds, eligible & (shift < 0))
    pooled, _ = _slope(gradient, curvature, folds, eligible)
    weights = {
        "adapted": np.where(delta > 0, left, right),
        "pooled": np.broadcast_to(pooled, delta.shape),
        "open": np.where(delta > 0, left_open, right_open),
    }
    return (delta, weights)


def predict(parent, edges, delta, weights, strength):
    return target_spectral_geometry_predict_from_margins(
        parent, edges, delta * weights, np.ones(len(edges)), strength
    )
