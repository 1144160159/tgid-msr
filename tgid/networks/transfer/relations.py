from scipy.special import logsumexp
from scipy.special import softmax
import numpy as np


def rank_coordinates(train, values):
    coordinates = np.empty(values.shape, dtype=np.float64)
    for j, column in enumerate(train.T):
        ordered = np.sort(column)
        left = np.searchsorted(ordered, values[:, j], side="left")
        right = np.searchsorted(ordered, values[:, j], side="right")
        coordinates[:, j] = (left + right) / (2 * len(train))
    return coordinates


def normalized_block(x, n):
    y = x - x[:n].mean(0)
    power = np.square(y[:n]).sum(1).mean()
    return y / np.sqrt(max(power, 1e-10))


def fisher_coordinates(x, labels, edges):
    n = len(labels)
    classes, inverse = np.unique(labels, return_inverse=True)
    if not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Episode class indices must be contiguous")
    means = np.stack([x[:n][labels == c].mean(0) for c in classes])
    residual = (x[:n] - means[inverse]) / np.sqrt(n - len(classes))
    gram = residual @ residual.T
    ridge = max(gram.trace() / (n - len(classes)), 1e-06)
    contrasts = (means[edges[:, 0]] - means[edges[:, 1]]).T
    directions = (
        contrasts
        - residual.T @ np.linalg.solve(gram + ridge * np.eye(n), residual @ contrasts)
    ) / ridge
    scale = np.sqrt(
        np.square(residual @ directions).sum(0) + ridge * np.square(directions).sum(0)
    )
    return x @ (directions / np.maximum(scale, 1e-10))


def graph_odds(affinities, endpoint):
    n = len(endpoint)
    transition = softmax(affinities[:n], axis=1)
    labels = np.stack([endpoint, ~endpoint], axis=1).astype(float)
    harmonics = np.linalg.solve(1.5 * np.eye(n) - 0.5 * transition, labels)
    mass = (softmax(affinities[n:], axis=1) @ harmonics).clip(1e-12)
    return 3 * (np.log(mass[:, 0]) - np.log(mass[:, 1]))


def predict_from_margins(base, edges, shift, weight, strength):
    adjustment = np.zeros_like(base, dtype=np.float64)
    for j, (a, b) in enumerate(edges):
        pair = strength * shift[:, j] * weight[j]
        adjustment[:, a] += base[:, b] * pair
        adjustment[:, b] -= base[:, a] * pair
    logits = np.log(np.maximum(base, 1e-12)) + adjustment
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def compress(values, scale):
    x = np.asarray(values, dtype=np.float64)
    a = np.asarray(scale, dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError("Finite margins and positive response scales are required")
    return np.sign(x) * np.log1p(a * np.abs(x)) / a


def response(value, soft_fraction=None):
    value = np.asarray(value, dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError("Pair margin must be finite")
    hard = np.clip(value, -30.0, 30.0)
    if soft_fraction is None:
        return hard
    fraction = np.asarray(soft_fraction, dtype=np.float64)
    if not np.isfinite(fraction).all() or (fraction <= 0).any() or (fraction > 1).any():
        raise ValueError("Every active bounded-response coefficient must be in (0, 1]")
    smooth = np.sign(value) * (30.0 * (np.abs(value) / (30.0 + np.abs(value))))
    return hard + fraction * (smooth - hard)


def stable_rank_effect(left, right):
    """Least consistent rank-biserial effect after deleting one example per side."""
    if min(len(left), len(right)) < 2:
        raise ValueError("At least two support examples per endpoint required")
    comparison = np.sign(left[:, None, :] - right[None, :, :])
    deleted = (
        comparison.sum((0, 1))
        - comparison.sum(1)[:, None]
        - comparison.sum(0)[None, :]
        + comparison
    )
    deleted /= (len(left) - 1) * (len(right) - 1)
    return np.maximum(0.0, np.maximum(deleted.min((0, 1)), -deleted.max((0, 1))))


def distance(x, support, weight):
    weighted = support * weight
    squared = (
        (x * x @ weight)[:, None] + (support * weighted).sum(1) - 2 * x @ weighted.T
    )
    return squared.clip(0.0)


def edge_adjustments(x, support, endpoint):
    variance = support.var(0)
    if variance.sum() <= 1e-12:
        return (np.zeros((len(x), len(support))), np.zeros((len(x), len(support))))
    stable = stable_rank_effect(support[endpoint], support[~endpoint])
    direction = stable - np.average(stable, weights=variance)
    unit = np.ones_like(direction)
    scale = 2 * variance.sum()
    original = distance(x, support, unit)

    def adjustment(weights):
        return 2 * (
            np.log1p(original / scale) - np.log1p(distance(x, support, weights) / scale)
        )

    return (adjustment(unit + direction), adjustment(unit - direction))


def fold_graphs(code, raw, labels, edges, source_logits, diagonal, subspace):
    n = len(labels)
    var = code[:n].var(0)
    z = np.clip(
        (code - code[:n].mean(0))
        / np.sqrt(np.maximum(0.5 * (var + var.mean()), 1e-06)),
        -12,
        12,
    )
    encoder_features = normalized_block(
        np.column_stack([z * diagonal, z @ subspace.T / np.sqrt(len(subspace))]), n
    )
    fields = normalized_block(rank_coordinates(raw[:n], raw), n)
    features = np.column_stack([encoder_features, fields]) / np.sqrt(2)
    fisher = fisher_coordinates(features, labels, edges)
    result = {
        arm: np.empty((len(code) - n, len(edges)))
        for arm in ("source", "formal", "contrast", "reverse")
    }
    for j, (a, b) in enumerate(edges):
        select = np.flatnonzero((labels == a) | (labels == b))
        indices = np.r_[select, np.arange(n, len(code))]
        endpoint = labels[select] == a
        source = source_logits[np.ix_(indices, select)]
        separation = fisher[indices, j, None] - fisher[select, j]
        base = source - 2 * np.log1p(0.5 * separation**2)
        plus, minus = edge_adjustments(features[indices], features[select], endpoint)
        for arm, logits in [
            ("source", source),
            ("formal", base),
            ("contrast", base + plus),
            ("reverse", base + minus),
        ]:
            result[arm][:, j] = graph_odds(logits, endpoint)
    return result
