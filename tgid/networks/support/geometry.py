from scipy.special import logsumexp
import numpy as np
from itertools import combinations
from tgid.networks.support.statistics import stratified_support_folds as balanced_folds


def pair_margins(support, labels, query, pairs):
    """Diagonal shrinkage and a Student kernel over each class's individual support examples."""
    support = np.asarray(support, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    if not np.isfinite(support).all() or not np.isfinite(query).all():
        raise ValueError("Observed features contain nonfinite values")
    center = support.mean(0)
    scale = support.std(0)
    active = scale > 1e-07 * np.maximum(1.0, np.abs(center))
    if not active.any():
        return np.zeros((len(query), len(pairs)))
    s = np.clip((support[:, active] - center[active]) / scale[active], -8.0, 8.0)
    q = np.clip((query[:, active] - center[active]) / scale[active], -8.0, 8.0)
    classes = [s[labels == c] for c in np.unique(labels)]
    means = [a.mean(0) for a in classes]
    pooled = np.mean([a.var(0, ddof=1) for a in classes], axis=0)
    margins = []
    for i, j in pairs:
        a, b = (classes[i], classes[j])
        within = (a.var(0, ddof=1) + b.var(0, ddof=1)) / 2.0
        n = len(a) + len(b) - 2.0
        var = (n * within + 8.0 * pooled) / (n + 8.0) + 0.25
        contrast = (means[i] - means[j]) ** 2 / var
        weight = (0.25 + contrast / (1.0 + contrast)) / var
        weight /= weight.sum()
        bandwidth = max(0.125, float(weight @ var))

        def score(sample, mu):
            dist = np.einsum("qsd,d->qs", (q[:, None] - sample[None]) ** 2, weight)
            centroid = (q - mu) ** 2 @ weight
            local = logsumexp(-2.5 * np.log1p(dist / bandwidth), axis=1) - np.log(
                len(sample)
            )
            return 0.5 * local - 1.25 * np.log1p(centroid / bandwidth)

        margins.append(np.clip(score(a, means[i]) - score(b, means[j]), -8.0, 8.0))
    return np.stack(margins, axis=1)


def fit_pair_geometry(views, y, ids, reference_cv, reference_query):
    y = np.asarray(y)
    classes = np.unique(y)
    if (
        not np.array_equal(classes, np.arange(len(classes)))
        or min(np.bincount(y)) < 3
        or len(set(ids)) != len(y)
    ):
        raise ValueError(
            "Distinct support identities and at least three samples per local class are required"
        )
    pairs = list(combinations(classes, 2))
    folds = list(balanced_folds(y, ids))
    left, right = np.asarray(pairs).T
    cv = np.empty((len(y), len(pairs), len(views) + 1))
    query = np.empty((len(reference_query), len(pairs), len(views) + 1))
    for i, view in enumerate(views):
        s, q = (view[: len(y)], view[len(y) :])
        query[:, :, i] = pair_margins(s, y, q, pairs)
        for train, held in folds:
            cv[held, :, i] = pair_margins(s[train], y[train], s[held], pairs)
    for matrix, p in ((cv, reference_cv), (query, reference_query)):
        logp = np.log(np.maximum(p, 1e-12))
        matrix[:, :, -1] = np.clip(logp[:, left] - logp[:, right], -12.0, 12.0)
    view_losses, precision, shrink = ([], [], [])
    for edge, (i, j) in enumerate(pairs):
        a, b = (y == i, y == j)

        def loss(v):
            return 0.5 * (
                np.logaddexp(0.0, -v[a]).mean(axis=0)
                + np.logaddexp(0.0, v[b]).mean(axis=0)
            )

        n = int(a.sum() + b.sum())
        strength = n / (n + 6.0)
        view_losses.append(loss(cv[:, edge, :]))
        precision.append(
            strength * max(0.0, 1.0 - loss(cv[:, edge, :].mean(1)) / np.log(2.0))
        )
        shrink.append(strength)
    return dict(
        pairs=pairs,
        view_losses=np.asarray(view_losses),
        precision=np.asarray(precision),
        shrink=np.asarray(shrink),
        query_margins=query,
    )
