from itertools import combinations
import numpy as np

VIEW_NAMES = ("raw", "base", "latent", "posterior")


def _logsumexp(x, axis):
    peak = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(
        peak + np.log(np.exp(x - peak).sum(axis=axis, keepdims=True)), axis=axis
    )


def _coordinates(views, train, evaluate):
    blocks = []
    for name in VIEW_NAMES:
        values = views[name]
        if name == "posterior":
            values = np.sqrt(values)
        fit = values[train]
        center = fit.mean(axis=0)
        scale = fit.std(axis=0)
        active = scale > 1e-07 * np.maximum(1.0, np.abs(center))
        if active.any():
            scales = np.maximum(scale[active], 0.1 * np.median(scale[active]))
            blocks.append(
                np.clip(
                    (values[evaluate][:, active] - center[active]) / scales, -6.0, 6.0
                )
                / np.sqrt(active.sum())
            )
    if not blocks:
        return np.zeros((len(evaluate), 1))
    return np.hstack(blocks) / np.sqrt(len(blocks))


def _two_modes(points):
    """Exact minimum within-class SSE over 2+2 or 2+3, with a conservative rule for tied geometries."""
    n = len(points)
    if n not in (4, 5):
        raise ValueError("Inner folds need four rows and the complete class needs five")
    order = np.lexsort(points.T[::-1])
    v = points[order]
    mean = v.mean(axis=0)
    sse = np.square(v - mean).sum()
    candidates = []
    for pair in combinations(range(n), 2):
        if n == 4 and 0 not in pair:
            continue
        inside = np.zeros(n, dtype=bool)
        inside[list(pair)] = True
        groups = (v[inside], v[~inside])
        centers = np.stack([g.mean(axis=0) for g in groups])
        loss = sum((np.square(g - mu).sum() for (g, mu) in zip(groups, centers)))
        if n == 4:
            centers = centers[np.lexsort(centers.T[::-1])]
        candidates.append((loss, centers))
    lowest = min((loss for (loss, _) in candidates))
    tol = 1e-11 * max(1.0, sse)
    tied = [centers for (loss, centers) in candidates if loss <= lowest + tol]
    ambiguous = any(
        (not np.allclose(tied[0], cand, atol=1e-08, rtol=1e-08) for cand in tied[1:])
    )
    if sse - lowest <= tol or ambiguous:
        return (mean, np.stack((mean, mean)), np.array([n, 0]))
    sizes = np.array([2, n - 2])
    shrink = sizes[:, None] / (1.0 + sizes[:, None])
    centers = mean + shrink * (tied[0] - mean)
    return (mean, centers, sizes)


def _fit(views, labels, train, query):
    z = _coordinates(views, train, np.r_[train, query])
    fit, obs = (z[: len(train)], z[len(train) :])
    local = labels[train]
    fitted = [_two_modes(fit[local == c]) for c in np.arange(labels.max() + 1)]
    means, modes, sizes = (np.stack(items) for items in zip(*fitted))
    within = np.square(fit - means[local]).sum(axis=1).mean()
    total = np.square(fit - fit.mean(axis=0)).sum(axis=1).mean()
    radius = max(within, 0.05 * total, 1e-08)
    single = np.square(obs[:, None, :] - means).sum(axis=-1) / (2 * radius)
    multi = np.square(obs[:, None, None, :] - modes).sum(axis=-1) / (2 * radius)
    log_weight = np.full(sizes.shape, -np.inf)
    nonempty = sizes > 0
    np.log(sizes / sizes.sum(axis=1, keepdims=True), out=log_weight, where=nonempty)
    return dict(single=single, multi=multi, log_weight=log_weight, sizes=sizes)


def prepare(views, labels, ids, parent):
    labels, ids = (np.asarray(labels), np.asarray(ids))
    parent = np.asarray(parent, dtype=np.float64)
    if labels.ndim != 1 or not len(labels) or labels.dtype.kind not in "iu":
        raise ValueError("Integer support labels are required")
    cls, counts = np.unique(labels, return_counts=True)
    if (
        len(cls) < 2
        or not np.array_equal(cls, np.arange(len(cls)))
        or (not np.all(counts == 5))
    ):
        raise ValueError(
            "Exactly five labelled support rows per local class are required"
        )
    if (
        ids.shape != labels.shape
        or ids.dtype.kind not in "iu"
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError(
            "Unique integer support IDs are required for the registered folds"
        )
    if (
        parent.ndim != 2
        or parent.shape[1] != len(cls)
        or len(parent) == 0
        or (not np.isfinite(parent).all())
        or (parent < 0).any()
        or (not np.allclose(parent.sum(axis=1), 1.0, atol=2e-06, rtol=0))
    ):
        raise ValueError("Invalid frozen parent probabilities")
    ns = len(labels)
    data = {key: np.asarray(views[key], dtype=np.float64) for key in VIEW_NAMES}
    if any(
        (
            v.ndim != 2 or len(v) != ns + len(parent) or (not np.isfinite(v).all())
            for v in data.values()
        )
    ):
        raise ValueError("All observed views must follow support then query order")
    if (data["posterior"] < 0).any() or not np.allclose(
        data["posterior"].sum(1), 1.0, atol=2e-05
    ):
        raise ValueError("Source posterior must contain normalized probabilities")
    rows = [np.flatnonzero(labels == c) for c in cls]
    rows = [ix[np.argsort(ids[ix], kind="stable")] for ix in rows]
    folds = []
    for held in np.stack(rows).T:
        train = np.setdiff1d(np.arange(ns), held)
        folds.append((held, _fit(data, labels, train, held)))
    full = _fit(data, labels, np.arange(ns), np.arange(ns, ns + len(parent)))
    return dict(
        parent=parent, labels=labels, full=full, folds=folds, temperature_fits={}
    )


def _scores(fit, temperature):
    one = -fit["single"] / temperature
    two = _logsumexp(fit["log_weight"][None, :, :] - fit["multi"] / temperature, axis=2)
    return (one, two)


def _held_risk(e, temperature):
    y = e["labels"]
    k = e["parent"].shape[1]
    one, two = (np.empty((len(y), k)), np.empty((len(y), k)))
    for held, fit in e["folds"]:
        one[held], two[held] = _scores(fit, temperature)
    risk_single, risk_two = ([], [])
    for c in range(k):
        target = y == c
        rival = _logsumexp(np.delete(one, c, axis=1), axis=1)
        for scores, risks in ((one, risk_single), (two, risk_two)):
            margin = scores[:, c] - rival
            risks.append(
                0.5
                * (
                    np.logaddexp(0.0, -margin[target]).mean()
                    + np.logaddexp(0.0, margin[~target]).mean()
                )
            )
    gain = np.asarray(risk_single) - np.asarray(risk_two)
    weight = np.tanh(2.5 * np.maximum(0.0, gain))
    return dict(
        single_risk=np.asarray(risk_single),
        two_risk=np.asarray(risk_two),
        gain=gain,
        weight=weight,
    )


def _components(e, params):
    temp, strength = (params["temperature"], params["strength"])
    if not np.isfinite([temp, strength]).all() or min(temp, strength) <= 0:
        raise ValueError("Temperature and signal weight must be positive")
    if temp not in e["temperature_fits"]:
        e["temperature_fits"][temp] = _held_risk(e, temp)
    risk = e["temperature_fits"][temp]
    one, two = _scores(e["full"], temp)
    return (strength, one, one + risk["weight"] * (two - one), risk)
