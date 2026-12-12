import numpy as np
from scipy.stats import rankdata
from typing import Any
from typing import Iterable
import hashlib


class FiniteTransform:

    def __init__(self, original):
        self.original = original
        self.nonfinite_events = 0

    def transform(self, values, *args, **kwargs):
        with np.errstate(over="ignore", invalid="ignore"):
            result = self.original.transform(values, *args, **kwargs)
        if not np.isfinite(result).all():
            self.nonfinite_events += 1
            raise ValueError(
                "Nonfinite power transform; use the existing fitted-support-range fallback"
            )
        return result

    def __getattr__(self, name):
        return getattr(self.original, name)


class FiniteReferenceEstimator:

    def __init__(self, estimator):
        self.estimator = estimator
        self.normalization_order = None

    def fit(self, *args, **kwargs):
        self.estimator.fit(*args, **kwargs)
        generator = self.estimator.ensemble_generator_
        if self.normalization_order is not None:
            for name in (
                "ensemble_configs_",
                "feature_shuffles_",
                "class_shuffles_",
                "preprocessors_",
            ):
                mapping = getattr(generator, name)
                ordered = [key for key in self.normalization_order if key in mapping]
                if len(ordered) != len(mapping):
                    raise ValueError(
                        "Unexpected statistical normalization method in the registered model"
                    )
                setattr(
                    generator,
                    name,
                    type(mapping)(((key, mapping[key]) for key in ordered)),
                )
        for pipeline in generator.preprocessors_.values():
            if pipeline.normalization_method == "power":
                pipeline.normalizer_ = FiniteTransform(pipeline.normalizer_)
        return self

    def predict_proba(self, *args, **kwargs):
        return self.estimator.predict_proba(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.estimator, name)


def require_valid(value, message):
    if not value:
        raise ValueError(message)


def stratified_support_folds(labels, support_ids):
    """One held-out row per class. IDs fix splits; they are never features."""
    y = np.asarray(labels, dtype=np.int64)
    ids = np.asarray(support_ids, dtype=np.int64)
    classes, counts = np.unique(y, return_counts=True)
    require_valid(
        len(y) == len(ids) and len(set(ids)) == len(ids), "Support identity mismatch"
    )
    require_valid(
        np.array_equal(classes, np.arange(len(classes)))
        and np.all(counts == counts[0])
        and (counts[0] >= 3),
        "Expected balanced support with at least three shots",
    )
    per_class = [
        np.flatnonzero(y == c)[np.argsort(ids[y == c], kind="stable")] for c in classes
    ]
    folds = []
    for k in range(int(counts[0])):
        held = np.asarray([rows[k] for rows in per_class])
        train = np.flatnonzero(~np.isin(np.arange(len(y)), held))
        folds.append((train, held))
    require_valid(
        np.array_equal(
            np.sort(np.concatenate([b for (a, b) in folds])), np.arange(len(y))
        ),
        "Each support must be held out exactly once",
    )
    return folds


def require_episode(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def checked_probabilities(value: Any, nquery: int, way: int) -> np.ndarray:
    probability = np.array(value, dtype=np.float64, copy=True)
    require_episode(
        probability.shape == (nquery, way), "expert probability shape changed"
    )
    require_episode(
        np.isfinite(probability).all() and np.all(probability >= 0),
        "expert probabilities must be finite and nonnegative",
    )
    totals = probability.sum(axis=1)
    require_episode(
        np.all(totals > 0) and np.allclose(totals, 1.0, rtol=1e-05, atol=1e-07),
        "expert probabilities are not normalized",
    )
    probability /= totals[:, None]
    output = probability.astype(np.float32)
    require_episode(np.isfinite(output).all(), "expert probability cast is nonfinite")
    return output


def ordered_rows(row_ids: Iterable[int]) -> np.ndarray:
    values = list(map(int, row_ids))
    require_episode(
        len(values) > 0 and len(set(values)) == len(values),
        "query rows are empty or non-unique",
    )
    # Preserve the registered hash namespace so support-fit row order is identical.
    hashes = [
        hashlib.blake2b(f"da-fdids-quota-v1:{value}".encode(), digest_size=16).digest()
        for value in values
    ]
    return np.asarray(
        sorted(range(len(values)), key=lambda i: hashes[i]), dtype=np.int64
    )


def predict_held_support(model, x, sy, ids, train, held):
    """Fit only retained support labels; canonical encoding follows the registered statistical reference."""
    train = np.asarray(train)
    held = np.asarray(held)
    sy = np.asarray(sy)
    ids = np.asarray(ids)
    if np.intersect1d(train, held).size:
        raise ValueError("Held support leaked into fit")
    tr = train[ordered_rows(ids[train])]
    te = held[ordered_rows(ids[held])]
    mapping = {}
    for label in sy[tr]:
        if int(label) not in mapping:
            mapping[int(label)] = len(mapping)
    way = int(sy.max()) + 1
    if set(mapping) != set(range(way)):
        raise ValueError("Cross-fit lost a class")
    model.fit(
        np.ascontiguousarray(x[tr], dtype=np.float32),
        np.asarray([mapping[int(y)] for y in sy[tr]]),
    )
    p = checked_probabilities(
        model.predict_proba(np.ascontiguousarray(x[te], dtype=np.float32)), len(te), way
    )
    classes = list(map(int, model.classes_))
    p = p[:, [classes.index(mapping[c]) for c in range(way)]]
    lookup = {int(row): i for (i, row) in enumerate(te)}
    return p[[lookup[int(row)] for row in held]]


def feature_ranks(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2 or (not np.isfinite(x).all()):
        raise ValueError("Expected finite episode feature matrix")
    z = (rankdata(x, method="average", axis=0) - 1) / (len(x) - 1)
    z[:, x.max(0) == x.min(0)] = 0.0
    return z.astype(np.float32)


def positive_stack(probabilities, labels, max_steps=100):
    """Solve the existing strictly convex stacking objective by feasible Newton.

    Same one-unit log barrier as the old SLSQP objective; all views remain
    positive. The equality-constrained direction stays on the simplex.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if (
        p.ndim != 3
        or p.shape[1] != len(y)
        or (not len(y))
        or (not np.isfinite(p).all())
    ):
        raise ValueError("Invalid support probabilities")
    m, n, k = p.shape
    if (
        m < 2
        or y.min() < 0
        or y.max() >= k
        or (p < 0).any()
        or (not np.allclose(p.sum(-1), 1, atol=2e-06))
    ):
        raise ValueError("Invalid simplex/labels")
    a = np.maximum(p[:, np.arange(n), y].T, 1e-12)

    def objective(w):
        mixture = a @ w
        g = -(a / mixture[:, None]).sum(0) - 1 / (m * w)
        h = (a / mixture[:, None]).T @ (a / mixture[:, None]) + np.diag(1 / (m * w * w))
        return (float(-np.log(mixture).sum() - np.log(w).mean()), g, h)

    w = np.full(m, 1 / m)
    initial = objective(w)[0]
    for iteration in range(max_steps):
        value, gradient, hessian = objective(w)
        if np.ptp(gradient) < 1e-07:
            break
        system = np.block(
            [[hessian, np.ones((m, 1))], [np.ones((1, m)), np.zeros((1, 1))]]
        )
        direction = np.linalg.solve(system, np.r_[-gradient, 0.0])[:m]
        descent = float(gradient @ direction)
        if -descent < 1e-14:
            break
        negative = direction < 0
        step = (
            min(1.0, 0.99 * float(np.min(-w[negative] / direction[negative])))
            if negative.any()
            else 1.0
        )
        while step > 1e-14:
            candidate = w + step * direction
            if (
                np.all(candidate > 0)
                and objective(candidate)[0] <= value + 0.0001 * step * descent
            ):
                w = candidate / candidate.sum()
                break
            step *= 0.5
        else:
            raise ArithmeticError("Feasible Newton line search failed")
    value, gradient, _ = objective(w)
    stationarity = float(np.ptp(gradient))
    if (w <= 0).any() or value > initial + 1e-08 or stationarity > 0.0001:
        raise ArithmeticError(f"Unconverged positive stacking: {stationarity}")
    return (
        w,
        dict(
            objective_before=initial,
            objective_after=value,
            stationarity_error=stationarity,
            iterations=iteration + 1,
            query_labels_used=False,
        ),
    )


def two_view_weights(weights, second_view_odds):
    """Multiply the fitted odds of the second view, preserving both simplex weights."""
    if not np.isfinite(second_view_odds) or second_view_odds <= 0:
        raise ValueError("The second-view odds must be finite and positive")
    if second_view_odds == 1.0:
        return weights
    weighted = weights * np.array([1.0, second_view_odds])
    return weighted / weighted.sum()


def rank_mixture_weights(weights, rank_odds):
    return two_view_weights(weights, rank_odds)


def combine_reference_views(basis, rank_odds):
    weights = rank_mixture_weights(basis["weights"], rank_odds)
    query = np.einsum("m,mnc->nc", weights, basis["query_views"])
    cv = basis["cv_views"]
    heldout = np.empty(cv.shape[1:])
    for rows, w in basis["folds"]:
        heldout[rows] = np.einsum(
            "m,mnc->nc", rank_mixture_weights(w, rank_odds), cv[:, rows]
        )
    return (query.astype(np.float32), heldout.astype(np.float32))


class StatisticalReference:
    """No target optimization of network weights; fit TabICL support contexts.

    Outer held labels do not enter either their expert context OR their stacking
    weights. Inner folds fit the mixture for each outer training subset.
    """

    def __init__(self, estimator):
        self.estimator = estimator
        self.rank_odds = 1.0

    def __call__(self, raw, sy, support_ids, query_ids, *, return_basis=False):
        raw, sy = (np.asarray(raw), np.asarray(sy, dtype=np.int64))
        ids = np.r_[support_ids, query_ids]
        ns = len(sy)
        way = int(sy.max()) + 1
        if len(raw) != len(ids) or len(np.unique(ids)) != len(ids):
            raise ValueError("Statistical signal row mismatch")
        views = (raw, feature_ranks(raw))
        train_all = np.arange(ns)
        query = np.arange(ns, len(ids))
        masked = np.r_[sy, np.full(len(query), -1, dtype=np.int64)]
        folds = stratified_support_folds(sy, ids[:ns])
        cv = np.empty((2, ns, way))
        pred = []
        for v, values in enumerate(views):
            for train, held in folds:
                cv[v, held] = predict_held_support(
                    self.estimator, values[:ns], sy, ids[:ns], train, held
                )
            pred.append(
                predict_held_support(
                    self.estimator, values, masked, ids, train_all, query
                )
            )
        weights, certificate = positive_stack(cv, sy)
        basis = dict(
            query_views=np.asarray(pred), cv_views=cv, weights=weights, folds=[]
        )
        certificates = []
        for train, held in folds:
            inner = np.empty((2, len(train), way))
            for v, values in enumerate(views):
                for inner_train, inner_held in stratified_support_folds(
                    sy[train], ids[train]
                ):
                    inner[v, inner_held] = predict_held_support(
                        self.estimator,
                        values[train],
                        sy[train],
                        ids[train],
                        inner_train,
                        inner_held,
                    )
            w, cert = positive_stack(inner, sy[train])
            basis["folds"].append((held, w))
            certificates.append(
                dict(
                    train_ids=ids[train].tolist(),
                    held_ids=ids[held].tolist(),
                    weights=rank_mixture_weights(w, self.rank_odds).tolist(),
                    fit=cert,
                )
            )
        reference_query, reference_cv = combine_reference_views(basis, self.rank_odds)
        result = dict(
            query=reference_query,
            support_cv=reference_cv,
            weights=rank_mixture_weights(weights, self.rank_odds).tolist(),
            fit=certificate,
            nested_folds=certificates,
            query_labels_used=False,
            rank_scope="unlabelled complete task, retained rank-view semantics",
        )
        if return_basis:
            result["basis"] = basis
        return result
