from functools import lru_cache
from itertools import combinations
from scipy.stats import rankdata
import numpy as np
from tgid.networks.support.statistics import predict_held_support
from tgid.networks.support.statistics import stratified_support_folds
import xgboost as xgb
import torch


@lru_cache(maxsize=1)
def balanced_labels():
    out = np.zeros((252, 10), dtype=float)
    for i, subset in enumerate(combinations(range(10), 5)):
        out[i, list(subset)] = 1.0
    return out


def support_test(similarity):
    k = np.array(similarity, dtype=float, copy=True)
    if k.shape != (10, 10) or not np.isfinite(k).all():
        raise ValueError("Expected ten finite labelled supports")
    np.fill_diagonal(k, np.nan)
    ranks = rankdata(k, axis=1, method="average", nan_policy="omit")
    np.fill_diagonal(ranks, 0.0)
    assignments = balanced_labels()
    na, nb = (5 - assignments, 4 + assignments)
    u = (assignments @ ranks.T - na * (na + 1) / 2) / (na * nb)
    oriented = (2 * assignments - 1) * (u - 0.5)
    accuracy = ((oriented > 1e-10) + 0.5 * (abs(oriented) <= 1e-10)).mean(1)
    observed = accuracy[0]
    tail = np.mean(accuracy >= observed - 1e-12)
    reliability = max(0.0, 2 * observed - 1) * (1 - tail)
    return (observed, tail, reliability)


def score_support(host, task, edges):
    x, y, ids = (
        task.support["x"],
        np.asarray(task.support_labels),
        np.asarray(task.support_row_ids),
    )
    fd = host.base.foundation
    tree = fd.raw.predict(
        xgb.DMatrix(task.support["numeric"], nthread=1),
        iteration_range=(0, int(fd.payload["raw"].get("inference_rounds", 0))),
    )
    h = np.sqrt(np.maximum(tree.astype(np.float64), 0.0))
    sim = h @ h.T
    wins = np.zeros(len(edges))
    losses = wins.copy()
    counts = wins.copy()
    for train, held in stratified_support_folds(y, ids):
        p = predict_held_support(host.base.reference.estimator, x, y, ids, train, held)
        for i, (a, b) in enumerate(edges):
            relevant = (y[held] == a) | (y[held] == b)
            sign = np.where(y[held][relevant] == a, 1.0, -1.0)
            dest = held[relevant]
            left = sim[np.ix_(dest, train[y[train] == a])]
            right = sim[np.ix_(dest, train[y[train] == b])]
            teacher = np.sign(left[:, :, None] - right[:, None, :]).mean((1, 2))
            diff = (
                np.sign(sign * teacher)
                - np.sign(sign * (p[relevant, a] - p[relevant, b]))
            ) / 2
            wins[i] += diff.clip(min=0).sum()
            losses[i] += (-diff).clip(min=0).sum()
            counts[i] += len(diff)
    assert (counts == 10).all()
    return (wins, losses)


def held_teacher(detector, task, folds, edges):
    fd = detector.base.foundation
    tree = fd.raw.predict(
        xgb.DMatrix(task.support["numeric"], nthread=1),
        iteration_range=(0, int(fd.payload["raw"].get("inference_rounds", 0))),
    )
    root = np.sqrt(np.maximum(np.asarray(tree, dtype=np.float64), 0))
    sim = root @ root.T
    labels = np.asarray(task.support_labels)
    result = np.empty((len(labels), len(edges)), dtype=np.float32)
    for train, held in folds:
        for i, (a, b) in enumerate(edges):
            left = sim[np.ix_(held, train[labels[train] == a])]
            right = sim[np.ix_(held, train[labels[train] == b])]
            k = left.shape[1]
            comparisons = left[:, :, None] - right[:, None, :]
            odds = (0.5 + k * ((np.sign(comparisons) + 1) / 2).mean(axis=(1, 2))) / (
                1 + k
            )
            result[held, i] = np.log(odds / (1 - odds))
    return result


def class_signal(tree, raw_support, labels, ids):
    y = np.asarray(labels)
    classes, counts = np.unique(y, return_counts=True)
    if not np.array_equal(classes, np.arange(len(classes))) or not np.all(counts == 5):
        raise ValueError("Five support flows per episodic class are required")
    n = len(y)
    raw = np.asarray(raw_support, dtype=np.float64)
    if len(raw) != n or not np.isfinite(raw).all():
        raise ValueError("Expected finite support statistics")
    root = np.sqrt(np.maximum(0.0, np.asarray(tree, dtype=np.float64)))
    similarity = root @ root[:n].T
    competition = np.zeros((len(classes), len(classes)))
    order = np.stack(
        [np.flatnonzero(y == c)[np.argsort(np.asarray(ids)[y == c])] for c in classes]
    )
    for held in order.T:
        train = np.ones(n, dtype=bool)
        train[held] = False
        scale = raw[train].std(0)
        active = scale > 1e-08
        x = (raw[:, active] - raw[train][:, active].mean(0)) / scale[active]
        centers = np.stack([x[train & (y == c)].mean(0) for c in classes])
        d = ((x[held, None, :] - centers[None, :, :]) ** 2).sum(-1)
        np.fill_diagonal(d, np.inf)
        ties = np.isclose(d, d.min(1, keepdims=True), rtol=1e-10, atol=1e-12)
        competition += ties / ties.sum(1, keepdims=True) / 5
    edges = np.array(list(combinations(classes, 2)))
    rel = []
    odds = []
    rival = []
    for a, b in edges:
        ix = np.r_[np.flatnonzero(y == a), np.flatnonzero(y == b)]
        _, _, r = support_test(similarity[np.ix_(ix, ix)])
        ranks = rankdata(similarity[n:, ix], axis=1, method="average")
        u = (ranks[:, :5].sum(1) - 15) / 25
        p = (0.5 + 5 * u) / 6
        rel.append(r)
        odds.append(np.log(p / (1 - p)))
        rival.append(0.5 * (competition[a, b] + competition[b, a]))
    rel = np.asarray(rel)
    rival = np.asarray(rival)
    score = rel * rival
    w = np.where(
        (score > 0) & np.isclose(score, score.max(), rtol=1e-10, atol=1e-12), score, 0.0
    )
    return (edges, np.array(odds).T, rel, rival, w)


def readout(p, e):
    edges, odds, _, _, weights = e
    logits = p.clamp_min(1e-30).log()
    correction = torch.zeros_like(logits)
    for edge in np.flatnonzero(weights):
        a, b = edges[edge]
        margin = logits[:, a] - logits[:, b]
        teacher = torch.as_tensor(odds[:, edge], device=p.device, dtype=p.dtype)
        shift = (
            0.25
            * float(weights[edge])
            * (teacher - margin).clamp(-3.0, 3.0)
            * (teacher * margin < 0)
        )
        correction[:, a] += shift / 2
        correction[:, b] -= shift / 2
    return (logits + correction).softmax(1)


pair_protected_joint_class_signal = class_signal


def teacher(host, task):
    fd = host.base.foundation
    numeric = np.concatenate([task.support["numeric"], task.query["numeric"]])
    rounds = int(fd.payload["raw"].get("inference_rounds", 0))
    pred = fd.raw.predict(xgb.DMatrix(numeric, nthread=1), iteration_range=(0, rounds))
    return pair_protected_joint_class_signal(
        pred,
        task.support["x"],
        task.support_labels,
        task.support_row_ids,
    )


source_teacher_teacher = teacher
pair_protected_joint_readout = readout


def retained(p, e, stat):
    w = e[4] * (stat[0] > stat[1])
    return (pair_protected_joint_readout(p, (*e[:4], w)), w)


def static_gate(host, task):
    e = source_teacher_teacher(host, task)
    return (e, score_support(host, task, e[0]))
