from tgid.networks.support.fanin import observations
from scipy.special import expit
from scipy.special import softmax
import numpy as np

BANDWIDTHS = (0.5, 2.0, 8.0)


VIEWS = ("joint", "time_only", "endpoint_only")


FIELDS = ("t", "src", "dst", "proto", "port")


def collect(task, clock):
    """Read observable fields. Row IDs resolve a verified clock and have no numerical role."""
    return tuple(
        (
            observations(attrs, clock(ids, attrs["timestamp"]))
            for (attrs, ids) in (
                (task.support, task.support_row_ids),
                (task.query, task.query_row_ids),
            )
        )
    )


def _same(support, target, field, limit):
    a, b = (support[field], target[field])
    valid = (np.isfinite(a) & (a >= 0) & (a <= limit))[None, :] & (
        np.isfinite(b) & (b >= 0) & (b <= limit)
    )[:, None]
    return valid & (a[None, :] == b[:, None])


def _mark(support, target):
    src = _same(support, target, "src", np.inf)
    dst = _same(support, target, "dst", np.inf)
    proto = _same(support, target, "proto", 255)
    port = _same(support, target, "port", 65535)
    return (
        1.0
        + proto
        + 3.0 * src
        + 3.0 * dst
        + 4.0 * (dst & proto & port)
        + 4.0 * (dst & src)
    )


def prepare(support, query, labels, parent):
    y = np.asarray(labels)
    p = np.asarray(parent, dtype=np.float64)
    if (
        p.ndim != 2
        or not len(p)
        or np.any(p < 0)
        or (not np.isfinite(p).all())
        or (not np.allclose(p.sum(1), 1.0, atol=2e-06, rtol=0))
    ):
        raise ValueError("Invalid parent probabilities")
    k = p.shape[1]
    if (
        y.ndim != 1
        or y.dtype.kind not in "iu"
        or k < 2
        or (not np.array_equal(np.unique(y), np.arange(k)))
        or (not np.all(np.bincount(y) == 5))
    ):
        raise ValueError("Each local class requires five labelled supports")
    if any(
        (
            np.shape(events[f]) != (n,)
            for (events, n) in ((support, len(y)), (query, len(p)))
            for f in FIELDS
        )
    ):
        raise ValueError("Unexpected event attributes")
    support = {f: np.asarray(support[f]) for f in FIELDS}
    rows = {f: np.r_[support[f], query[f]] for f in FIELDS}
    if rows["t"].dtype.kind not in "iu":
        raise ValueError("Verified timestamps must be integer seconds")
    times = support["t"]
    past = (times[None, :] > 0) & (times[None, :] < rows["t"][:, None])
    scale = np.zeros(len(rows["t"]))
    for i, mask in enumerate(past):
        gaps = np.diff(np.unique(times[mask]))
        if len(gaps):
            scale[i] = np.median(gaps)
    visible = past & (scale[:, None] > 0)
    elapsed = np.zeros(visible.shape, dtype=np.float64)
    np.divide(
        rows["t"][:, None].astype(np.float64) - times[None, :],
        scale[:, None],
        out=elapsed,
        where=visible,
    )
    return dict(
        parent=p,
        labels=y,
        past=past,
        visible=visible,
        gap=elapsed,
        mark=_mark(support, rows),
        valid_query_seconds=rows["t"][len(y) :] > 0,
        shifts={},
    )


def shift(e, bandwidth, view):
    if bandwidth not in BANDWIDTHS or view not in VIEWS:
        raise ValueError("Unregistered support kernel")
    key = (bandwidth, view)
    if key in e["shifts"]:
        return e["shifts"][key]
    y = e["labels"]
    n, k = (len(y), e["parent"].shape[1])
    weights = e["visible"] * (
        1.0 if view == "endpoint_only" else np.exp(-e["gap"] / bandwidth)
    )
    if view != "time_only":
        marked = weights * e["mark"]
        normalizer = np.ones(len(marked))
        mass = marked.sum(1)
        np.divide(weights.sum(1), mass, out=normalizer, where=mass > 0)
        weights = marked * normalizer[:, None]
    counts = weights @ np.eye(k)[y]
    log_intensity = np.log1p(k * counts)
    held_predictions = softmax(log_intensity[:n], axis=1)
    held_gain = np.log(k * held_predictions[np.arange(n), y]).clip(
        -np.log(k), np.log(k)
    )
    informative = weights[:n].sum(1) > 1e-12
    before = e["past"][n:] & informative[None, :]
    trust = expit(before @ held_gain / np.sqrt(1.0 + before.sum(1)))
    scores = log_intensity[n:]
    delta = trust[:, None] * np.clip(scores - scores.mean(1, keepdims=True), -3.0, 3.0)
    result = dict(delta=delta, trust=trust, effective_mass=weights[n:].sum(1))
    e["shifts"][key] = result
    return result
