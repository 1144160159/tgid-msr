from dataclasses import dataclass
from dataclasses import field
from itertools import combinations
from tgid.networks.support.intervals import prepare_completed
from tgid.networks.support.event_scores import prepare as mark_terms
from tgid.networks.support.event_matching import shift as support_event_matching_shift
from tgid.networks.support.multimode import (
    _components as support_multimode_clusters__components,
)
from tgid.networks.support.multimode import (
    prepare as support_multimode_clusters_prepare,
)
from tgid.networks.support.event_scores import EpisodeProbabilities
from tgid.networks.support.event_scores import Weights as EventWeights
from tgid.networks.support.fanin import events as support_temporal_fanin_events
from tgid.networks.support.fanin import (
    held_groups as support_temporal_fanin_held_groups,
)
from tgid.networks.support.fanin import likelihood as support_temporal_fanin_likelihood
from tgid.networks.support.fanin import subset as support_temporal_fanin_subset
from scipy.special import softmax
import numpy as np
from scipy.special import logsumexp

BASE_EVENT_STRENGTH = 4.434054527073156


BASE_EVENT = EventWeights(prior_mass=6.0, strength=BASE_EVENT_STRENGTH)


BASE_GEOMETRY_TEMPERATURE = 0.825


def _fanin_pair_terms(support, query, labels, ids, k):
    """Keep the per-pair temporal log odds before multiplication by current parent probabilities."""
    pairs = tuple(combinations(range(k), 2))
    terms = np.zeros((len(query["t"]), len(pairs)), dtype=np.float64)
    groups = {}
    st = np.asarray(support["t"])
    for i, t in enumerate(query["t"]):
        if t > 0:
            before = tuple(np.flatnonzero((st > 0) & (st < t)))
            if before:
                groups.setdefault(before, []).append(i)
    for before, current in groups.items():
        selected = np.asarray(before)
        h = support_temporal_fanin_subset(support, selected)
        q = support_temporal_fanin_subset(query, current)
        y = labels[selected]
        hist = support_temporal_fanin_events(h, h)
        observed = support_temporal_fanin_events(h, q)
        held = np.zeros((len(y), k, 2))
        for train, test in support_temporal_fanin_held_groups(y, ids[selected], k):
            history = support_temporal_fanin_subset(h, train)
            held[test] = support_temporal_fanin_likelihood(
                support_temporal_fanin_events(history, history),
                y[train],
                support_temporal_fanin_events(
                    history, support_temporal_fanin_subset(h, test)
                ),
                k,
                3.0,
            )
        score = support_temporal_fanin_likelihood(hist, y, observed, k, 3.0)
        for edge, (a, b) in enumerate(pairs):
            left, right = (y == a, y == b)
            n = min(int(left.sum()), int(right.sum()))
            if n < 2:
                continue
            cv = held[:, a] - held[:, b]
            risk = 0.5 * (
                np.logaddexp(0.0, -cv[left]).mean(0)
                + np.logaddexp(0.0, cv[right]).mean(0)
            )
            reliability = n / (n + 2.0) * np.maximum(0.0, 1.0 - risk / np.log(2.0))
            margin = np.clip(score[:, a] - score[:, b], -3.0, 3.0)
            terms[current, edge] = margin @ reliability / (1.0 + reliability.sum())
    return terms


@dataclass
class Encoded:
    incumbent: np.ndarray
    anchor: np.ndarray
    pairs: tuple
    margins: np.ndarray
    precision: np.ndarray
    fanin_pair_terms: np.ndarray
    prototype_scores: np.ndarray
    event_delta: np.ndarray
    _pair_cache: dict = field(default_factory=dict, init=False, repr=False)
    _fan_cache: dict = field(default_factory=dict, init=False, repr=False)
    _proto_cache: dict = field(default_factory=dict, init=False, repr=False)


def _assemble(pair, raw, support, query, labels, ids, start, end):
    labels = np.asarray(labels)
    ids = np.asarray(ids)
    k = len(np.unique(labels))
    geo = support_multimode_clusters_prepare(raw, labels, ids, pair["anchor"])
    _, _, proto_scores, _ = support_multimode_clusters__components(
        geo, dict(temperature=BASE_GEOMETRY_TEMPERATURE, strength=0.625)
    )
    base_events = prepare_completed(
        support, query, labels, pair["anchor"], end, support_start_ns=start
    )
    marked, prior, receiver, sender = mark_terms(base_events, support, query)
    sender = 3.0 * (sender > 0) + 6.0 * (sender == 7)
    native = EpisodeProbabilities(geo, (marked, prior, receiver, sender))
    event_delta = support_event_matching_shift(
        native._kernel(BASE_EVENT), 2.0, "joint"
    )["delta"]
    pair_weights = softmax(-4.0 * pair["shrink"][:, None] * pair["view_losses"], axis=1)
    margins = np.einsum("qev,ev->qe", pair["query_margins"], pair_weights)
    return Encoded(
        pair["incumbent"],
        pair["anchor"],
        tuple(pair["pairs"]),
        margins,
        pair["precision"],
        _fanin_pair_terms(support, query, labels, ids, k),
        proto_scores,
        event_delta,
    )


def solve_class_scores(encoded, rows):
    """Exact equations of Encoded.predict with a leading numerical profile axis."""
    weights = rows[:, :, None, None]
    share, pair, fan, proto, event = weights.transpose(1, 0, 2, 3)
    p = (1 - share) * encoded.anchor + share * encoded.incumbent
    k = p.shape[-1]
    E = np.eye(k)
    edges = np.asarray(encoded.pairs)
    a, b = edges.T
    incidence = E[a] - E[b]
    coeff = pair * (encoded.precision[:, None] * incidence)
    system = E + incidence.T @ coeff
    logits = np.log(np.maximum(p, 1e-12))
    rhs = logits - logits.mean(-1, keepdims=True) + encoded.margins @ coeff
    p = softmax(
        np.linalg.solve(system, rhs.transpose(0, 2, 1)).transpose(0, 2, 1), axis=-1
    )
    change = np.zeros_like(p)
    for j, (left, right) in enumerate(edges):
        terms = encoded.fanin_pair_terms[:, j]
        change[:, :, left] += (
            p[:, :, right] * terms / np.maximum(1 - p[:, :, left], 1e-09)
        )
        change[:, :, right] -= (
            p[:, :, left] * terms / np.maximum(1 - p[:, :, right], 1e-09)
        )
    active = np.ptp(change, axis=-1) > 0
    p = np.where(
        active[..., None],
        softmax(np.log(np.maximum(p, 1e-30)) + np.clip(fan * change, -3, 3), axis=-1),
        p,
    )
    scores = encoded.prototype_scores
    logits = np.log(np.maximum(p, 1e-300)) + proto * np.clip(
        scores - scores.mean(axis=1, keepdims=True), -4, 4
    )
    p = np.exp(logits - logsumexp(logits, axis=-1, keepdims=True))
    d = encoded.event_delta
    return np.where(
        (np.ptp(d, axis=1) > 0)[None, :, None],
        softmax(np.log(np.maximum(p, 1e-300)) + event * d, axis=-1),
        p,
    )

sdse_batch = solve_class_scores
