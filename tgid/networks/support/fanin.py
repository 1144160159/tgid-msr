import numpy as np


def observations(attributes, seconds):
    tr = np.asarray(attributes["transport"])
    return dict(
        t=np.asarray(seconds, dtype=np.int64),
        src=np.asarray(attributes["source_host"]),
        dst=np.asarray(attributes["destination_host"]),
        proto=tr[:, 0],
        port=tr[:, 2],
    )


def subset(values, ix):
    return {key: v[ix] for (key, v) in values.items()}


def events(history, targets):
    """Bin source-host cardinalities at a destination and at a destination service, with observed exposure."""
    usable = (
        (history["t"] > 0)
        & np.isfinite(history["src"])
        & (history["src"] >= 0)
        & np.isfinite(history["dst"])
        & (history["dst"] >= 0)
    )

    def service_valid(fields):
        return (
            np.isfinite(fields["proto"])
            & (fields["proto"] >= 0)
            & (fields["proto"] <= 255)
            & np.isfinite(fields["port"])
            & (fields["port"] >= 0)
            & (fields["port"] <= 65535)
        )

    has_service = service_valid(history)
    target_service = service_valid(targets)
    bins = np.full((len(targets["t"]), 2), -1, dtype=np.int8)
    levels = np.zeros_like(bins)
    for j, t in enumerate(targets["t"]):
        if t <= 0 or not np.isfinite(targets["dst"][j]) or targets["dst"][j] < 0:
            continue
        earlier = usable & (history["t"] < t)
        dest = history["dst"] == targets["dst"][j]
        same_service = (history["proto"] == targets["proto"][j]) & (
            history["port"] == targets["port"][j]
        )
        for view, mask in enumerate((earlier, earlier & has_service)):
            n = int(mask.sum())
            if n and (view == 0 or target_service[j]):
                matching = mask & dest
                if view == 1:
                    matching &= same_service
                cardinality = np.unique(history["src"][matching]).size
                bins[j, view] = min(3, cardinality)
                levels[j, view] = int(n >= 8)
    return (bins, levels)


def likelihood(training, train_labels, observed, k, mass):
    """Balanced local classes; shrink each exposure stratum towards a background-smoothed class distribution."""
    train_bins, train_exposure = training
    query_bins, query_exposure = observed
    log_likelihood = np.zeros((len(query_bins), k, 2))
    for view in range(2):
        ok = train_bins[:, view] >= 0
        if not ok.any():
            continue
        counts = np.zeros((k, 2, 4))
        np.add.at(
            counts,
            (train_labels[ok], train_exposure[ok, view], train_bins[ok, view]),
            1.0,
        )
        shared = counts.sum(axis=(0, 1)) + 1.0
        shared /= shared.sum()
        by_class = counts.sum(axis=1) + mass * shared
        by_class /= by_class.sum(axis=1, keepdims=True)
        local = counts + mass * by_class[:, None, :]
        local /= local.sum(axis=2, keepdims=True)
        valid = query_bins[:, view] >= 0
        log_likelihood[valid, :, view] = np.log(
            local[:, query_exposure[valid, view], query_bins[valid, view]].T
        )
    return log_likelihood


def held_groups(labels, ids, k):
    """Hold one per available local class, using only support preceding the query cutoff."""
    groups = [np.flatnonzero(labels == c) for c in range(k)]
    ordered = [g[np.argsort(ids[g], kind="stable")] for g in groups]
    for fold in range(max(map(len, ordered), default=0)):
        held = np.asarray([g[fold] for g in ordered if fold < len(g)], dtype=int)
        keep = np.ones(len(labels), dtype=bool)
        keep[held] = False
        yield (np.flatnonzero(keep), held)
