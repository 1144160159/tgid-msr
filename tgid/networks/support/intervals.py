from tgid.networks.support.event_matching import (
    prepare as support_event_matching_prepare,
)
import numpy as np


class VerifiedAvailability:
    """Resolve dataset row IDs to absolute physical PT starts and ends, masking ambiguous time."""

    def __init__(self, dataset, contract, *, target=False):
        import torch
        from tgid._resources import active_dataset

        self.path = active_dataset(dataset)["pt"]
        obj = torch.load(self.path, mmap=True, weights_only=False, map_location="cpu")
        use_original = (
            target and dataset == "ToN" and (contract.get("row_identity") != "current")
        )
        self.ids = (obj.original_pt_row if use_original else obj.row_id).numpy()
        self.start, self.end = (obj.start_time_ns.numpy(), obj.end_time_ns.numpy())
        self.verified = obj.real_time_valid.numpy()
        self.lookup = None

    def positions(self, ids):
        ids = np.asarray(ids, np.int64)
        if (
            (ids >= 0).all()
            and (ids < len(self.ids)).all()
            and np.array_equal(self.ids[ids], ids)
        ):
            return ids
        if self.lookup is None:
            valid = np.flatnonzero(self.ids >= 0)
            ix = valid[np.argsort(self.ids[valid], kind="stable")]
            if np.unique(self.ids[ix]).size != len(ix):
                raise ValueError("Ambiguous PT row identity")
            self.lookup = (self.ids[ix], ix)
        keys, positions = self.lookup
        loc = np.searchsorted(keys, ids)
        if (loc >= len(keys)).any() or not np.array_equal(keys[loc], ids):
            raise ValueError("Unknown PT row identity")
        return positions[loc]

    def intervals(self, ids, observed_seconds):
        pos = self.positions(ids)
        start, end = (self.start[pos], self.end[pos])
        seconds = start // 1000000000
        ok = (
            self.verified[pos]
            & (seconds > 0)
            & (seconds == np.asarray(observed_seconds))
        )
        return (np.where(ok, start, -1), np.where(ok & (end >= start), end, -1))


def prepare_completed(
    support, query, labels, parent, support_end_ns, *, support_start_ns
):
    """Keep the start-gap kernel and re-estimate its timescale and prior predictions from completed edges.

    ``support_start_ns`` and ``support_end_ns`` are the PT-verified intervals or -1. Both
    support and query event ``t`` fields contain previously verified integer start seconds or -1.
    """
    e = support_event_matching_prepare(support, query, labels, parent)
    source = np.asarray(support["t"])
    targets = np.r_[source, query["t"]]
    start, end = (np.asarray(support_start_ns), np.asarray(support_end_ns))
    if any(
        (
            x.shape != source.shape or not np.issubdtype(x.dtype, np.signedinteger)
            for x in (start, end)
        )
    ):
        raise ValueError(
            "A physical start/end interval is required for every support row"
        )
    exact = (
        (start > 0) & (source > 0) & (start // 1000000000 == source) & (end >= start)
    )
    finish = end // 1000000000
    past = (
        exact[None, :] & (targets[:, None] > 0) & (finish[None, :] < targets[:, None])
    )
    if np.any(past & ~e["past"]):
        raise ValueError("A completed history edge starts in the future")
    scale = np.zeros(len(targets))
    for i, before in enumerate(past):
        distinct_starts = np.unique(source[before])
        if len(distinct_starts) > 1:
            scale[i] = np.median(np.diff(distinct_starts))
    visible = past & (scale[:, None] > 0)
    gap = np.zeros(visible.shape)
    np.divide(
        targets[:, None].astype(np.float64) - source[None, :],
        scale[:, None],
        where=visible,
        out=gap,
    )
    e.update(
        past=past,
        visible=visible,
        gap=gap,
        start_only_edges=e["past"],
        support_complete=exact,
    )
    return e
