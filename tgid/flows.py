"""Read a released flow and its measured attributes entirely from the local data directory."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).resolve().parents[1] / "data"


@lru_cache(maxsize=1)
def input_fields():
    """Field spellings shared with the original CSV and PT schema."""
    return json.loads((DATA / "input_fields.json").read_text(encoding="utf-8"))


def row_positions(identity, rows):
    """Look up original PT row numbers, including unsorted and partially missing maps."""
    identity = np.asarray(identity, dtype=np.int64)
    rows = np.asarray(rows, dtype=np.int64)
    present = identity >= 0
    order = np.flatnonzero(present)[np.argsort(identity[present], kind="stable")]
    keys = identity[order]
    if len(np.unique(keys)) != len(keys):
        raise ValueError("Ambiguous original-to-current row identity")
    indices = np.searchsorted(keys, rows)
    if np.any(indices >= len(keys)) or not np.array_equal(keys[indices], rows):
        raise ValueError("A requested row has no current flow record")
    return order[indices]


class FlowDataset:
    def __init__(self, dataset):
        self.dataset = dataset
        self.info = json.loads((DATA / "datasets.json").read_text())[dataset]
        self.files = {k: DATA / v for k, v in self.info["files"].items()}
        with np.load(self.files["split"], allow_pickle=False) as z:
            self.a = {
                k: z[k]
                for k in (
                    "row_ids",
                    "src",
                    "dst",
                    "timestamp",
                    "attack",
                    "binary",
                    "train_ordered",
                    "validation_ordered",
                    "test_ordered",
                )
            }
        self.tr, self.va, self.te = (
            self.a[k + "_ordered"] for k in ("train", "validation", "test")
        )
        self.y = self.a["binary"]
        self.pt = torch.load(
            self.files["pt"], map_location="cpu", mmap=True, weights_only=False
        )
        np.testing.assert_array_equal(self.pt.row_id.numpy(), self.a["row_ids"])
        self.numeric = self.transport = None
        with np.load(self.files["hosts"], allow_pickle=False) as z:
            if "row_ids" in z:
                np.testing.assert_array_equal(z["row_ids"], self.a["row_ids"])
            self.hosts = {k: z[k] for k in ("source_host", "destination_host")}

    def observed(self):
        if self.numeric is not None:
            return
        if self.dataset == "ToN":
            self.numeric = np.load(self.files["numeric"], mmap_mode="r")
            self.transport = np.load(self.files["transport"], mmap_mode="r")
        else:
            with np.load(self.files["numeric"]) as z:
                np.testing.assert_array_equal(z["row_ids"], self.a["row_ids"])
                self.numeric = z["features"]
            with np.load(self.files["transport"]) as z:
                np.testing.assert_array_equal(z["row_ids"], self.a["row_ids"])
                raw = z["numeric"]
            fields = self.info["statistics"]
            protocol = next((s for s in ("Protocol", "PROTOCOL") if s in fields), None)
            protocol_values = (
                raw[:, fields.index(protocol)]
                if protocol
                else np.full(len(raw), np.nan)
            )
            self.transport = np.column_stack((protocol_values, raw[:, -2], raw[:, -1]))

    def attributes(self, positions):
        self.observed()
        ix = np.asarray(positions, dtype=np.int64)
        if ix.ndim != 1 or (ix < 0).any() or (ix >= len(self.y)).any():
            raise ValueError("Flow index outside registered data")
        return dict(
            x=self.pt.msg[ix].float().numpy(),
            e=self.pt.netfound_emb[ix].float().numpy(),
            **{k: self.a[k][ix] for k in ("src", "dst", "timestamp")},
            numeric=self.numeric[ix],
            transport=self.transport[ix],
            **{k: v[ix] for k, v in self.hosts.items()}
        )


def episode_inputs(contract, bindings):
    from tgid._checkpoint_api import LabelledSupportEpisode

    data = FlowDataset(contract["target"])
    if data.info.get("split_sha256") and contract.get("target_active_inputs_sha256") and data.info["split_sha256"] != contract["target_active_inputs_sha256"]:
        raise ValueError("Unexpected target split")
    ids = np.unique(
        np.concatenate([b[k] for b in bindings for k in ("support_ids", "query_ids")])
    )
    uses_original_row_ids = (
        contract["target"] == "ToN" and contract.get("row_identity") != "current"
    )
    row_ids = (
        data.pt.original_pt_row.numpy() if uses_original_row_ids else data.a["row_ids"]
    )
    attrs = data.attributes(row_positions(row_ids, ids))
    if contract["target_node_offset"]:
        source = FlowDataset(contract["source"])
        high = max(int(a.max(initial=-1)) for a in source.hosts.values()) + 1
        target_hosts = np.unique(
            np.concatenate([a[a >= 0] for a in data.hosts.values()])
        )
        if high + len(target_hosts) >= 2**31 - 1:
            raise ValueError("Foreign host namespace exceeds relation-key range")
        for k in ("src", "dst"):
            attrs[k] += contract["target_node_offset"]
        for k in ("source_host", "destination_host"):
            h = attrs[k]
            attrs[k] = np.where(h >= 0, high + np.searchsorted(target_hosts, h), -1)

    def rows(members):
        ix = np.searchsorted(ids, members)
        return {k: v[ix] for k, v in attrs.items()}

    return [
        LabelledSupportEpisode(
            rows(b["support_ids"]),
            rows(b["query_ids"]),
            b["support_labels"],
            b["support_ids"],
            b["query_ids"],
        )
        for b in bindings
    ]
