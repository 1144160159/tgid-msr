"""Assemble aligned model inputs for BoT, CSE, Edge, and UNSW by registered row ID."""

import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch_geometric.data import TemporalData


def load_pt(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False)


def aligned_flows(folder):
    """Pair row i with its statistical vector, row metadata, and frozen embedding while preserving timestamps and validity flags."""
    aligned = folder / "flow_sources/aligned"
    ledger = load_pt(aligned / "row_fields.pt")
    stats = load_pt(folder / "flow_sources/parent.pt").msg
    embeddings = np.load(aligned / "netfound.npy", mmap_mode="c", allow_pickle=False)
    np.testing.assert_array_equal(ledger["row_id"].numpy(), np.arange(len(stats)))
    if embeddings.shape != (len(stats), 768):
        raise ValueError("Expected one 768-dimensional embedding per original row")
    return TemporalData(**ledger, msg=stats, netfound_emb=torch.from_numpy(embeddings))


def extract_alignment(folder):
    # Some unresolved CSE rows have a stored candidate vector. Preserve the
    # recorded vector and the validity flag separately.
    flow = load_pt(folder / "flows.pt")
    target = folder / "flow_sources/aligned"
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        out = Path(temp)
        np.save(out / "netfound.npy", flow.netfound_emb.numpy(), allow_pickle=False)
        ledger = flow.to_dict()
        del ledger["msg"], ledger["netfound_emb"]
        torch.save(ledger, out / "row_fields.pt")
        np.testing.assert_array_equal(
            load_pt(folder / "flow_sources/parent.pt").msg.numpy(), flow.msg.numpy()
        )
        os.rename(out, target)
