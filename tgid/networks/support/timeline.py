from tgid._resources import active_dataset
import numpy as np
import torch


class VerifiedClock:
    """Return the established second only if confirmed by the PT real-time mask and original timestamp."""

    def __init__(self, dataset, contract, target=False):
        self.path = active_dataset(dataset)["pt"]
        self.original = (
            target and dataset == "ToN" and (contract.get("row_identity") != "current")
        )
        self.lookup = None

    def __call__(self, ids, observed):
        if self.lookup is None:
            pt = torch.load(
                self.path, mmap=True, weights_only=False, map_location="cpu"
            )
            identity = (pt.original_pt_row if self.original else pt.row_id).numpy()
            eligible = np.flatnonzero(identity >= 0)
            index = eligible[np.argsort(identity[eligible], kind="stable")]
            keys = identity[index]
            if len(keys) > 1 and (keys[1:] == keys[:-1]).any():
                raise ValueError(
                    "Ambiguous row identity in the physical timestamp sidecar"
                )
            self.lookup = (
                keys,
                index,
                pt.real_time_valid.numpy(),
                pt.start_time_ns.numpy(),
            )
        keys, index, valid, stamp = self.lookup
        pos = np.searchsorted(keys, ids)
        if np.any(pos == len(keys)) or not np.array_equal(keys[pos], ids):
            raise ValueError("Physical timestamp is missing its row mapping")
        row = index[pos]
        seconds = stamp[row] // 1000000000
        return np.where(
            valid[row] & (seconds > 0) & (np.asarray(observed) == seconds), seconds, -1
        )
