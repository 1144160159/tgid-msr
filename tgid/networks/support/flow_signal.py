from tgid.networks.foundation.detector import FoundationDetector
from tgid.networks.foundation.flow_memory import collect_native
import numpy as np
import torch


def signal_vector(class_signal, probability):
    """Three dimension-balanced views; full foundation decision enters continuously."""
    graph = np.asarray(class_signal["boosted_features"][:, :192], dtype=np.float32)
    relation = np.asarray(class_signal["latent"], dtype=np.float32)
    probability = np.asarray(probability, dtype=np.float32)
    if (
        graph.shape[1] != 192
        or relation.shape[1] != 128
        or probability.shape != (len(graph), 2)
    ):
        raise ValueError("Expected graph192, relation128 and Normal/Attack signal2")
    if not np.allclose(probability.sum(1), 1, atol=1e-06) or (probability < 0).any():
        raise ValueError("Invalid foundation probabilities")
    views = [graph, relation, np.sqrt(probability)]
    views = [
        v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-08) for v in views
    ]
    value = np.concatenate(views, axis=1) / np.sqrt(3.0)
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite task signal")
    return value.astype(np.float32)


class EpisodeFoundation(FoundationDetector):
    """Same foundation equations, one training snapshot per independent episode.

    Process support observations before query observations. Source-only memory
    is restored at the beginning, so a previous query pool never enters the next
    episode. Foreign node IDs have a distinct namespace prepared in the data
    adapter. All ten foundation component types are evaluated on every dataset.
    """

    support_rows = None

    @torch.no_grad()
    def backbone_features(self, attributes):
        values = {
            k: torch.as_tensor(attributes[k], device=self.device)
            for k in ("x", "e", "src", "dst", "timestamp")
        }
        n = len(attributes["x"])
        ns = self.support_rows
        if ns is None:
            return collect_native(
                self.graph,
                values,
                np.arange(n),
                self.payload["backbone"]["source_state"],
                features=True,
            )
        if not 0 < ns < n:
            raise ValueError("Support/query boundary absent")
        sf, sl = collect_native(
            self.graph,
            values,
            np.arange(ns),
            self.payload["backbone"]["source_state"],
            features=True,
        )
        qf, ql = collect_native(
            self.graph,
            values,
            np.arange(ns, n),
            self.graph.source_state(),
            features=True,
        )
        return (np.r_[sf, qf], np.r_[sl, ql])
