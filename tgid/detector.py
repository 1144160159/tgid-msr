"""TGID-MSR for same-domain, cross-domain and temporal 5-shot episodes."""

from . import runtime
import numpy as np
import torch
from tgid._checkpoint_api import EpisodeNetwork, restore_projection
from .encoder import EpisodicFlowRepresentation
from .spectral import MultiRelationReadout
from .class_pair_adaptive_transfer import ClassPairAdaptiveTransfer


class TGIDMSR:
    def __init__(self, uid, device="cuda:0"):
        entry = runtime.registry()["scenes"][uid]
        if entry["protocol"] not in ("fewshot", "cross", "drift"):
            raise ValueError("Expected a 5-shot task")
        self.state = EpisodeNetwork(runtime.checked_checkpoint(entry), device)
        if (
            self.state.packet["uid"] != uid
            or self.state.base.checkpoint_load_count != 1
        ):
            raise ValueError("Scene/checkpoint mismatch")
        if entry["last_layer"]:
            restore_projection(self.state, uid)
        if entry["protocol"] == "drift":
            foundation = self.state.base.foundation
            cutoff = self.state.base.contract["time_boundary"]
            if cutoff is None:
                raise ValueError("Temporal drift requires a source memory cutoff")
            snapshot = foundation.episode_source_state
            expired = snapshot["last_update"] >= cutoff
            # backbone_features restores this snapshot before the support pass of every episode.
            history = {key: value.clone() for key, value in snapshot.items()}
            history["memory"][expired] = 0
            history["last_update"][expired] = -1
            foundation.episode_source_state = history
            foundation.graph.inherit_source_state(history)
        params = np.asarray(entry["readout_weights"])
        transfer = (
            self.state.original
            if entry["transfer_weights"] == "starting"
            else np.asarray(entry["transfer_weights"])
        )
        if entry["transfer_weights"] == "starting":
            params[5:10] = transfer[5:10]
        self.encoder = EpisodicFlowRepresentation(self.state)
        self.transfer = ClassPairAdaptiveTransfer(self.state, transfer, params)
        self.readout = MultiRelationReadout(params[10:])

    @staticmethod
    def supervised(entry, device="cuda:0"):
        from .foundation import FlowRepresentation

        return FlowRepresentation(runtime.checked_checkpoint(entry), device)

    @torch.no_grad()
    def predict(self, task, **scope):
        reference, record = self.encoder.observe(task)
        fine, views = self.transfer.forward(task, reference, record, scope)
        return self.readout.forward(
            self.state.position_state[0],
            task.support_labels,
            reference["support_cv"],
            fine,
            views,
        )
