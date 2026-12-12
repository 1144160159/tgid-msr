from tgid.networks.support.flow_signal import EpisodeFoundation
from tgid.networks.support.flow_signal import signal_vector
from tgid.networks.support.statistics import FiniteReferenceEstimator
from tgid.networks.support.statistics import StatisticalReference
from tgid.networks.support.task import FoundationTransfer
from tgid.networks.foundation.flow_memory import collect_native
import numpy as np
import torch


def normal_attack_probability(probability, classes):
    p = np.asarray(probability, dtype=np.float64)
    if classes.count("Normal") != 1 or p.ndim != 2 or p.shape[1] != len(classes):
        raise ValueError("A unique registered Normal column is required")
    if (
        not np.isfinite(p).all()
        or (p < 0).any()
        or (not np.allclose(p.sum(1), 1, atol=2e-06))
    ):
        raise ValueError("Invalid frozen foundation posterior")
    normal = classes.index("Normal")
    attack = [i for i in range(len(classes)) if i != normal]
    result = np.column_stack((p[:, normal], p[:, attack].sum(1)))
    return (result / result.sum(1, keepdims=True)).astype(np.float32)


def extend_source_state(state, size):
    old = len(state["last_update"])
    if size < old:
        raise ValueError("Cannot discard existing foundation node memory")
    if size == old:
        return state
    return dict(
        memory=torch.cat(
            (
                state["memory"],
                state["memory"].new_zeros((size - old, state["memory"].shape[1])),
            )
        ),
        last_update=torch.cat(
            (state["last_update"], state["last_update"].new_full((size - old,), -1))
        ),
    )


class FamilyEpisodeFoundation(EpisodeFoundation):

    def configure_capacity(self, size):
        """Only empty buffers for foreign nodes grow; learned weights stay fixed."""
        state = self.payload["backbone"]["source_state"]
        size = max(size, len(state["last_update"]))
        self.episode_source_state = extend_source_state(state, size)
        memory = self.graph.memory
        if len(memory.last_update) < size:
            memory.memory = torch.zeros(
                (size, memory.memory_dim), dtype=memory.memory.dtype, device=self.device
            )
            memory.last_update = torch.full(
                (size,), -1, dtype=memory.last_update.dtype, device=self.device
            )
            memory._assoc = torch.zeros(
                size, dtype=memory._assoc.dtype, device=self.device
            )
            memory.num_nodes = size
        self.graph.inherit_source_state(self.episode_source_state)

    @torch.no_grad()
    def backbone_features(self, a):
        values = {
            k: torch.as_tensor(a[k], device=self.device)
            for k in ("x", "e", "src", "dst", "timestamp")
        }
        ns = self.support_rows
        n = len(a["x"])
        if ns is None or not 0 < ns < n:
            raise ValueError("A support/query boundary is required")
        sf, sl = collect_native(
            self.graph, values, np.arange(ns), self.episode_source_state, features=True
        )
        qf, ql = collect_native(
            self.graph,
            values,
            np.arange(ns, n),
            self.graph.source_state(),
            features=True,
        )
        return (np.r_[sf, qf], np.r_[sl, ql])

    @torch.no_grad()
    def task_signal(self, episode, way, *, selected=None, pairs=None):
        episode.validate(way)
        self.support_rows = len(episode.support_row_ids)
        try:
            class_signal = self.class_signal(episode.attributes())
            options = {}
            if selected is not None:
                options["selected"] = selected
            if pairs is not None:
                options["pairs"] = pairs
            p = self.predict_signal(class_signal, **options)
            return (
                signal_vector(class_signal, normal_attack_probability(p, self.classes)),
                class_signal,
                p,
            )
        finally:
            self.support_rows = None


class FixedFamilyTransfer(FoundationTransfer):

    def __init__(self, checkpoint, *, contract=None, config=None, device="cuda:0"):
        from tgid._resources import verify_sources, reference_settings
        from tabicl import TabICLClassifier

        verify_sources()
        self.device = device
        self.foundation_path = str(checkpoint)
        self.foundation = FamilyEpisodeFoundation(checkpoint, device)
        saved = self.foundation.payload["family_support"]
        if contract is not None and contract != saved["contract"]:
            raise ValueError("Unsupported class-pair head or source scope")
        self.contract = saved["contract"]
        if (
            self.foundation.payload["dataset"] != self.contract["source"]
            or self.foundation.classes != self.contract["source_class_names"]
        ):
            raise ValueError("The source dataset or class order differs")
        if (
            self.contract["normal_original_class"] != 0
            or not self.contract["normal_required_in_every_source_episode"]
        ):
            raise ValueError("Source tasks require the Normal class")
        self.foundation.configure_capacity(self.contract["num_nodes"])
        params, path, digest = reference_settings()
        saved_ref = saved["reference"]
        self.shared_expert = {"parameters": params}
        bound = {
            k: v for (k, v) in saved_ref["parameters"].items() if k != "model_path"
        }
        if bound != params or (digest and saved_ref.get("sha256") and saved_ref["sha256"] != digest):
            raise ValueError(
                "The statistical reference differs from the scene checkpoint"
            )
        estimator = TabICLClassifier(
            **dict(params, model_path=str(path)), device=device
        )
        self.reference = StatisticalReference(FiniteReferenceEstimator(estimator))
        self.checkpoint_load_count = self.foundation.checkpoint_load_count
        self.assert_foundation_frozen()

FixedFamilySDSE = FixedFamilyTransfer
