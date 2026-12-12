from copy import deepcopy
import numpy as np
import torch
from torch import nn
from tgid.networks.transfer.spectral_student import DiscriminativeStudentMetric
from tgid.networks.transfer.spectral_student import SpectralStudent
from tgid.networks.support.source_scores import Classifier
from tgid.networks.transfer.spectral_student import RelationGraph
from tgid.networks.support.task_posterior import PooledFamilyTransfer
from tgid.networks.support.source_factors import FoundationFactors, FoundationSettings
from tgid.networks.transfer.comparison import retained
from tgid.networks.transfer.initialization import setup
from tgid.networks.foundation.readout_weights import apply_scene_parameters


class FlowViewStudent(nn.Module):
    def __init__(self, encoder, graph_features):
        super().__init__()
        self.projection = deepcopy(encoder.net[3].linear)
        self.norm = deepcopy(encoder.net[4])
        self.spectral = SpectralStudent(RelationGraph(graph_features))


class StudentProjection(nn.Module):
    def __init__(self, student):
        super().__init__()
        self.projection = deepcopy(student.projection)
        self.norm = deepcopy(student.norm)
        self.metric = DiscriminativeStudentMetric()


class PositionTransferDetector:
    def __init__(self, path, device="cuda:0"):
        setup(42)
        self.base = PooledFamilyTransfer(path, device=device)
        bundle = self.base.foundation.payload
        source = bundle["source_relation"]
        head = bundle["class_pair_head"]
        self.domain = bundle["domain_transfer"]
        self.packet = bundle["position_transfer"]
        uid = self.packet["uid"]
        if self.base.checkpoint_load_count != 1 or any(
            state["uid"] != uid
            for state in (
                source,
                head,
                self.domain,
                bundle["student_metric"],
                bundle["conditional_residual"],
            )
        ):
            raise ValueError("Scene checkpoint and network components differ")
        settings = source["settings"]
        if settings["parameters"]:
            apply_scene_parameters(self.base, settings["parameters"])
        self.base.reference.estimator.normalization_order = tuple(
            settings["normalization"]
        )
        if settings["source_factors"]:
            FoundationSettings(self.base).apply(
                FoundationFactors(**settings["source_factors"])
            )
        self.head = Classifier(self.base)
        self.base.component.load_state_dict(head["head"])
        self.base.component.eval().requires_grad_(False)
        self.base.assert_foundation_frozen()
        encoder = self.base.foundation.graph.encoder
        for name, value in encoder.net[3].linear.state_dict().items():
            torch.testing.assert_close(
                value.detach().cpu(), head["projection"][name], rtol=0, atol=0
            )
        self.student = FlowViewStudent(encoder, source["state"]["features"]).to(device)
        # Serialized auxiliary training-head tensors have no inference operation.
        student_weights = {
            k: v
            for k, v in bundle["flow_student"].items()
            if not k.startswith("readout.")
        }
        self.student.load_state_dict(student_weights)
        self.student.eval().requires_grad_(False)
        self.private = StudentProjection(self.student).to(device)
        self.private.load_state_dict(bundle["student_metric"]["state"])
        self.private.eval().requires_grad_(False)
        self.domain_scale = self.packet["domain_scale"]
        self.position_state = (self.packet["weight"], self.packet["affinity"])
        self.original = np.asarray(self.packet["starting_weights"])

    @staticmethod
    def combine_teacher(teacher, probabilities, wins):
        anchor, _ = retained(
            torch.from_numpy(probabilities),
            teacher,
            (wins.clip(min=0), (-wins).clip(min=0)),
        )
        return anchor.float()
