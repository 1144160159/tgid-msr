import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import NamedTuple
from tgid.networks.transfer.relations import edge_adjustments
import numpy as np


class PrivateSpectralMetric(nn.Module):

    def __init__(self, width=64, rank=16):
        super().__init__()
        self.diagonal = nn.Parameter(torch.zeros(width))
        self.subspace = nn.Linear(width, rank, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(math.log(math.expm1(4.0))))

    def affinity(self, support, query):
        center = support.mean(0)
        var = support.var(0, unbiased=False)
        scale = (0.5 * (var + var.mean())).clamp_min(1e-06).sqrt()

        def embed(x):
            values = ((x - center) / scale).clamp(-12, 12)
            diag = self.diagonal.softmax(0).sqrt()
            return torch.cat(
                (
                    values * diag,
                    self.subspace(values) / math.sqrt(self.subspace.out_features),
                ),
                1,
            )

        h, q = (embed(support), embed(query))
        distance = (
            q.square().sum(1, keepdim=True) + h.square().sum(1) - 2 * (q @ h.T)
        ).clamp_min(0)
        return -F.softplus(self.log_scale) * torch.log1p(distance)


def margins(scores, edges):
    a, b = edges.T
    return scores[:, a] - scores[:, b]


def update(anchor, pair_score, edges, weight):
    logp = anchor.clamp_min(1e-12).log()
    a, b = edges.T
    top = logp.argmax(1, keepdim=True)
    delta = 2 * (pair_score / 2).tanh() * weight
    shift = (
        torch.zeros_like(logp)
        .index_add(1, b, (-delta).relu() * (top == a))
        .index_add(1, a, delta.relu() * (top == b))
    )
    return (logp + shift).log_softmax(1)


class SpectralStudent(nn.Module):

    def __init__(self, graph):
        super().__init__()
        self.graph = graph
        self.bridge = nn.Linear(64, graph.encoder[0].in_features, bias=False)

    @staticmethod
    def scale(raw):
        return raw.std(0, unbiased=False).clamp_min(0.001)

    def observed(self, raw, code, scale):
        return raw + 0.1 * scale * self.bridge(F.normalize(code, dim=1))

    def forward(self, raw, code, labels):
        scale = self.scale(raw[: len(labels)])
        return self.graph(self.observed(raw, code, scale), labels)


class Output(NamedTuple):
    log_probability: torch.Tensor
    embedding: torch.Tensor
    affinity_logits: torch.Tensor
    transition: torch.Tensor


class RelationGraph(nn.Module):

    def __init__(self, features):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(features, 24), nn.Tanh(), nn.Linear(24, 12), nn.Tanh()
        )
        self.compatibility = nn.Linear(12, 1)
        self.environment = nn.Sequential(nn.Linear(14, 12), nn.Tanh(), nn.Linear(12, 1))

    def forward(self, raw, labels):
        n = len(labels)
        support = raw[:n]
        low, high = torch.quantile(
            support, torch.tensor([0.25, 0.75], device=raw.device), dim=0
        )
        width = torch.maximum(high - low, (support.amax(0) - support.amin(0)) / 5)
        active = width > 1e-08
        scale = torch.where(active, width, torch.ones_like(width))

        def edges(values):
            difference = ((values[:, None] - support).abs() / scale).clamp(
                max=3
            ) * active
            embedding = self.encoder(difference)
            distance = difference.sum(-1) / active.sum().clamp(min=1)
            affinity = (
                5 * self.compatibility(embedding).squeeze(-1).tanh() - 2 * distance
            )
            return (affinity, embedding)

        ss, _ = edges(support)
        identity = torch.eye(n, device=raw.device, dtype=raw.dtype)
        transition = ss.masked_fill(identity.bool(), -torch.inf).softmax(1)
        anchored = torch.linalg.solve(
            1.5 * identity - 0.5 * transition, F.one_hot(labels).to(raw.dtype)
        )
        outputs, embeddings, affinities = ([], [], [])
        for block in raw[n:].split(128):
            qs, h = edges(block)
            prob = (qs.softmax(1) @ anchored).clamp_min(1e-10)
            outputs.append((3 * prob.log()).log_softmax(1))
            if self.training:
                affinities.append(qs)
                embeddings.append(h)
        empty = raw.new_empty(0)
        return Output(
            torch.cat(outputs),
            torch.cat(embeddings) if embeddings else empty,
            torch.cat(affinities) if affinities else empty,
            transition,
        )


class DiscriminativeStudentMetric(PrivateSpectralMetric):

    @torch.no_grad()
    def diffuse(self, code, support_labels, context):
        tr, qu, old_support, old_query = context
        support = code[tr]
        values = torch.cat((support, code[qu]))
        n = len(tr)
        var = support.var(0, unbiased=False)
        z = (
            (values - support.mean(0))
            / (0.5 * (var + var.mean())).clamp_min(1e-06).sqrt()
        ).clamp(-12, 12)
        features = (
            torch.cat(
                (
                    z * self.diagonal.softmax(0).sqrt(),
                    self.subspace(z) / math.sqrt(self.subspace.out_features),
                ),
                1,
            )
            .double()
            .cpu()
            .numpy()
        )
        labels = support_labels[tr].cpu().numpy()
        classes = np.unique(labels)
        shift = np.zeros((len(values), n))
        for i, a in enumerate(classes):
            for b in classes[i + 1 :]:
                members = np.flatnonzero((labels == a) | (labels == b))
                plus, _ = edge_adjustments(
                    features, features[members], labels[members] == a
                )
                shift[:, members] += plus
        affinity = self.affinity(support, values) + torch.as_tensor(
            shift / (len(classes) - 1), device=code.device, dtype=code.dtype
        )
        transition = (old_support + affinity[:n]).softmax(1)
        eye = torch.eye(n, device=code.device, dtype=code.dtype)
        kernel = torch.linalg.solve(1.5 * eye - 0.5 * transition, eye)
        mass = (old_query + affinity[n:]).softmax(1) @ (
            kernel @ F.one_hot(support_labels[tr]).to(code)
        )
        return (3 * mass.clamp_min(1e-10).log(), transition, kernel)
