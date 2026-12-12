import torch
import torch.nn as nn


class AvailableSignalResidual(nn.Module):
    """Independently supervised flow experts with observable availability gates."""

    def __init__(self, statistics_dim, embedding_dim, classes, width=64):
        super().__init__()
        self.statistics = nn.Sequential(
            nn.Linear(statistics_dim, 128),
            nn.ReLU(),
            nn.Linear(128, width),
            nn.LayerNorm(width),
        )
        self.embedding = nn.Sequential(
            nn.LayerNorm(embedding_dim), nn.Linear(embedding_dim, width), nn.ReLU()
        )
        self.gate = nn.Sequential(
            nn.Linear(2 * width + 2, 32), nn.ReLU(), nn.Linear(32, 2)
        )
        self.statistics_head = nn.Linear(width, classes)
        self.embedding_head = nn.Linear(width, classes)
        self.residual_head = nn.Linear(width, classes)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def forward(self, statistics, embedding, availability):
        if availability.shape != (len(statistics), 2):
            raise ValueError(
                "Availability must contain embedding-present and time-known flags"
            )
        s = self.statistics(statistics)
        present = availability[:, 0].bool()
        e = self.embedding(embedding) * present[:, None]
        gate_logits = self.gate(torch.cat((s, e, availability.float()), 1))
        gate_logits = gate_logits.masked_fill(
            torch.stack((torch.zeros_like(present), ~present), 1), -torch.inf
        )
        weights = gate_logits.softmax(1)
        fused = weights[:, :1] * s + weights[:, 1:] * e
        return dict(
            delta=self.residual_head(fused),
            statistics_delta=self.residual_head(s),
            statistics_logits=self.statistics_head(s),
            embedding_logits=self.embedding_head(e),
            gate=weights,
            embedding_present=present,
        )


class FlowResidual(AvailableSignalResidual):
    architecture = "availability_conditioned_flow_residual"
    component_set = (
        "flow_representation",
        "statistics_expert",
        "embedding_expert",
        "availability_gate",
        "flow_residual",
        "expert_supervision",
    )

    def __init__(self, statistics_dim, embedding_dim, classes, profile=None):
        super().__init__(statistics_dim, embedding_dim, classes)

    def forward(self, statistics, embedding, availability, base_scores):
        return super().forward(statistics, embedding, availability)
