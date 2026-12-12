from dataclasses import dataclass
from tgid.networks.support.classifier import EncodedTask
from tgid.networks.support.classifier import ClassPairClassifier
from tgid.networks.support.classifier import ClassPairConfig
import math
import torch


@dataclass(frozen=True)
class PosteriorConfig(ClassPairConfig):
    posterior_strength: float = 1.0
    posterior_bandwidth: float = 0.2

    def __post_init__(self):
        super().__post_init__()
        if any(
            (
                not math.isfinite(x) or x <= 0
                for x in (self.posterior_strength, self.posterior_bandwidth)
            )
        ):
            raise ValueError("Both posterior parameters must be finite and positive")


@dataclass(frozen=True)
class PosteriorTask(EncodedTask):
    source_posterior_support: torch.Tensor = None
    source_posterior_query: torch.Tensor = None

    def validate(self):
        way = super().validate()
        ps, pq = (self.source_posterior_support, self.source_posterior_query)
        if not isinstance(ps, torch.Tensor) or not isinstance(pq, torch.Tensor):
            raise ValueError("The complete frozen source posterior is required")
        if (
            ps.ndim != 2
            or pq.ndim != 2
            or ps.shape[0] != len(self.support)
            or (pq.shape[0] != len(self.query))
            or (ps.shape[1] != pq.shape[1])
            or (ps.shape[1] < 2)
        ):
            raise ValueError("Source posterior shape differs from task membership")
        for p in (ps, pq):
            if (
                p.requires_grad
                or p.device != self.support.device
                or (not torch.isfinite(p).all())
                or (p < 0).any()
                or (not torch.allclose(p.sum(1), torch.ones_like(p[:, 0]), atol=2e-05))
            ):
                raise ValueError("Frozen normalized source signal required")
        return way


class PosteriorClassifier(ClassPairClassifier):
    """One implementation for any source/target class count and all protocols."""

    def __init__(self, config=PosteriorConfig()):
        super().__init__(config)

    def posterior_scores(self, support, query, sy):
        distance = (query[:, None, :] - support[None, :, :]).square().sum(-1)
        log_kernel = -distance / (2 * self.config.posterior_bandwidth**2)
        return torch.stack(
            [
                torch.logsumexp(log_kernel[:, sy == c], 1)
                - math.log(int((sy == c).sum()))
                for c in range(int(sy.max()) + 1)
            ],
            1,
        )

    def relation_scores(self, support, query, sy):
        d = 3 * self.config.width
        base, errors = super().relation_scores(support[:, :d], query[:, :d], sy)
        extra = self.posterior_scores(support[:, d:], query[:, d:], sy)
        return (base + self.config.posterior_strength * extra, errors)

    def forward(self, task):
        k = task.validate()
        support = torch.cat(
            (self.encode(task.support), task.source_posterior_support.sqrt()), 1
        )
        query = torch.cat(
            (self.encode(task.query), task.source_posterior_query.sqrt()), 1
        )
        relation, errors = self.relation_scores(support, query, task.support_labels)
        cv = self.support_crossfit(support, task.support_labels, task.support_ids)
        trust = self.pair_reliability(
            cv, task.reference_support_cv, task.support_labels
        )
        p = task.reference_query.clamp_min(1e-08)
        p = p / p.sum(1, keepdim=True)
        base = p.log()
        competition = p[:, None, :] * trust[None, :, :]
        difference = relation[:, :, None] - relation[:, None, :]
        direction = (competition * difference).sum(-1) / (1 - p).clamp_min(1e-08)
        pairs = p[:, :, None] * p[:, None, :]
        mask = torch.triu(
            torch.ones(k, k, dtype=torch.bool, device=p.device), diagonal=1
        )
        budget = (
            self.config.max_logit_increment
            * (pairs[:, mask] * trust[mask]).sum(1)
            / pairs[:, mask].sum(1).clamp_min(1e-12)
        )
        increment = budget[:, None] * direction.tanh()
        logits = base + increment
        top = base.topk(2, dim=1).values
        protected = top[:, 0] - top[:, 1] > 2 * budget
        return dict(
            logits=logits,
            probabilities=logits.softmax(1),
            prediction=logits.argmax(1),
            reference_logits=base,
            increment=increment,
            budget=budget,
            protected_reference_decisions=protected,
            pair_reliability=trust,
            relation_scores=relation,
            reconstruction_errors=errors,
            support_cv_scores=cv,
        )

PosteriorSDSE = PosteriorClassifier
