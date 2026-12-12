from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ClassPairConfig:
    width: int = 32
    max_logit_increment: float = 1.0
    stability_penalty: float = 1.0
    reliability_temperature: float = 0.25
    reconstruction_weight: float = 0.1
    protection_weight: float = 0.1

    def __post_init__(self):
        if self.width < 2 or self.max_logit_increment <= 0:
            raise ValueError("Positive dimension and logit budget required")
        if (
            self.reliability_temperature <= 0
            or min(
                self.stability_penalty,
                self.reconstruction_weight,
                self.protection_weight,
            )
            < 0
        ):
            raise ValueError("Invalid loss/reliability parameters")


@dataclass(frozen=True)
class EncodedTask:
    support: torch.Tensor
    query: torch.Tensor
    support_labels: torch.Tensor
    support_ids: torch.Tensor
    query_ids: torch.Tensor
    reference_query: torch.Tensor
    reference_support_cv: torch.Tensor
    scope: str = "inference"
    source_normal_present: bool = False

    def validate(self):
        sy = self.support_labels
        if sy.dtype != torch.long or sy.ndim != 1 or len(sy) == 0:
            raise ValueError("Integer support labels required")
        classes, counts = torch.unique(sy, sorted=True, return_counts=True)
        way = len(classes)
        if way < 2 or not torch.equal(classes, torch.arange(way, device=sy.device)):
            raise ValueError("Support defines a contiguous task-local class space")
        if not torch.all(counts == 5):
            raise ValueError("Exactly five support rows per class are required")
        ns, nq = (len(sy), len(self.query))
        if nq == 0 or self.support.shape != (ns, 322) or self.query.shape != (nq, 322):
            raise ValueError("Expected graph192 + relation128 + binary signal2")
        for ids, n in ((self.support_ids, ns), (self.query_ids, nq)):
            if ids.shape != (n,) or ids.dtype != torch.long:
                raise ValueError("Explicit integer row identities required")
        if len(torch.unique(torch.cat((self.support_ids, self.query_ids)))) != ns + nq:
            raise ValueError("Overlapping or repeated support/query identities")
        for p, n in ((self.reference_query, nq), (self.reference_support_cv, ns)):
            if p.shape != (n, way) or not torch.isfinite(p).all() or (p < 0).any():
                raise ValueError("Invalid task-local reference probabilities")
            if not torch.allclose(p.sum(1), torch.ones(n, device=p.device), atol=2e-05):
                raise ValueError("Reference probabilities are not normalized")
        tensors = (
            self.support,
            self.query,
            self.reference_query,
            self.reference_support_cv,
        )
        if any((t.requires_grad for t in tensors)):
            raise ValueError("Foundation and statistical signal must remain frozen")
        if not all((torch.isfinite(t).all() for t in tensors)):
            raise ValueError("Nonfinite frozen signal")
        if (
            len({t.device for t in (*tensors, sy, self.support_ids, self.query_ids)})
            != 1
        ):
            raise ValueError("Task tensors are on different devices")
        return way


def balanced_folds(labels, identities):
    """Identity fixes held-out membership; identities never enter a score."""
    way = int(labels.max()) + 1
    rows = [torch.nonzero(labels == c).flatten() for c in range(way)]
    shot = len(rows[0])
    if shot < 2 or any((len(ix) != shot for ix in rows)):
        raise ValueError("Balanced support is required for class-wise cross-fit")
    rows = [ix[torch.argsort(identities[ix], stable=True)] for ix in rows]
    all_rows = torch.arange(len(labels), device=labels.device)
    for k in range(shot):
        held = torch.stack([ix[k] for ix in rows])
        keep = torch.ones(len(labels), dtype=torch.bool, device=labels.device)
        keep[held] = False
        yield (all_rows[keep], held)


class ClassPairClassifier(nn.Module):

    def __init__(self, config=ClassPairConfig()):
        super().__init__()
        self.config = config
        d = config.width
        self.views = nn.ModuleList((nn.Linear(n, d, bias=False) for n in (192, 128, 2)))
        self.view_logits = nn.Parameter(torch.tensor([0.45, 0.45, 0.1]).log())
        self.pair = nn.Sequential(
            nn.Linear(6 * d, d), nn.SiLU(), nn.Linear(d, 1, bias=False)
        )
        self.log_attention_temperature = nn.Parameter(torch.tensor(0.2).log())
        self.log_score_temperature = nn.Parameter(torch.tensor(0.2).log())

    def encode(self, value):
        chunks = value.split((192, 128, 2), dim=1)
        weights = self.view_logits.softmax(0).sqrt()
        views = [
            F.normalize(layer(F.normalize(x, dim=1)), dim=1) * weights[i]
            for (i, (layer, x)) in enumerate(zip(self.views, chunks))
        ]
        return torch.cat(views, dim=1)

    def pair_score(self, left, right):
        return self.pair(torch.cat(((left - right).abs(), left * right), -1)).squeeze(
            -1
        )

    def relation_scores(self, support, query, sy):
        """One query-conditioned reconstruction per class, any query count."""
        attention_temperature = self.log_attention_temperature.exp().clamp(0.02, 2.0)
        score_temperature = self.log_score_temperature.exp().clamp(0.02, 2.0)
        scores, errors = ([], [])
        for c in range(int(sy.max()) + 1):
            bag = support[sy == c]
            q, s = (query[:, None, :], bag[None, :, :])
            affinity = (q * s).sum(-1) / attention_temperature + self.pair_score(q, s)
            a = affinity.softmax(-1)
            reconstruction = a @ bag
            error = (query - reconstruction).square().sum(-1)
            scores.append(
                -error / score_temperature + self.pair_score(query, reconstruction)
            )
            errors.append(error)
        return (torch.stack(scores, 1), torch.stack(errors, 1))

    def support_crossfit(self, support, sy, ids):
        scores = support.new_empty((len(sy), int(sy.max()) + 1))
        for train, held in balanced_folds(sy, ids):
            scores[held], _ = self.relation_scores(
                support[train], support[held], sy[train]
            )
        return scores

    def pair_reliability(self, cv_scores, ref_cv, sy):
        """A stability statistic, NOT an independent confidence interval.

        Balanced leave-one-out folds overlap. Consequently the dispersion term
        is an empirical stability penalty, never a claimed coverage guarantee.
        """
        k = cv_scores.shape[1]
        ref = ref_cv.clamp_min(1e-08).log()
        proposal = (
            self.config.max_logit_increment
            * (cv_scores - cv_scores.mean(1, keepdim=True)).tanh()
        )
        reliability = cv_scores.new_zeros((k, k))
        for a in range(k):
            for b in range(a + 1, k):
                selected = (sy == a) | (sy == b)
                sign = torch.where(sy[selected] == a, 1.0, -1.0)
                before = sign * (ref[selected, a] - ref[selected, b])
                increment = sign * (proposal[selected, a] - proposal[selected, b])
                gain = F.softplus(-before) - F.softplus(-before - increment)
                class_signal = gain.mean() - self.config.stability_penalty * gain.std(
                    unbiased=False
                )
                value = torch.sigmoid(
                    class_signal / self.config.reliability_temperature
                )
                reliability[a, b] = value
                reliability[b, a] = value
        return reliability

SDSEConfig = ClassPairConfig
SDSE = ClassPairClassifier
