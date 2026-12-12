from dataclasses import dataclass
from tgid.networks.support.classifier import balanced_folds
from tgid.networks.support.posterior import PosteriorClassifier
from tgid.networks.support.statistics import positive_stack
from tgid.networks.support.statistics import two_view_weights
import math
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class PoolParameters:
    mass: float = 0.3
    power: float = 1.0
    share: float = 0.01

    def __post_init__(self):
        if not (
            math.isfinite(self.mass)
            and self.mass > 0
            and math.isfinite(self.power)
            and (self.power > 0)
            and (0 < self.share < 1)
        ):
            raise ValueError(
                "Positive smoothing, power and an interior mixture weight required"
            )


def conditional_table(probabilities, labels, way, mass, *, table_scale=1.0):
    """T[j,c] estimates the local class given one latent source column j."""
    counts = probabilities.T @ F.one_hot(labels, way).to(probabilities.dtype)
    table = (counts + mass / way) / (counts.sum(dim=1, keepdim=True) + mass)
    return scale_transport(table, table_scale)


def support_relative_distribution(probabilities, training_mean, power, prior_exponent):
    """Weight source columns by their mean probability in the fitted support only."""
    values = probabilities.double()
    log_prior = torch.where(
        training_mean > 0, training_mean.clamp_min(1e-300).log(), 0.0
    )
    logits = power * (values.clamp_min(1e-300).log() - prior_exponent * log_prior)
    return logits.masked_fill(values == 0, -torch.inf).softmax(dim=1)


def transport_probabilities(
    task, mass, power, *, column_prior_exponent=0.0, table_scale=1.0
):
    """Return the query and held-support distributions before the support-fitted mixture."""
    way = task.validate()
    if not math.isfinite(column_prior_exponent) or not 0 <= column_prior_exponent <= 2:
        raise ValueError(
            "Column prior exponent must be finite and between zero and two"
        )
    if column_prior_exponent:
        support = task.source_posterior_support.double()
        y = task.support_labels

        def predict(training, labels, query):
            prior = training.mean(0)
            weights = support_relative_distribution(
                training, prior, power, column_prior_exponent
            )
            query_weights = support_relative_distribution(
                query, prior, power, column_prior_exponent
            )
            return query_weights @ conditional_table(
                weights, labels, way, mass, table_scale=table_scale
            )

        observed = predict(support, y, task.source_posterior_query)
        heldout = support.new_empty((len(y), way))
        for train, held in balanced_folds(y, task.support_ids):
            heldout[held] = predict(support[train], y[train], support[held])
        return (observed, heldout)

    def distribution(p):
        tempered = p.double().pow(power)
        return tempered / tempered.sum(1, keepdim=True)

    support = distribution(task.source_posterior_support)
    query = distribution(task.source_posterior_query)
    y = task.support_labels
    full = conditional_table(support, y, way, mass, table_scale=table_scale)
    posterior = query @ full
    heldout = support.new_empty((len(y), way))
    for train, held in balanced_folds(y, task.support_ids):
        heldout[held] = support[held] @ conditional_table(
            support[train], y[train], way, mass, table_scale=table_scale
        )
    return (posterior, heldout)


def scale_transport(probabilities, inverse_temperature):
    if not math.isfinite(inverse_temperature) or inverse_temperature <= 0:
        raise ValueError("The transport score scale must be finite and positive")
    if inverse_temperature == 1.0:
        return probabilities
    logp = probabilities.log()
    return ((logp - logp.amax(dim=1, keepdim=True)) * inverse_temperature).softmax(
        dim=1
    )


def pool_transport(task, posterior, heldout, inverse_temperature, *, odds=1.0):
    posterior = scale_transport(posterior, inverse_temperature)
    heldout = scale_transport(heldout, inverse_temperature)
    views = torch.stack((task.reference_support_cv.double(), heldout))
    weights, _ = positive_stack(
        views.detach().cpu().numpy(), task.support_labels.detach().cpu().numpy()
    )
    weights = two_view_weights(weights, odds)
    pooled = weights[0] * task.reference_query.double() + weights[1] * posterior
    return (pooled, float(weights[1]), posterior)


def support_pool(
    task,
    mass,
    power,
    *,
    inverse_temperature=1.0,
    odds=1.0,
    column_prior_exponent=0.0,
    table_scale=1.0
):
    posterior, heldout = transport_probabilities(
        task,
        mass,
        power,
        column_prior_exponent=column_prior_exponent,
        table_scale=table_scale,
    )
    return pool_transport(task, posterior, heldout, inverse_temperature, odds=odds)


def mix_probabilities(parent, pooled, share):
    blended = (1 - share) * parent.double() + share * pooled
    return blended / blended.sum(1, keepdim=True)


class PooledPosteriorClassifier(PosteriorClassifier):

    def __init__(
        self,
        parent_config,
        pool_parameters,
        *,
        transport_scale=1.0,
        transport_odds=1.0,
        column_prior_exponent=0.0,
        table_scale=1.0
    ):
        super().__init__(parent_config)
        self.pool_parameters = pool_parameters
        self.transport_scale = transport_scale
        self.transport_odds = transport_odds
        self.column_prior_exponent = column_prior_exponent
        self.table_scale = table_scale

    def forward(self, task):
        parent = super().forward(task)
        params = self.pool_parameters
        pooled, weight, posterior = support_pool(
            task,
            params.mass,
            params.power,
            inverse_temperature=self.transport_scale,
            odds=self.transport_odds,
            column_prior_exponent=self.column_prior_exponent,
            table_scale=self.table_scale,
        )
        probabilities = mix_probabilities(parent["probabilities"], pooled, params.share)
        top = parent["probabilities"].topk(2, dim=1).values
        stable = (1 - params.share) * (top[:, 0] - top[:, 1]) > params.share
        return dict(
            parent,
            parent_prediction=parent["prediction"],
            prediction=probabilities.argmax(1),
            probabilities=probabilities,
            logits=probabilities.clamp_min(1e-300).log(),
            transported_prediction=posterior.argmax(1),
            pool_prediction=pooled.argmax(1),
            protected_reference_decisions=stable
            & parent["protected_reference_decisions"],
            support_transport_weight=weight,
            pool_share=params.share,
        )

PooledPosteriorSDSE = PooledPosteriorClassifier
