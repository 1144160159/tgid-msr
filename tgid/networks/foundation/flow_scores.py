from tgid.networks.foundation.signals import center
from tgid.networks.foundation.decision_residual import parent_logits
from scipy.special import softmax
import numpy as np


def logits(probability, residual, fitted, train_prior, parameters):
    p = parent_logits(probability)
    delta = center(residual)
    prior = np.asarray(train_prior, dtype=np.float64)
    if delta.shape != p.shape or prior.shape != (p.shape[1],) or (prior <= 0).any():
        raise ValueError("Signal or training prior mismatch")
    temperature = float(parameters["parent_temperature"])
    gain = float(parameters["gain_multiplier"])
    margin = float(parameters["margin_multiplier"])
    tau = float(parameters["prior_strength"])
    if (
        temperature <= 0
        or gain <= 0
        or margin < 0
        or (not np.isfinite([temperature, gain, margin, tau]).all())
    ):
        raise ValueError("Invalid readout parameters")
    weight = np.clip(np.asarray(fitted["weights"]) * gain, 0.005, 0.995)
    if "residual_weights" in parameters:
        weight = np.asarray(parameters["residual_weights"], dtype=np.float64)
        if (
            weight.shape != (p.shape[1],)
            or not np.isfinite(weight).all()
            or ((weight < 0.005) | (weight > 0.995)).any()
        ):
            raise ValueError("Residual coefficients must be finite and in [.005,.995]")
    bias = np.asarray(fitted["residual_offset"]) * margin
    log_prior = np.log(prior)
    log_prior -= log_prior.mean()
    extra = np.asarray(
        parameters.get("extra_class_bias", np.zeros(p.shape[1])), dtype=np.float64
    )
    if extra.shape != (p.shape[1],) or not np.isfinite(extra).all():
        raise ValueError("Invalid class bias parameters")
    parent_gain = np.asarray(
        parameters.get("parent_class_gain", np.ones(p.shape[1])), dtype=np.float64
    )
    if (
        parent_gain.shape != (p.shape[1],)
        or not np.isfinite(parent_gain).all()
        or (parent_gain <= 0).any()
    ):
        raise ValueError("All parent class gains must remain positive")
    return (
        p / temperature * parent_gain + delta * weight + bias + tau * log_prior + extra
    )


def predict(probability, residual, fitted, train_prior, parameters):
    return softmax(
        logits(probability, residual, fitted, train_prior, parameters), axis=1
    )
