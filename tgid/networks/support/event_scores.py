from tgid.networks.support.event_matching import FIELDS as SupportEventMatchingFIELDS
from tgid.networks.support.event_matching import _same as support_event_matching__same
import numpy as np
from tgid.networks.support.event_matching import shift as support_event_matching_shift
from scipy.special import expit
from scipy.special import logit
from typing import NamedTuple


def prepare(e, support, query):
    rows = {f: np.r_[support[f], query[f]] for f in SupportEventMatchingFIELDS}
    src = support_event_matching__same(support, rows, "src", np.inf)
    dst = support_event_matching__same(support, rows, "dst", np.inf)
    proto = support_event_matching__same(support, rows, "proto", 255)
    port = support_event_matching__same(support, rows, "port", 65535)
    prior = 1.0 + proto
    receiver = 3.0 * dst + 4.0 * (dst & proto & port)
    sender = 3.0 * src + 4.0 * (src & dst)
    np.testing.assert_array_equal(prior + receiver + sender, e["mark"])
    return (e, prior, receiver, sender)


class Weights(NamedTuple):
    prototype_temperature: float = 0.825
    prototype_strength: float = 0.625
    bandwidth: float = 3.0
    strength: float = 1.5
    prior_mass: float = 1.0
    confidence_temperature: float = 1.0


RECEIVER, SENDER = (1.5, 1.0)


RECEIVER, SENDER = (1.5, 1.0)


class EpisodeProbabilities:

    def __init__(self, geometry, parts):
        self.geometry = geometry
        self.events, prior, receiver, sender = parts
        self.marks = prior + RECEIVER * receiver + SENDER * sender
        self.bases = {}
        self.kernels = {}
        self.confidences = {}

    def _kernel(self, weights):
        key = (weights.bandwidth, weights.prior_mass)
        if key not in self.kernels:
            visible = self.events["visible"]
            if weights.prior_mass != 1.0:
                visible = visible / weights.prior_mass
            self.kernels[key] = dict(
                self.events,
                visible=visible,
                mark=self.marks,
                shifts={},
                gap=self.events["gap"] * (2.0 / weights.bandwidth),
            )
        kernel = self.kernels[key]
        if weights.confidence_temperature == 1.0:
            return kernel
        conf_key = (*key, weights.confidence_temperature)
        if conf_key not in self.confidences:
            old = support_event_matching_shift(kernel, 2.0, "joint")
            confidence = expit(logit(old["trust"]) / weights.confidence_temperature)
            delta = old["delta"] * (confidence / old["trust"])[:, None]
            adjusted = dict(old, trust=confidence, delta=delta)
            self.confidences[conf_key] = dict(kernel, shifts={(2.0, "joint"): adjusted})
        return self.confidences[conf_key]
