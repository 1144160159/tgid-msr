from dataclasses import dataclass
from tgid.networks.foundation.readout_weights import upstream_parameters
from tgid.networks.foundation.readout_weights import foundation_readout
import numpy as np


@dataclass(frozen=True)
class FoundationFactors:
    numeric: float = 1.0
    categorical: float = 1.0
    graph: float = 1.0
    temperature: float = 1.0
    residual_odds: float = 1.0

    def __post_init__(self):
        v = tuple(vars(self).values())
        if not np.isfinite(v).all() or min(v) <= 0.0:
            raise ValueError(
                "All foundation multipliers must be finite and strictly positive"
            )


KEYS = ("raw", "categorical", "graph")


class FoundationSettings:

    def __init__(self, detector):
        self.payload = detector.foundation.payload
        self.original = tuple((self.payload[k] for k in KEYS))
        self.readout = self.payload["readout"]
        self.cache = {}

    def values(self, factors):
        if factors not in self.cache:
            odds = (factors.numeric, factors.categorical, factors.graph)
            adjusted = {v: upstream_parameters(self.original, v) for v in set(odds)}
            upstream = tuple((adjusted[v][i] for (i, v) in enumerate(odds)))
            readout = foundation_readout(
                self.payload, self.readout, factors.temperature, factors.residual_odds
            )
            self.cache[factors] = (upstream, readout)
        return self.cache[factors]

    def apply(self, factors):
        upstream, readout = self.values(factors)
        for key, value in zip(KEYS, upstream):
            self.payload[key] = value
        self.payload["readout"] = readout
