from copy import copy
from dataclasses import replace
from tgid.networks.foundation.context_scores import predict as neighborhood_predict
from tgid.networks.support.foundation import normal_attack_probability
from tgid.networks.support.flow_signal import signal_vector
from tgid.networks.support.class_scores import BASE_GEOMETRY_TEMPERATURE
from tgid.networks.support.class_scores import _assemble
from tgid.networks.support.posterior import PosteriorClassifier
from tgid.networks.foundation.neighborhood import residual
from tgid.networks.support.intervals import VerifiedAvailability
from tgid.networks.support.event_matching import (
    collect as support_event_matching_collect,
)
from tgid.networks.support.multimode import (
    _components as support_multimode_clusters__components,
)
from tgid.networks.support.multimode import (
    prepare as support_multimode_clusters_prepare,
)
from tgid.networks.support.geometry import fit_pair_geometry
from tgid.networks.support.source_factors import FoundationFactors
from tgid.networks.support.source_factors import FoundationSettings
import numpy as np
import torch


class SceneFoundationSettings(FoundationSettings):
    def profile(self, factors):
        upstream, readout = self.values(factors)
        return (
            (factors.numeric, factors.categorical, factors.graph),
            upstream,
            readout,
        )


def _pair_parents(component, task):
    incumbent = component(task)["probabilities"].double().cpu().numpy()
    parent = PosteriorClassifier.forward(component, task)["probabilities"].double()
    share = component.pool_parameters.share
    anchor = (
        ((1.0 - share) * parent + share * task.reference_query.double()).cpu().numpy()
    )
    anchor /= anchor.sum(1, keepdims=True)
    return (incumbent, anchor)


class FoundationEpisode:

    def __init__(
        self,
        detector,
        settings,
        template,
        class_signal,
        posterior,
        local,
        raw,
        support,
        query,
        labels,
        ids,
        start,
        end,
    ):
        self.detector = detector
        self.settings = settings
        self.template = template
        self.class_signal = class_signal
        self.local = local
        self.labels = labels
        self.ids = ids
        self.views = dict(
            raw=raw, base=class_signal["upstream_base"], latent=class_signal["latent"]
        )
        self.upstream = {(1.0, 1.0, 1.0): class_signal}
        pair = fit_pair_geometry(
            [
                raw,
                class_signal["upstream_base"],
                class_signal["boosted_features"][:, :192],
                class_signal["latent"],
            ],
            labels,
            ids,
            template.reference_support_cv.double().cpu().numpy(),
            template.reference_query.double().cpu().numpy(),
        )
        pair["incumbent"], pair["anchor"] = _pair_parents(detector.component, template)
        self.control = _assemble(
            pair,
            dict(self.views, posterior=posterior),
            support,
            query,
            labels,
            ids,
            start,
            end,
        )

    @torch.no_grad()
    def for_foundation(self, factors):
        """Return all sufficient statistics for ClassPairClassifier from this exact scene/foundation setting."""
        if factors == FoundationFactors():
            return self.control
        fd = self.detector.foundation
        key, upstream, readout = self.settings.profile(factors)
        if key not in self.upstream:
            self.upstream[key] = fd.refresh_upstream(self.class_signal, *upstream)
        class_signal = self.upstream[key]
        affine = fd.parent_probability(class_signal, readout=readout)
        selected = fd.payload["neighborhood"]["selected"]
        posterior = neighborhood_predict(
            affine, residual(affine, self.local), selected["gains"], selected["bias"]
        )[0]
        vector = signal_vector(
            class_signal, normal_attack_probability(posterior, fd.classes)
        )
        device = self.template.support.device
        v = torch.as_tensor(vector, dtype=torch.float32, device=device).detach()
        p = torch.as_tensor(posterior, dtype=torch.float32, device=device).detach()
        n = len(self.labels)
        updated = replace(
            self.template,
            support=v[:n],
            query=v[n:],
            source_posterior_support=p[:n],
            source_posterior_query=p[n:],
        )
        updated.validate()
        incumbent, anchor = _pair_parents(self.detector.component, updated)
        geometry = support_multimode_clusters_prepare(
            dict(self.views, posterior=posterior), self.labels, self.ids, anchor
        )
        _, _, scores, _ = support_multimode_clusters__components(
            geometry, dict(temperature=BASE_GEOMETRY_TEMPERATURE, strength=0.625)
        )
        return replace(
            self.control, incumbent=incumbent, anchor=anchor, prototype_scores=scores
        )


class Classifier:

    def __init__(self, detector, *, clock=None, availability=None):
        from tgid.networks.support.timeline import VerifiedClock

        self.detector = detector
        self.settings = SceneFoundationSettings(detector)
        self.clock = clock
        self.availability = availability
        contract = detector.contract
        self.clocks = {
            target: VerifiedClock(
                contract["target" if target else "source"], contract, target=target
            )
            for target in (False, True)
        }
        self.intervals = {}

    @torch.no_grad()
    def prepare(self, task, scope="inference", source_classes=None):
        labels, _ = task.validate()
        proxy = copy(self.detector)
        foundation = copy(self.detector.foundation)
        proxy.foundation = foundation
        captured = {}
        native_signal = foundation.task_signal
        native_local = foundation.local_probability

        def episode_signal(episode, way):
            result = native_signal(episode, way)
            captured["class_signal"], captured["posterior"] = result[1:]
            return result

        def local_probability(*args, **kwargs):
            result = native_local(*args, **kwargs)
            captured["local"] = result
            return result

        foundation.task_signal = episode_signal
        foundation.local_probability = local_probability
        try:
            template, _ = proxy.prepare(
                task, scope=scope, source_classes=source_classes
            )
        finally:
            del foundation.task_signal, foundation.local_probability
        values = np.asarray(task.attributes()["x"], dtype=np.float64)
        raw = np.sign(values) * np.log1p(np.abs(values))
        target = scope == "inference"
        support, query = support_event_matching_collect(
            task, self.clock or self.clocks[target]
        )
        if self.availability is None and target not in self.intervals:
            contract = self.detector.contract
            self.intervals[target] = VerifiedAvailability(
                contract["target" if target else "source"], contract, target=target
            )
        availability = self.availability or self.intervals[target]
        start, end = availability.intervals(task.support_row_ids, support["t"])
        return FoundationEpisode(
            self.detector,
            self.settings,
            template,
            captured["class_signal"],
            captured["posterior"],
            captured["local"],
            raw,
            support,
            query,
            labels,
            task.support_row_ids,
            start,
            end,
        )
