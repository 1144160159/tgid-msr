from dataclasses import fields
from tgid.networks.support.classifier import EncodedTask
from tgid.networks.support.foundation import FixedFamilyTransfer
from tgid.networks.support.posterior import PosteriorTask
import numpy as np
import torch
from tgid.networks.support.posterior import PosteriorConfig
from tgid.networks.support.posterior_pool import PoolParameters
from tgid.networks.support.posterior_pool import PooledPosteriorClassifier


def extend_task(task, probability):
    p = torch.as_tensor(
        probability, dtype=torch.float32, device=task.support.device
    ).detach()
    ns = len(task.support_labels)
    value = PosteriorTask(
        **{f.name: getattr(task, f.name) for f in fields(EncodedTask)},
        source_posterior_support=p[:ns],
        source_posterior_query=p[ns:]
    )
    value.validate()
    return value


class PosteriorFamilyTransfer(FixedFamilyTransfer):

    def prepare(self, task, *, scope="inference", source_classes=None):
        sy, ids = task.validate()
        ns = len(sy)
        k = len(np.unique(sy))
        normal = False
        if scope in ("source_train", "source_validation"):
            if source_classes is None or len(source_classes) != k:
                raise ValueError("Explicit source task classes required")
            normal = self.contract["normal_original_class"] in source_classes
            if not normal:
                raise ValueError("Normal is mandatory in source tasks")
        elif scope != "inference":
            raise ValueError("Unknown signal scope")
        self.assert_foundation_frozen()
        with torch.no_grad():
            vector, _, probability = self.foundation.task_signal(task, k)
            reference = self.reference(task.attributes()["x"], sy, ids[:ns], ids[ns:])

        def f(v):
            return torch.as_tensor(v, dtype=torch.float32, device=self.device).detach()

        def integer(v):
            return torch.as_tensor(v, dtype=torch.long, device=self.device)

        old = EncodedTask(
            f(vector[:ns]),
            f(vector[ns:]),
            integer(sy),
            integer(ids[:ns]),
            integer(ids[ns:]),
            f(reference["query"]),
            f(reference["support_cv"]),
            scope,
            normal,
        )
        return (extend_task(old, probability), reference)


class PooledFamilyTransfer(PosteriorFamilyTransfer):

    def __init__(self, checkpoint, *, contract=None, device="cuda:0"):
        super().__init__(checkpoint, contract=contract, device=device)
        config = PosteriorConfig(**self.foundation.payload["class_posterior"]["config"])
        marker = self.foundation.payload["support_pool"]
        params = PoolParameters(**marker["parameters"])
        with torch.random.fork_rng(devices=[]):
            scale = marker.get("transport_scale", 1.0)
            odds = marker.get("transport_odds", 1.0)
            exponent = marker.get("column_prior_exponent", 0.0)
            table_scale = marker.get("table_scale", 1.0)
            self.component = PooledPosteriorClassifier(
                config,
                params,
                transport_scale=scale,
                transport_odds=odds,
                column_prior_exponent=exponent,
                table_scale=table_scale,
            ).to(device)
        self.component.eval()

PooledFamilySDSE = PooledFamilyTransfer
PosteriorFamilySDSE = PosteriorFamilyTransfer
