"""Supervised interface to the shared temporal flow detector."""

import torch
from ._checkpoint_api import SupervisedGraphBackbone


class FlowRepresentation(SupervisedGraphBackbone):
    def encode_flows(self, attributes):
        return self.spatiotemporal_encoder(attributes)["upstream_base"]

    def aggregate_relations(self, attributes, flow_scores):
        context = self.relation_conditioned_aggregator(
            attributes, {"upstream_base": flow_scores}
        )
        return context["parent"], context["latent"], context["graph_logits"]

    @torch.no_grad()
    def classify(self, attributes, parent, latent, logits):
        return self.discriminator(self.pair_signal(attributes, parent, latent, logits))

    def predict(self, attributes):
        flow = self.encode_flows(attributes)
        parent, latent, logits = self.aggregate_relations(attributes, flow)
        return self.classify(attributes, parent, latent, logits)
