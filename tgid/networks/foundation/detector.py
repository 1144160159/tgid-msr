from tgid.networks.foundation.signals import center
from tgid.networks.foundation.signals import predict as conditional
from tgid.networks.foundation.context_scores import predict as neighborhood_predict
from tgid.networks.foundation.decision_residual import residual_prediction
from tgid.networks.foundation.decision_residual import signal_features
from tgid.networks.foundation.checkpoints import FoundationSingleCheckpoint
from tgid.networks.foundation.signals import fuse as fuse_raw
from tgid.networks.foundation.neighborhood import residual
from tgid.networks.foundation.flow_attributes import feature_frame
from scipy.special import softmax
from tgid.networks.foundation.linear_heads import scores as head_scores
from tgid.networks.foundation.linear_heads import _softmax
from tgid.networks.foundation.linear_heads import anchor_scores
from tgid.networks.foundation.flow_memory import collect_native
import numpy as np
import torch
import xgboost as xgb

STAGES = {
    "spatiotemporal_encoder": {
        "name": "Spatiotemporal Encoder",
        "components": (
            "graph_backbone",
            "linear_readout",
            "neural_flow_response",
            "boosted_flow_scores",
        ),
    },
    "relation_conditioned_aggregator": {
        "name": "Relation-Conditioned Aggregator",
        "components": (
            "statistical_features",
            "transport_features",
            "source_relation_expert",
        ),
    },
    "discriminator": {
        "name": "Discriminator",
        "components": (
            "decision_residual",
            "numeric_transport_pairs",
            "source_neighborhood",
        ),
    },
}


class FoundationDetector(FoundationSingleCheckpoint):
    """Graph encoding, relation aggregation and class prediction."""

    methodology = STAGES

    @torch.no_grad()
    def backbone_features(self, a):
        """Collect the graph representation for both known and missing event times."""
        b = self.payload["backbone"]
        if b["collect_style"] == "known_time_partition":
            return super().backbone_features(a)
        values = {
            k: torch.as_tensor(a[k], device=self.device)
            for k in ("x", "e", "src", "dst", "timestamp")
        }
        return collect_native(
            self.graph, values, np.arange(len(a["x"])), b["source_state"], features=True
        )

    @torch.no_grad()
    def spatiotemporal_encoder(self, a):
        """Encode graph, statistical and embedded flow features."""
        n = self.validate(a)
        s = self.payload
        b = s["backbone"]
        f, l = self.backbone_features(a)
        h, _ = head_scores(self.head, f, self.k, np.zeros(n))
        base = anchor_scores(l, h, b["tau"], b["prior"])
        norm = s["neural"]["normalizer"]
        mean = torch.as_tensor(norm["mean"], device=self.device)
        scale = torch.as_tensor(norm["scale"], device=self.device)
        nd = []
        for start in range(0, n, 512):
            stop = min(start + 512, n)
            x = torch.as_tensor(a["x"][start:stop], device=self.device)
            x = ((x.sign() * x.abs().log1p() - mean) / scale).clamp(-8, 8)
            e = torch.as_tensor(a["e"][start:stop], device=self.device)
            t = torch.as_tensor(a["timestamp"][start:stop], device=self.device)
            availability = torch.stack(((e != 0).any(1), t >= 0), 1).float()
            nd.append(
                self.neural(
                    x,
                    e,
                    availability,
                    torch.as_tensor(base[start:stop], device=self.device),
                )["delta"]
                .cpu()
                .numpy()
            )
        boosted_features = np.c_[f, a["x"]].astype(np.float32)
        matrix = xgb.DMatrix(boosted_features, base_margin=base, nthread=2)
        tree_range = (0, int(s["boosted"].get("inference_rounds", 0)))
        if s["boosted"]["probability_style"] == "margin_softmax":
            tp = softmax(
                self.tree.predict(
                    matrix, output_margin=True, iteration_range=tree_range
                ),
                axis=1,
            )
        else:
            tp = self.tree.predict(matrix, iteration_range=tree_range)
        td = np.log(np.clip(tp, 1e-12, 1)) - base
        fusion = s["fusion"]
        neural_delta = np.concatenate(nd)
        flow_scores = (
            base
            + fusion["neural_strength"] * neural_delta
            + fusion["tree_strength"] * td
            + fusion["offset"]
        )
        flow_scores = (
            center(flow_scores)
            if b["collect_style"] == "native"
            else center(np.log(_softmax(flow_scores)))
        )
        return dict(
            n=n,
            upstream_base=flow_scores,
            m06_base=base,
            neural_delta=neural_delta,
            boosted_features=boosted_features,
        )

    @torch.no_grad()
    def relation_conditioned_aggregator(self, a, flow):
        """Combine flow, transport and source-neighborhood scores."""
        s = self.payload
        b = s["backbone"]
        flow_scores = flow["upstream_base"]
        raw = self.raw.predict(
            xgb.DMatrix(a["numeric"], nthread=2),
            output_margin=True,
            iteration_range=(0, int(s["raw"].get("inference_rounds", 0))),
        )
        numeric_scores = fuse_raw(flow_scores, raw, s["raw"])
        if b["collect_style"] != "native":
            numeric_scores = np.log(_softmax(numeric_scores))
        t = a["transport"]
        frame = feature_frame(
            a["numeric"], a["src"], a["dst"], t[:, 1], t[:, 2], t[:, 0]
        )
        cat = s["categorical"]
        cat_raw = self.cat.predict(
            frame,
            prediction_type="RawFormulaVal",
            thread_count=2,
            ntree_end=int(cat.get("inference_rounds", 0)),
        )
        cl = cat_raw / cat["temperature"]
        transport_scores = conditional(
            numeric_scores, cl, cat["offset"], cat["weights"], cat["bias"]
        )
        latent, gl = self.relation_features(a)
        graph_raw = gl
        g = s["graph"]
        parent = softmax(
            (1 - g["strength"]) * np.log(transport_scores)
            + g["strength"] * gl / g["temperature"]
            + g["offset"],
            axis=1,
        )
        return dict(
            parent=parent,
            latent=latent,
            raw_logits=raw,
            categorical_logits=cat_raw,
            graph_logits=graph_raw,
        )

    def pair_signal(self, a, parent, latent, gl):
        s = self.payload
        n = len(parent)
        t = a["transport"]
        delta = residual_prediction(
            self.residual_model,
            signal_features(a["numeric"], latent, gl, parent),
            self.k,
            s["residual"]["rounds"],
        )
        pf = np.ascontiguousarray(
            np.concatenate((a["numeric"], latent, gl), 1), dtype=np.float32
        )
        pair_frame = feature_frame(pf, a["src"], a["dst"], t[:, 1], t[:, 2], t[:, 0])
        dm = xgb.DMatrix(pf, nthread=2)
        nm = np.empty((n, len(s["pairs"]["pairs"])), np.float64)
        tm = np.empty_like(nm)
        for spec, model in self.pair_models:
            if spec["kind"] == "numeric_pair":
                nm[:, spec["index"]] = model.predict(
                    dm, output_margin=True, iteration_range=(0, spec["rounds"])
                )
            else:
                tm[:, spec["index"]] = model.predict(
                    pair_frame,
                    prediction_type="RawFormulaVal",
                    thread_count=2,
                    ntree_end=int(spec.get("inference_rounds", 0)),
                )
        return dict(
            parent=parent,
            delta=delta,
            numeric_margin=nm,
            transport_margin=tm,
            statistics=a["numeric"],
            latent=latent,
            pair_features=pf,
        )

    @torch.no_grad()
    def _prepare_discrimination(
        self, a, flow, context, relation_latent=None, relation_logits=None
    ):
        """Stage 3 preparation: complete-signal residual and class-pair margins.

        Optional RAM-only relation arrays keep their original scope: they affect
        downstream residual/pair features, never the already computed parent.
        """
        parent = context["parent"]
        latent = context["latent"]
        gl = context["graph_logits"]
        graph_raw = gl
        flow_scores = flow["upstream_base"]
        raw = context["raw_logits"]
        cat_raw = context["categorical_logits"]
        base = flow["m06_base"]
        neural_delta = flow["neural_delta"]
        boosted_features = flow["boosted_features"]
        if relation_latent is not None:
            latent = relation_latent
        if relation_logits is not None:
            gl = relation_logits
        return dict(
            **self.pair_signal(a, parent, latent, gl),
            upstream_base=flow_scores,
            raw_logits=raw,
            categorical_logits=cat_raw,
            graph_logits=graph_raw,
            aux_graph_logits=gl,
            m06_base=base,
            neural_delta=neural_delta,
            boosted_features=boosted_features,
        )

    def discriminator(self, class_signal, readout=None, pairs=None, selected=None):
        """Stage 3 decision: affine readout, pair rule, then source neighborhood.

        The original positive coefficients and bounded residual functions are
        unchanged. Their bounds are not a guarantee of an F1 improvement.
        """
        sel = selected or self.payload["neighborhood"]["selected"]
        p = self.parent_probability(class_signal, readout, pairs)
        q = self.local_probability(
            class_signal["statistics"], class_signal["latent"], sel["model"]
        )
        return neighborhood_predict(p, residual(p, q), sel["gains"], sel["bias"])[0]

    @torch.no_grad()
    def class_signal(self, a, relation_latent=None, relation_logits=None):
        flow = self.spatiotemporal_encoder(a)
        context = self.relation_conditioned_aggregator(a, flow)
        return self._prepare_discrimination(
            a, flow, context, relation_latent, relation_logits
        )

    def predict_signal(self, class_signal, readout=None, pairs=None, selected=None):
        return self.discriminator(class_signal, readout, pairs, selected)

    def predict(self, attributes):
        return self.predict_signal(self.class_signal(attributes))
