from catboost.core import CatBoostClassifier
from tgid.networks.foundation.signals import predict as conditional
from tgid.networks.foundation.pair_scores import predict as pair_predict
from tgid.networks.foundation.decision_residual import residual_prediction
from tgid.networks.foundation.decision_residual import signal_features
from tgid.networks.foundation.neural_residuals import FlowResidual
from tgid.networks.foundation.graph import FoundationGraphDetector
from tgid.networks.foundation.signals import fuse as fuse_raw
from tgid.networks.foundation.relations import RelationKnowledgeExpert
from tgid.networks.foundation.relations import SourceRelationBank
from tgid.networks.foundation.relations import relation_keys
from tgid.networks.foundation.relations import structured
from tgid.networks.foundation.neighborhood import SourceNeighborhood
from tgid.networks.foundation.neighborhood import posterior
from tgid.networks.foundation.neighborhood import transform
from scipy.special import softmax
from tgid.networks.foundation.linear_heads import _softmax
from tgid.networks.foundation.linear_heads import extract
import io
import joblib
import numpy as np
import torch
import xgboost as xgb

INPUTS = frozenset(
    (
        "x",
        "e",
        "src",
        "dst",
        "timestamp",
        "numeric",
        "transport",
        "source_host",
        "destination_host",
    )
)


def booster(blob):
    model = xgb.Booster()
    model.load_model(bytearray(blob))
    model.set_param({"device": "cpu", "nthread": 2})
    return model


def categorical(blob):
    model = CatBoostClassifier()
    model.load_model(blob=blob)
    return model


class FoundationSingleCheckpoint:

    def __init__(self, checkpoint, device="cuda:0"):
        self.device = device
        self.payload = torch.load(
            checkpoint, map_location="cpu", mmap=True, weights_only=False
        )
        self.checkpoint_load_count = 1
        s = self.payload
        if s["schema"] != "tgid-msr/detector-v1":
            raise ValueError("Unsupported checkpoint schema")
        self.classes = s["classes"]
        self.k = len(self.classes)
        b = s["backbone"]
        cfg = b["config"]
        self.graph = FoundationGraphDetector(cfg, num_classes=self.k, device=device)
        self.graph.load_parameters(b["model"])
        self.graph.eval()
        self.graph.requires_grad_(False)
        self.head = joblib.load(io.BytesIO(b["head"]))
        self.neural = FlowResidual(
            cfg["statistics_dim"], cfg["netfound_dim"], self.k
        ).to(device)
        self.neural.load_state_dict(s["neural"]["state"])
        self.neural.eval()
        self.neural.requires_grad_(False)
        self.tree = booster(s["boosted"]["weights"])
        self.raw = booster(s["raw"]["weights"])
        self.cat = categorical(s["categorical"]["weights_blob"])
        g = s["graph"]
        self.sd = len(g["normalizer"]["mean"]) - cfg["netfound_dim"]
        self.relation = RelationKnowledgeExpert(
            self.sd, cfg["netfound_dim"], self.k, 128, 4, 0.15
        ).to(device)
        self.relation.load_state_dict(g["state"])
        self.relation.eval()
        self.relation.requires_grad_(False)
        self.bank = SourceRelationBank(
            [g["bank"][f"mean_{j}"] for j in range(6)],
            [g["bank"][f"count_{j}"] for j in range(6)],
            device,
        )
        self.residual_model = booster(s["residual"]["weights"])
        self.pair_models = [
            (
                spec,
                (
                    booster(spec["weights"])
                    if spec["kind"] == "numeric_pair"
                    else categorical(spec["weights"])
                ),
            )
            for spec in s["pair_experts"]
        ]
        m = s["neighborhood"]["memory"]
        self.neighbors = SourceNeighborhood(
            m["statistics"], m["latent"], m["labels"], self.k, device
        )
        self.counts = np.bincount(m["labels"], minlength=self.k)

    def validate(self, attributes):
        if set(attributes) != INPUTS:
            raise ValueError("Only declared observed attributes enter inference")
        n = len(attributes["x"])
        if any((len(v) != n for v in attributes.values())):
            raise ValueError("Input rows differ")
        return n

    @torch.no_grad()
    def relation_features(self, a):
        """Fitted source keys locate attributes; queries never update the bank."""
        n = self.validate(a)
        g = self.payload["graph"]
        memory = g["bank"]
        keys, valid = relation_keys(
            a["source_host"],
            a["destination_host"],
            a["transport"][:, 0],
            a["transport"][:, 2],
        )
        indices = []
        for j, (key, good) in enumerate(zip(keys, valid)):
            key = structured(key)
            unique = memory[f"key_{j}"]
            if len(unique):
                loc = np.searchsorted(unique, key)
                safe = np.minimum(loc, len(unique) - 1)
                indices.append(
                    np.where(
                        good & (loc < len(unique)) & (unique[safe] == key), loc, -1
                    )
                )
            else:
                indices.append(np.full(n, -1, dtype=np.int64))
        idx = torch.as_tensor(np.column_stack(indices), device=self.device)
        mean = torch.as_tensor(g["normalizer"]["mean"], device=self.device)
        scale = torch.as_tensor(g["normalizer"]["scale"], device=self.device)
        latent = np.empty((n, 128), np.float32)
        logits = np.empty((n, self.k), np.float32)
        captured = {}
        hook = self.relation.focal.register_forward_hook(
            lambda m, i, o: captured.update(value=o)
        )
        try:
            for start in range(0, n, 512):
                end = min(start + 512, n)
                x = torch.cat(
                    (
                        torch.as_tensor(a["numeric"][start:end], device=self.device),
                        torch.as_tensor(a["e"][start:end], device=self.device),
                    ),
                    dim=1,
                ).float()
                x = ((x.double() - mean) / scale).clamp(-8, 8).float()
                context, count, mask = self.bank.gather(
                    x, idx[start:end], exclude_self=False
                )
                logits[start:end] = self.relation(x, context, count, mask).cpu().numpy()
                latent[start:end] = captured["value"].cpu().numpy()
        finally:
            hook.remove()
        return (latent, logits)

    @torch.no_grad()
    def backbone_features(self, a):
        b = self.payload["backbone"]
        v = {
            key: torch.as_tensor(a[key], device=self.device)
            for key in ("x", "e", "src", "dst", "timestamp")
        }
        if b["collect_style"] == "known_time_partition":
            return extract(
                self.graph, v, np.arange(len(a["x"])), b["source_state"], self.k, 512
            )
        self.graph.inherit_source_state(b["source_state"])
        capture = {}
        n = len(a["x"])
        f = np.empty((n, 192), np.float32)
        l = np.empty((n, self.k), np.float32)
        h1 = self.graph.encoder.register_forward_hook(
            lambda m, i, o: capture.update(enc=o)
        )
        h2 = self.graph.classifier.register_forward_pre_hook(
            lambda m, i: capture.update(head=i[0])
        )
        try:
            for start in range(0, n, 512):
                stop = min(start + 512, n)
                q = {k: z[start:stop] for (k, z) in v.items()}
                out = self.graph.logits(
                    q["x"], q["e"], q["src"], q["dst"], q["timestamp"], use_history=None
                )
                self.graph.commit_state()
                l[start:stop] = out.cpu().numpy()
                f[start:stop] = (
                    torch.cat((capture["head"], capture["enc"]), 1).cpu().numpy()
                )
        finally:
            h1.remove()
            h2.remove()
        return (f, l)

    def refresh_upstream(
        self,
        class_signal,
        raw_parameters=None,
        categorical_parameters=None,
        graph_parameters=None,
        residual_rounds=None,
    ):
        """Recompute dependent residual trees for an upstream numeric proposal.

        These are actual attribute-derived logits from this loaded model. Pair
        signal depends only on attributes/graph features and stays unchanged.
        No cached test answer or score participates in the composition.
        """
        s = self.payload
        e = class_signal
        r = raw_parameters or s["raw"]
        c = categorical_parameters or s["categorical"]
        g = graph_parameters or s["graph"]
        base = fuse_raw(e["upstream_base"], e["raw_logits"], r)
        if s["backbone"]["collect_style"] != "native":
            base = np.log(_softmax(base))
        cat = conditional(
            base,
            e["categorical_logits"] / c["temperature"],
            c["offset"],
            c["weights"],
            c["bias"],
        )
        parent = softmax(
            (1 - g["strength"]) * np.log(cat)
            + g["strength"] * e["graph_logits"] / g["temperature"]
            + g["offset"],
            axis=1,
        )
        rounds = (
            s["residual"]["rounds"] if residual_rounds is None else int(residual_rounds)
        )
        delta = residual_prediction(
            self.residual_model,
            signal_features(
                e["statistics"], e["latent"], e["aux_graph_logits"], parent
            ),
            self.k,
            rounds,
        )
        return dict(e, parent=parent, delta=delta)

    def parent_probability(self, class_signal, readout=None, pairs=None):
        s = self.payload
        e = class_signal
        return pair_predict(
            e["parent"],
            e["delta"],
            s["residual"]["fitted"],
            s["backbone"]["prior"],
            readout or s["readout"],
            e["numeric_margin"],
            e["transport_margin"],
            pairs or s["pairs"],
        )[0]

    def local_probability(self, statistics, latent, parameters=None):
        m = self.payload["neighborhood"]["memory"]
        params = parameters or self.payload["neighborhood"]["selected"]["model"]
        if torch.backends.cuda.matmul.allow_tf32:
            raise ValueError("TF32 changes frozen retrieval arithmetic")
        distances = []
        neighbors = []
        for start in range(0, len(statistics), 256):
            st = transform(
                statistics[start : start + 256], m["stat_mean"], m["stat_scale"]
            )
            lh = transform(
                latent[start : start + 256], m["latent_mean"], m["latent_scale"]
            )
            d, ix = self.neighbors.neighbors(st, lh, (params["mixture"],), 64)[0]
            distances.append(d)
            neighbors.append(ix)
        return (
            posterior(
                np.concatenate(distances),
                np.concatenate(neighbors),
                m["labels"],
                self.counts,
                self.k,
                params["count"],
                params["temperature"],
                params["prior_power"],
                device=self.device,
            )
            .cpu()
            .numpy()
        )
