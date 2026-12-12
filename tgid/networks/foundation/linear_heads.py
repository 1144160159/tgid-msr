import numpy as np
import torch


def _collect(model, values, indices, batch_size, k):
    enc_out = np.zeros((len(indices), 64), dtype=np.float32)
    head_out = np.zeros((len(indices), 128), dtype=np.float32)
    logits_out = np.zeros((len(indices), k), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            idx = np.asarray(indices[start : start + batch_size], dtype=np.int64)
            idx_t = torch.as_tensor(idx, dtype=torch.long, device=values["x"].device)
            known = values["timestamp"][idx_t] >= 0
            for mask, history in ((known, True), (~known, False)):
                sel = torch.nonzero(mask, as_tuple=False).flatten()
                if len(sel) == 0:
                    continue
                sub = idx_t[sel]
                out = model.logits(
                    values["x"][sub],
                    values["e"][sub],
                    values["src"][sub],
                    values["dst"][sub],
                    values["timestamp"][sub],
                    use_history=history,
                )
                model.commit_state()
                pos = sel.cpu().numpy() + start
                enc_out[pos] = _CAP["enc"].detach().cpu().numpy()
                head_out[pos] = _CAP["head"].detach().cpu().numpy()
                logits_out[pos] = out.detach().cpu().numpy()
    return (enc_out, head_out, logits_out)


_CAP = {}


def _softmax(x):
    x = x.astype(np.float64)
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


EPS = 1e-12


def linear_scores(model, x, classes):
    output = np.full((len(x), classes), -40.0, dtype=np.float64)
    if model["classifier"] is None:
        output[:, model["classes"][0]] = 0.0
        return output
    scores = model["classifier"].decision_function(model["scaler"].transform(x))
    if scores.ndim == 1:
        scores = np.stack((-scores / 2, scores / 2), 1)
    output[:, model["classes"]] = scores
    return output


def prototype_scores(model, x):
    z = model["scaler"].transform(x)
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), EPS)
    return z @ model["means"].T


def scores(artifact, x, classes, missing):
    kind = artifact["kind"]
    if kind == "prototype":
        return (prototype_scores(artifact["prototype"], x), None)
    if kind == "prototype_residual":
        return (
            linear_scores(artifact["flat"], x, classes),
            prototype_scores(artifact["prototype"], x),
        )
    if kind == "flag":
        return (linear_scores(artifact["flat"], np.c_[x, missing], classes), None)
    if kind == "separate":
        out = np.zeros((len(x), classes))
        for flag in (0, 1):
            mask = missing == flag
            if mask.any():
                out[mask] = linear_scores(artifact["parts"][flag], x[mask], classes)
        return (out, None)
    if kind in ("hard_hierarchy", "soft_hierarchy"):
        gate = _softmax(linear_scores(artifact["gate"], x, 2))
        attack = _softmax(linear_scores(artifact["attack"], x, classes)[:, 1:])
        probability = np.c_[gate[:, 0], gate[:, 1, None] * attack]
        if kind == "hard_hierarchy":
            normal = gate.argmax(1) == 0
            probability[normal] = 0.0
            probability[normal, 0] = 1.0
            probability[~normal, 0] = 0.0
            probability[~normal, 1:] = attack[~normal]
        return (np.log(np.clip(probability, EPS, 1)), None)
    if kind == "confusion_hierarchy":
        group = linear_scores(artifact["gate"], x, len(artifact["groups"])).argmax(1)
        out = np.full((len(x), classes), -40.0)
        for gi, members in enumerate(artifact["groups"]):
            mask = group == gi
            if mask.any():
                out[mask] = linear_scores(artifact["parts"][gi], x[mask], classes)
        return (out, None)
    return (linear_scores(artifact["flat"], x, classes), None)


def extract(model, values, indices, state, classes, batch=512):

    def enc_hook(_module, _inputs, result):
        _CAP["enc"] = result

    def head_hook(_module, inputs, _result):
        _CAP["head"] = inputs[0]

    h1 = model.encoder.register_forward_hook(enc_hook)
    h2 = model.classifier.register_forward_hook(head_hook)
    try:
        if state is None:
            model.reset_state()
        else:
            model.inherit_source_state(state)
        encoded, endpoint, logits = _collect(model, values, indices, batch, classes)
        return (np.concatenate((endpoint, encoded), 1), logits)
    finally:
        h1.remove()
        h2.remove()


def anchor_scores(base_logits, head_logits, tau, prior):
    return (
        np.log(
            np.clip(0.5 * _softmax(base_logits) + 0.5 * _softmax(head_logits), 1e-12, 1)
        )
        - tau * np.log(prior)[None, :]
    )
