import numpy as np
import xgboost as xgb


def parent_logits(probability):
    p = np.asarray(probability, dtype=np.float64)
    if p.ndim != 2 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid retained probabilities")
    if not np.allclose(p.sum(1), 1.0, atol=1e-07, rtol=1e-07):
        raise ValueError("Retained probability rows must sum to one")
    return np.log(np.clip(p, 1e-300, 1.0))


def signal_features(numeric, latent, graph_logits, probability):
    """Only attributes and frozen model signal; no IDs, labels or timestamps."""
    logp = parent_logits(probability)
    centered = logp - logp.mean(1, keepdims=True)
    graph = np.asarray(graph_logits, dtype=np.float64)
    graph = graph - graph.mean(1, keepdims=True)
    ordered = np.sort(logp, axis=1)
    entropy = -(np.asarray(probability) * logp).sum(1, keepdims=True)
    margin = (ordered[:, -1] - ordered[:, -2])[:, None]
    parts = (
        numeric,
        latent,
        centered,
        probability,
        graph,
        graph - centered,
        entropy,
        margin,
    )
    if any((len(v) != len(logp) for v in parts)):
        raise ValueError("Misaligned signal rows")
    result = np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite readout signal")
    return result


def residual_prediction(booster, features, classes, rounds):
    """Return tree-only increments (not complete margins or probabilities)."""
    matrix = xgb.DMatrix(
        features,
        base_margin=np.zeros((len(features), classes), dtype=np.float32),
        nthread=2,
    )
    return booster.predict(
        matrix, output_margin=True, strict_shape=True, iteration_range=(0, rounds)
    ).astype(np.float64)
