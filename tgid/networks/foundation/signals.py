from scipy.special import softmax
import numpy as np


def center(scores):
    value = np.asarray(scores, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] < 2 or (not np.isfinite(value).all()):
        raise ValueError("Expected finite N by K signal")
    return value - value.mean(axis=1, keepdims=True)


def predict(base, expert, parent_offset, weights, residual_offset):
    base, expert = (center(base), center(expert))
    weights = np.asarray(weights, dtype=np.float64)
    if base.shape != expert.shape or weights.shape != (base.shape[1],):
        raise ValueError("Signal/class dimensions disagree")
    if not np.isfinite(weights).all() or (weights <= 0).any() or (weights >= 1).any():
        raise ValueError("Every class must use both signal branches")
    return softmax(
        base + (expert - base) * weights + parent_offset + residual_offset, axis=1
    )


def fuse(base, raw, parameters):
    base = np.asarray(base)
    raw = np.asarray(raw)
    if base.ndim != 2 or raw.shape != base.shape:
        raise ValueError("Raw and encoded signal shapes differ")
    anchor = float(parameters["strength"])
    weight = np.asarray(
        parameters.get("class_strength", np.full(base.shape[1], anchor)),
        dtype=np.float64,
    )
    if (
        weight.shape != (base.shape[1],)
        or not np.isfinite(weight).all()
        or (not 0 < anchor < 1)
        or (weight <= 0).any()
        or (weight >= 1).any()
    ):
        raise ValueError("Each output class must retain both signal branches")
    scalar = (1 - anchor) * base + anchor * raw + parameters["offset"]
    return center(scalar + (weight - anchor)[None, :] * (raw - base))
