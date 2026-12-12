from tgid.networks.foundation.decision_residual import parent_logits
from scipy.special import softmax
import numpy as np


def predict(probability, delta, gains, bias):
    z = parent_logits(probability)
    d = np.asarray(delta, dtype=np.float64)
    g = np.asarray(gains, dtype=np.float64)
    b = np.asarray(bias, dtype=np.float64)
    k = z.shape[1]
    if d.shape != z.shape or g.shape != (k,) or b.shape != (k,):
        raise ValueError("Residual and class parameter dimensions differ")
    if not all((np.isfinite(x).all() for x in (d, g, b))):
        raise ValueError("Nonfinite contextual signal")
    if np.any(g < 0.01) or np.any(g > 1.0) or np.ptp(b) > 2.0 + 1e-10:
        raise ValueError("Class gains must be positive and global biases bounded")
    change = (d - d.mean(1, keepdims=True)) * g + b
    change -= change.mean(1, keepdims=True)
    bound = np.abs(change).max(1)
    top = np.sort(z, axis=1)
    return (
        softmax(z + change, axis=1),
        dict(
            logit_change_bound=bound,
            certified_unchanged=top[:, -1] - top[:, -2] > 2 * bound + 1e-10,
        ),
    )
