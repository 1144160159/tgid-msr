from tgid.networks.transfer.relations import response
import numpy as np


def refine(scores, pairs, pair_margins, alpha, tau, temperature, soft_fraction=None):
    z = np.asarray(scores, dtype=np.float64)
    m = np.asarray(pair_margins, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] < 2 or m.shape != (len(z), len(pairs)):
        raise ValueError("Confusion-pair signal shape mismatch")
    if not np.isfinite(z).all() or not np.isfinite(m).all():
        raise ValueError("Nonfinite pair signal")
    alpha = np.broadcast_to(np.asarray(alpha, dtype=np.float64), (len(pairs),))
    tau = np.broadcast_to(np.asarray(tau, dtype=np.float64), (len(pairs),))
    temperature = np.broadcast_to(
        np.asarray(temperature, dtype=np.float64), (len(pairs),)
    )
    smooth = (
        None
        if soft_fraction is None
        else np.broadcast_to(np.asarray(soft_fraction, dtype=np.float64), (len(pairs),))
    )
    if smooth is not None and (
        not np.isfinite(smooth).all() or (smooth <= 0).any() or (smooth > 1).any()
    ):
        raise ValueError("Every active smooth-margin coefficient must be in (0, 1]")
    if (
        (alpha <= 0).any()
        or (alpha > 1).any()
        or (tau <= 0).any()
        or (temperature <= 0).any()
        or (not np.isfinite(np.r_[alpha, tau, temperature]).all())
    ):
        raise ValueError("Every dataset needs a positive, finite refinement rule")
    if len(set((tuple(pair) for pair in pairs))) != len(pairs):
        raise ValueError("Duplicate pair")
    leading = np.argsort(-z, axis=1, kind="stable")[:, :2]
    key = np.sort(leading, axis=1)
    out = z.copy()
    routed = np.zeros(len(z), dtype=bool)
    certified = np.ones(len(z), dtype=bool)
    applied = np.zeros(len(z), dtype=np.float64)
    bound = np.zeros(len(z), dtype=np.float64)
    for col, (left, right) in enumerate(pairs):
        if not 0 <= left < right < z.shape[1]:
            raise ValueError("Invalid source class pair")
        rows = np.flatnonzero((key[:, 0] == left) & (key[:, 1] == right))
        if not len(rows):
            continue
        gap = z[rows, right] - z[rows, left]
        target = response(
            m[rows, col] / temperature[col], None if smooth is None else smooth[col]
        )
        rho = alpha[col] / (1 + np.abs(gap) / tau[col])
        change = rho * (target - gap)
        out[rows, left] -= 0.5 * change
        out[rows, right] += 0.5 * change
        routed[rows] = True
        applied[rows] = rho
        bound[rows] = 0.5 * np.abs(change)
        certified[rows] = np.abs(gap) > np.abs(change) + 1e-10
    return (
        out,
        dict(
            routed=routed,
            certified_unchanged=certified,
            strength=applied,
            logit_change_bound=bound,
        ),
    )
