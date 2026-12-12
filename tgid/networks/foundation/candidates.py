from tgid.networks.transfer.relations import response
from tgid.networks.foundation.transport_refinement import mix_pair_signal
from tgid.networks.foundation.transport_refinement import refine_transport
import numpy as np


def refine_candidates(
    scores,
    pairs,
    numeric,
    transport,
    alpha,
    tau,
    temperature,
    beta,
    offset=0.0,
    candidate_width=2,
    secondary_strength=0.0,
    secondary_pair_strengths=None,
    soft_fraction=None,
    numeric_compression=None,
    transport_compression=None,
):
    z = np.asarray(scores, dtype=np.float64)
    out, diagnostic = refine_transport(
        z,
        pairs,
        numeric,
        transport,
        alpha,
        tau,
        temperature,
        beta,
        offset,
        soft_fraction,
        numeric_compression,
        transport_compression,
    )
    if (
        not isinstance(candidate_width, (int, np.integer))
        or not 2 <= candidate_width <= z.shape[1]
    ):
        raise ValueError(
            "Candidate width must be an integer from 2 through the output width"
        )
    if candidate_width == 2:
        if secondary_strength != 0 or secondary_pair_strengths is not None:
            raise ValueError("The archived two-class control has no secondary edges")
        return (out, diagnostic)
    if not np.isfinite(secondary_strength) or not 0 < secondary_strength <= 1:
        raise ValueError("Extended candidates require a positive bounded edge strength")
    width = len(pairs)
    smooth = (
        None
        if soft_fraction is None
        else np.broadcast_to(np.asarray(soft_fraction, dtype=np.float64), (width,))
    )
    strengths = np.asarray(
        (
            secondary_pair_strengths
            if secondary_pair_strengths is not None
            else np.full(width, secondary_strength)
        ),
        dtype=np.float64,
    )
    if (
        strengths.shape != (width,)
        or not np.isfinite(strengths).all()
        or (strengths <= 0).any()
        or (strengths > 1).any()
    ):
        raise ValueError(
            "Every source-pair coefficient must be positive and at most one"
        )
    alpha, tau, temperature, offset = [
        np.broadcast_to(np.asarray(v, dtype=np.float64), (width,))
        for v in (alpha, tau, temperature, offset)
    ]
    margins = (
        mix_pair_signal(
            numeric, transport, beta, numeric_compression, transport_compression
        )
        + offset
    )
    leading = np.argsort(-z, axis=1, kind="stable")[:, :candidate_width]
    top_two = np.sort(leading[:, :2], axis=1)
    included = np.zeros(z.shape, dtype=bool)
    np.put_along_axis(included, leading, True, axis=1)
    change = np.zeros_like(z)
    adjustment = np.zeros_like(z)
    count = np.zeros(len(z), dtype=np.int64)
    for index, (left, right) in enumerate(pairs):
        use = included[:, left] & included[:, right]
        use &= ~((top_two[:, 0] == left) & (top_two[:, 1] == right))
        rows = np.flatnonzero(use)
        if not len(rows):
            continue
        gap = z[rows, right] - z[rows, left]
        target = response(
            margins[rows, index] / temperature[index],
            None if smooth is None else smooth[index],
        )
        rho = alpha[index] / (1 + np.abs(gap) / tau[index])
        update = 0.5 * rho * (target - gap)
        change[rows, left] -= update
        change[rows, right] += update
        adjustment[rows, left] -= (strengths[index] - secondary_strength) * update
        adjustment[rows, right] += (strengths[index] - secondary_strength) * update
        count[rows] += 1
    change *= secondary_strength / np.maximum(count, 1)[:, None]
    change += adjustment / np.maximum(count, 1)[:, None]
    updated = out + change
    bound = np.abs(updated - z).max(1)
    ordered = np.sort(z, axis=1)
    diagnostic = dict(
        diagnostic,
        top_two_logit_change_bound=diagnostic["logit_change_bound"],
        top_two_certified_unchanged=diagnostic["certified_unchanged"],
        routed=diagnostic["routed"] | (count > 0),
        logit_change_bound=bound,
        certified_unchanged=ordered[:, -1] - ordered[:, -2] > 2 * bound + 1e-10,
        secondary_edge_count=count,
        secondary_logit_bound=np.abs(change).max(1),
        candidate_width=candidate_width,
    )
    return (updated, diagnostic)
