from tgid.networks.foundation.pair_refinement import refine
from tgid.networks.transfer.relations import compress
import numpy as np


def mix_pair_signal(
    numeric_margin,
    transport_margin,
    beta,
    numeric_compression=None,
    transport_compression=None,
):
    numeric = np.asarray(numeric_margin, dtype=np.float64)
    transport = np.asarray(transport_margin, dtype=np.float64)
    if numeric.ndim != 2 or transport.shape != numeric.shape:
        raise ValueError("Pair expert shapes differ")
    beta = np.broadcast_to(np.asarray(beta, dtype=np.float64), (numeric.shape[1],))
    if not np.isfinite(beta).all() or (beta <= 0).any() or (beta >= 1).any():
        raise ValueError("Both sources of pair signal must stay active")
    if not np.isfinite(numeric).all() or not np.isfinite(transport).all():
        raise ValueError("Nonfinite pair expert signal")
    if (numeric_compression is None) != (transport_compression is None):
        raise ValueError("Both signal sources use the same response family")
    if numeric_compression is not None:
        shape = (numeric.shape[1],)
        numeric = compress(
            numeric,
            np.broadcast_to(np.asarray(numeric_compression, dtype=np.float64), shape),
        )
        transport = compress(
            transport,
            np.broadcast_to(np.asarray(transport_compression, dtype=np.float64), shape),
        )
    return numeric * (1 - beta) + transport * beta


def refine_transport(
    scores,
    pairs,
    numeric_margin,
    transport_margin,
    alpha,
    tau,
    temperature,
    beta,
    offset=0.0,
    soft_fraction=None,
    numeric_compression=None,
    transport_compression=None,
):
    offset = np.broadcast_to(np.asarray(offset, dtype=np.float64), (len(pairs),))
    if not np.isfinite(offset).all():
        raise ValueError("Nonfinite global pair offset")
    return refine(
        scores,
        pairs,
        mix_pair_signal(
            numeric_margin,
            transport_margin,
            beta,
            numeric_compression,
            transport_compression,
        )
        + offset,
        alpha,
        tau,
        temperature,
        soft_fraction,
    )
