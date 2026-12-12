from tgid.networks.foundation.candidates import refine_candidates
from tgid.networks.foundation.decision_residual import parent_logits
from tgid.networks.foundation.flow_scores import predict as affine_predict
from scipy.special import softmax


def predict(
    parent_probability,
    residual,
    fitted,
    prior,
    parameters,
    numeric_margin,
    transport_margin,
    pair_parameters,
):
    base_probability = affine_predict(
        parent_probability, residual, fitted, prior, parameters
    )
    s = pair_parameters
    scores, diagnostic = refine_candidates(
        parent_logits(base_probability),
        s["pairs"],
        numeric_margin,
        transport_margin,
        s["alpha"],
        s["tau"],
        s["temperature"],
        s["beta"],
        s["offset"],
        candidate_width=s.get("candidate_width", 2),
        secondary_strength=s.get("secondary_strength", 0.0),
        secondary_pair_strengths=s.get("secondary_pair_strengths"),
        soft_fraction=s.get("soft_fraction"),
        numeric_compression=s.get("numeric_compression"),
        transport_compression=s.get("transport_compression"),
    )
    return (softmax(scores, axis=1), base_probability, diagnostic)
