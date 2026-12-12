import numpy as np


def _scaled(value, factor):
    x = np.asarray(value, dtype=np.float64)
    if not np.isfinite(x).all() or not ((0 < x) & (x < 1)).all():
        raise ValueError("Every source expert must retain interior mixture weights")
    p = factor * x / (1.0 - x + factor * x)
    if not np.all((p > 0.0) & (p < 1.0)):
        raise ValueError("The requested odds would remove a signal branch")
    return float(p) if p.ndim == 0 else p


def upstream_parameters(original, factor):
    """Scale positive odds uniformly across classes, before conditional and pair scoring."""
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Upstream mixture odds must be finite and positive")
    if factor == 1.0:
        return original
    raw, cat, graph = original
    adjusted = dict(raw, strength=_scaled(raw["strength"], factor))
    if "class_strength" in raw:
        adjusted["class_strength"] = _scaled(raw["class_strength"], factor)
    return (
        adjusted,
        dict(cat, weights=_scaled(cat["weights"], factor)),
        dict(graph, strength=_scaled(graph["strength"], factor)),
    )


def install_upstream(model, factor):
    if factor == 1.0 and (not hasattr(model, "_original_upstream")):
        return
    fd = model.foundation
    keys = ("raw", "categorical", "graph")
    if not hasattr(model, "_original_upstream"):
        model._original_upstream = tuple((fd.payload[key] for key in keys))
    for key, values in zip(keys, upstream_parameters(model._original_upstream, factor)):
        fd.payload[key] = values


def apply_readout_parameters(head, parameters):
    from dataclasses import replace
    import math

    basic = {"strength", "width", "bound", "share"}
    full = basic | {"mass", "power"}
    if (
        set(parameters) not in (basic, full, full | {"transport_scale"})
        or any((not math.isfinite(v) or v <= 0 for v in parameters.values()))
        or parameters["share"] >= 1
    ):
        raise ValueError(
            "Expected positive readout parameters and an interior pool share"
        )
    head.config = replace(
        head.config,
        posterior_strength=parameters["strength"],
        posterior_bandwidth=parameters["width"],
        max_logit_increment=parameters["bound"],
    )
    pool = {
        name: parameters[name]
        for name in ("share", "mass", "power")
        if name in parameters
    }
    head.pool_parameters = replace(head.pool_parameters, **pool)
    head.transport_scale = parameters.get("transport_scale", 1.0)


def foundation_readout(payload, original, temperature_factor, residual_odds):
    """Adjust two existing foundation coefficients from the checkpoint's original readout."""
    import numpy as np

    if any((not np.isfinite(x) or x <= 0 for x in (temperature_factor, residual_odds))):
        raise ValueError(
            "Foundation temperature and residual odds must be finite and positive"
        )
    if temperature_factor == 1.0 and residual_odds == 1.0:
        return original
    revised = dict(
        original, parent_temperature=original["parent_temperature"] * temperature_factor
    )
    if residual_odds != 1.0:
        weights = original.get("residual_weights")
        if weights is None:
            weights = np.clip(
                np.asarray(payload["residual"]["fitted"]["weights"])
                * original["gain_multiplier"],
                0.005,
                0.995,
            )
        weights = np.asarray(weights, dtype=np.float64)
        revised["residual_weights"] = np.clip(
            weights * residual_odds / (1 - weights + weights * residual_odds),
            0.005,
            0.995,
        )
    return revised


NEIGHBOR_FACTORS = (
    "neighbor_mixture_odds",
    "neighbor_temperature_factor",
    "neighbor_gain_factor",
)


PAIR_FACTORS = (
    "pair_strength_factor",
    "pair_transport_odds",
    "pair_margin_temperature_factor",
)


RELATION_FACTORS = (
    "relation_pair_gain",
    "relation_score_factor",
    "relation_stability_factor",
    "relation_reliability_temperature_factor",
)


def pair_parameters(original, strength, odds, temperature):
    """Positive rescaling of coefficients on foundation's existing, ordered source-class edges."""
    import numpy as np

    if not all((np.isfinite(x) and x > 0 for x in (strength, odds, temperature))):
        raise ValueError("Pair coefficients require finite positive factors")
    if (strength, odds, temperature) == (1.0, 1.0, 1.0):
        return original
    p = dict(original)
    if strength != 1.0:
        p["alpha"] = np.minimum(
            1.0, np.asarray(original["alpha"], dtype=np.float64) * strength
        )
    if odds != 1.0:
        beta = np.asarray(original["beta"], dtype=np.float64)
        p["beta"] = beta * odds / (1.0 - beta + beta * odds)
        if np.any((p["beta"] <= 0.0) | (p["beta"] >= 1.0)):
            raise ValueError("Both original pair experts must retain positive weight")
    if temperature != 1.0:
        p["temperature"] = (
            np.asarray(original["temperature"], dtype=np.float64) * temperature
        )
    return p


def apply_relation_factors(head, factors):
    import math
    import torch
    from dataclasses import replace

    if not all((math.isfinite(x) and x > 0 for x in factors)):
        raise ValueError("Relation coefficients require finite positive factors")
    if factors == (1.0, 1.0, 1.0, 1.0) and (
        not hasattr(head, "_checkpoint_relation_scalars")
    ):
        return
    if not hasattr(head, "_checkpoint_relation_scalars"):
        head._checkpoint_relation_scalars = (
            head.pair[-1].weight.detach().clone(),
            float(head.log_score_temperature.detach()),
            head.config.stability_penalty,
            head.config.reliability_temperature,
        )
    w, log_score, penalty, reliability = head._checkpoint_relation_scalars
    gain, temp, stability, trust = factors
    with torch.no_grad():
        head.pair[-1].weight.copy_(w if gain == 1.0 else w * gain)
        head.log_score_temperature.fill_(
            log_score if temp == 1.0 else log_score + math.log(temp)
        )
    head.config = replace(
        head.config,
        stability_penalty=penalty * stability,
        reliability_temperature=reliability * trust,
    )


def neighborhood_parameters(original, mix_odds, temperature_factor, gain_factor):
    """Rescale foundation's existing two-view neighborhood, kernel and residual from its saved state."""
    import numpy as np

    factors = (mix_odds, temperature_factor, gain_factor)
    if not all((np.isfinite(x) and x > 0 for x in factors)):
        raise ValueError("Neighborhood factors must be finite and positive")
    if factors == (1.0, 1.0, 1.0):
        return original
    params = dict(original["model"])
    if mix_odds != 1.0:
        m = params["mixture"]
        params["mixture"] = m * mix_odds / (1.0 - m + m * mix_odds)
        if not 0.0 < params["mixture"] < 1.0:
            raise ValueError("Both neighborhood views must remain active")
    params["temperature"] *= temperature_factor
    if not np.isfinite(params["temperature"]) or params["temperature"] <= 0:
        raise ValueError("Invalid neighborhood kernel temperature")
    gains = (
        original["gains"]
        if gain_factor == 1.0
        else np.clip(np.asarray(original["gains"]) * gain_factor, 0.01, 1.0)
    )
    return dict(original, model=params, gains=gains)


def apply_scene_parameters(model, parameters):
    """Install the scalar profile across the few-shot reference and final readout."""
    import math
    import torch

    numeric = dict(parameters)
    from tgid.networks.foundation.readout_weights import install_upstream

    install_upstream(model, numeric.pop("upstream_expert_odds", 1.0))
    order = numeric.pop("reference_power_first", None)
    if order is not None or getattr(model, "_reference_order_bound", False):
        if order not in (None, 0, 1):
            raise ValueError("Invalid statistical normalization reduction order")
        expert = model.reference.estimator
        expert.normalization_order = (
            None if order is None else ("power", "none") if order else ("none", "power")
        )
        model._reference_order_bound = order is not None
    pair_factors = tuple((numeric.pop(k, 1.0) for k in PAIR_FACTORS))
    if pair_factors != (1.0, 1.0, 1.0) or hasattr(model, "_original_foundation_pairs"):
        payload = model.foundation.payload
        original = getattr(model, "_original_foundation_pairs", payload["pairs"])
        payload["pairs"] = pair_parameters(original, *pair_factors)
        model._original_foundation_pairs = original
    apply_relation_factors(
        model.component, tuple((numeric.pop(k, 1.0) for k in RELATION_FACTORS))
    )
    neighbor_factors = tuple((numeric.pop(k, 1.0) for k in NEIGHBOR_FACTORS))
    if neighbor_factors != (1.0, 1.0, 1.0) or hasattr(
        model, "_original_foundation_neighborhood"
    ):
        n = model.foundation.payload["neighborhood"]
        original = getattr(model, "_original_foundation_neighborhood", n["selected"])
        n["selected"] = neighborhood_parameters(original, *neighbor_factors)
        model._original_foundation_neighborhood = original
    table_scale = numeric.pop("table_scale", 1.0)
    if not math.isfinite(table_scale) or table_scale <= 0:
        raise ValueError("Expected a finite positive conditional-table scale")
    exponent = numeric.pop("column_prior_exponent", 0.0)
    if not math.isfinite(exponent) or not 0 <= exponent <= 2:
        raise ValueError("Expected a column prior exponent between zero and two")
    expert_outlier = numeric.pop("expert_outlier", None)
    foundation_temperature = numeric.pop("foundation_temperature", 1.0)
    foundation_residual_odds = numeric.pop("foundation_residual_odds", 1.0)
    odds = numeric.pop("rank_odds", 1.0)
    transport_odds = numeric.pop("transport_odds", 1.0)
    view_odds = numeric.pop("view_odds", None)
    if not math.isfinite(odds) or odds <= 0:
        raise ValueError("Expected finite positive raw/rank odds")
    if view_odds is not None and (not math.isfinite(view_odds) or view_odds <= 0):
        raise ValueError("Expected positive graph/relation view odds")
    if not math.isfinite(transport_odds) or transport_odds <= 0:
        raise ValueError("Expected positive support-transport odds")
    if expert_outlier is not None and (
        not math.isfinite(expert_outlier) or expert_outlier <= 0
    ):
        raise ValueError("Expected a finite, positive statistical outlier threshold")
    apply_readout_parameters(model.component, numeric)
    model.component.column_prior_exponent = exponent
    model.component.table_scale = table_scale
    model.component.transport_odds = transport_odds
    if view_odds is not None or getattr(model, "_view_odds_overridden", False):
        record = model.foundation.payload["support_pool"]["view_parameters"]
        logits = model.component.view_logits
        if view_odds is None or view_odds == record["view_odds"]:
            values = logits.new_tensor(record["effective"])
        else:
            delta = 0.5 * math.log(view_odds)
            values = logits.new_tensor(record["initial"]) + logits.new_tensor(
                [delta, -delta, 0.0]
            )
        with torch.no_grad():
            logits.copy_(values)
        model._view_odds_overridden = view_odds is not None
    model.reference.rank_odds = odds
    if expert_outlier is not None or getattr(
        model, "_expert_outlier_overridden", False
    ):
        default = model.shared_expert["parameters"]["outlier_threshold"]
        threshold = default if expert_outlier is None else expert_outlier
        model.reference.estimator.set_params(outlier_threshold=threshold)
        model._expert_outlier_overridden = threshold != default
    if (
        foundation_temperature != 1.0
        or foundation_residual_odds != 1.0
        or hasattr(model, "_original_foundation_readout")
    ):
        payload = model.foundation.payload
        original = getattr(model, "_original_foundation_readout", payload["readout"])
        revised = foundation_readout(
            payload, original, foundation_temperature, foundation_residual_odds
        )
        model._original_foundation_readout = original
        payload["readout"] = revised
