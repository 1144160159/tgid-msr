import numpy as np
import torch


def transform(values, mean, scale):
    x = np.asarray(values, dtype=np.float64)
    result = np.clip((x - mean) / scale, -8.0, 8.0) / np.sqrt(x.shape[1])
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite source-normalized features")
    return np.ascontiguousarray(result, dtype=np.float32)


class SourceNeighborhood:

    def __init__(self, statistics, latent, labels, classes, device="cuda"):
        if len(statistics) != len(latent) or len(latent) != len(labels):
            raise ValueError("Source memory rows disagree")
        self.statistics = torch.as_tensor(
            statistics, dtype=torch.float32, device=device
        )
        self.latent = torch.as_tensor(latent, dtype=torch.float32, device=device)
        self.labels = torch.as_tensor(labels, dtype=torch.long, device=device)
        self.classes, self.device = (classes, device)
        self.counts = torch.bincount(self.labels, minlength=classes).double()
        if len(self.counts) != classes or torch.any(self.counts == 0):
            raise ValueError("Every registered class needs a source reference")
        self.stat_norm = self.statistics.square().sum(1)
        self.latent_norm = self.latent.square().sum(1)

    @torch.no_grad()
    def neighbors(self, statistics, latent, mixtures=(0.2, 0.5, 0.8), count=64):
        if any((not 0 < m < 1 for m in mixtures)):
            raise ValueError("Both views must remain active")
        s = torch.as_tensor(statistics, dtype=torch.float32, device=self.device)
        h = torch.as_tensor(latent, dtype=torch.float32, device=self.device)
        ds = (
            s.square().sum(1, keepdim=True)
            + self.stat_norm[None]
            - 2 * s @ self.statistics.T
        ).clamp_min(0)
        dh = (
            h.square().sum(1, keepdim=True)
            + self.latent_norm[None]
            - 2 * h @ self.latent.T
        ).clamp_min(0)
        result = []
        for mixture in mixtures:
            d, ix = torch.topk(
                mixture * ds + (1 - mixture) * dh,
                min(count, len(self.labels)),
                dim=1,
                largest=False,
                sorted=True,
            )
            result.append((d.cpu().numpy(), ix.cpu().numpy().astype(np.int32)))
        return result


@torch.no_grad()
def posterior(
    distances,
    neighbors,
    source_labels,
    source_counts,
    classes,
    count,
    temperature,
    prior_power,
    device="cuda",
):
    """Kernel label distribution with a fixed Dirichlet mass and source prior.

    Input labels are those of the stored SOURCE memory only. No query labels,
    query identities, target counts, or previous-query state are accepted.
    """
    d = torch.as_tensor(distances, dtype=torch.float64, device=device)[:, :count]
    ix = torch.as_tensor(neighbors, dtype=torch.long, device=device)[:, :count]
    source_labels = torch.as_tensor(source_labels, dtype=torch.long, device=device)
    source_counts = torch.as_tensor(source_counts, dtype=torch.float64, device=device)
    if temperature <= 0 or prior_power < 0 or count < 1 or (len(d) != len(ix)):
        raise ValueError("Invalid neighborhood posterior settings")
    scale = d[:, -1:].clamp_min(1e-08) * temperature
    weights = torch.exp(-(d - d[:, :1]) / scale)
    mass = torch.full(
        (len(d), classes), 0.1 / classes, dtype=torch.float64, device=device
    )
    mass.scatter_add_(1, source_labels[ix], weights)
    mass = mass / (source_counts / source_counts.sum()).pow(prior_power)[None]
    return mass / mass.sum(1, keepdim=True)


def residual(parent, local):
    """Bound every pre-centering log probability ratio by eight."""
    p, q = (np.asarray(parent, dtype=np.float64), np.asarray(local, dtype=np.float64))
    if p.shape != q.shape or np.any(q <= 0) or (not np.isfinite(q).all()):
        raise ValueError("Local probabilities must be positive and aligned")
    return np.clip(np.log(q) - np.log(np.clip(p, 1e-300, 1)), -8.0, 8.0)
