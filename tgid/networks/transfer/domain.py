import numpy as np
from tgid.networks.transfer.spectral_student import margins
from tgid.networks.transfer.spectral_student import update
import torch


def covariance(cov):
    d = cov.shape[-1]
    scale = np.trace(cov, axis1=-2, axis2=-1) / d
    return 0.8 * cov + (0.2 * scale + 0.025)[..., None, None] * np.eye(d)


@torch.no_grad()
def observations(detector, e, held_tree):
    net = detector.private
    code = net.norm(net.projection(e["hidden"]))
    sy, edges = (e["labels"], e["edges"])
    held = torch.empty_like(e["stat_held"])
    for context in e["contexts"][:-1]:
        score, _, _ = net.metric.diffuse(code, sy, context)
        held[context[1]] = margins(score, edges)
    score, _, _ = net.metric.diffuse(code, sy, e["contexts"][-1])
    query = margins(score, edges)

    def stack(*x):
        return np.tanh(
            np.stack(
                [t.detach().cpu().numpy() if torch.is_tensor(t) else t for t in x],
                axis=-1,
            ).astype(np.float64)
            / 2
        )

    return dict(
        held=stack(held_tree, held, e["stat_held"]),
        views=stack(e["teacher"], query, e["stat"]),
        labels=sy.cpu().numpy(),
        edges=edges.cpu().numpy(),
        wins=e["wins"].cpu().numpy(),
        anchor=e["anchor"].cpu(),
    )


def apply(obs, delta, dose):
    scores = torch.as_tensor(delta, dtype=obs["anchor"].dtype)
    return (
        update(obs["anchor"], scores, torch.as_tensor(obs["edges"]), dose).exp().numpy()
    )


def domain_log_ratio(x, target, mu, cov, n):
    """Regularized one-step logistic fit; center the log ratio under the source distribution."""
    beta = cov[:-1, -1] / cov[-1, -1]

    def residual(rows):
        centered = rows - mu
        return centered[:, :-1] - centered[:, -1:] * beta

    x, target = (residual(x), residual(target))
    cov = cov[:-1, :-1] - np.outer(cov[:-1, -1], beta)
    chol = np.linalg.cholesky(cov)
    t = np.linalg.solve(chol, target.T).T
    q = np.linalg.solve(chol, x.T).T
    feature_dim = t.shape[1]
    shift = t.mean(0)
    h = (1 + 2 / n) * np.eye(feature_dim) + t.T @ t / n
    coefficient = np.linalg.solve(h, 2 * shift)
    magnitude = shift @ shift
    coefficient *= magnitude / (magnitude + feature_dim / n)
    return q @ coefficient - 0.5 * (coefficient @ coefficient)


def critic_signal(bank, e):
    edges = e["edges"]
    ratios = np.empty(e["views"].shape[:2])
    prior = np.full(len(bank["held"]), 1 / len(bank["held"]))
    priors = {}
    for j, (a, b) in enumerate(edges):
        use_teacher = bool(e["wins"][j] > 0)
        dims = [0, 1, 2] if use_teacher else [1, 2]
        if use_teacher not in priors:
            mus = bank["held"][:, :, dims]
            within = bank["held_cov"][:, dims][:, :, dims].mean(0)
            mean = np.einsum("n,ncd->cd", prior, mus)
            around = mus - mean
            cov = covariance(
                within + np.einsum("n,nci,ncj->cij", prior, around, around)
            )
            priors[use_teacher] = (mean, cov)
        mean, cov = priors[use_teacher]
        q = e["views"][:, j, dims]
        h = e["held"][:, j, dims]
        terms = []
        for side, label in enumerate((a, b)):
            sample = h[e["labels"] == label]
            if len(sample) != 5:
                raise ValueError("Five labelled target examples are required")
            terms.append(
                domain_log_ratio(q, sample, mean[side], cov[side], len(sample))
            )
        ratios[:, j] = terms[0] - terms[1]
    return ratios
