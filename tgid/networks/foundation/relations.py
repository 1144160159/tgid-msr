import numpy as np
import torch
import torch.nn as nn

RELATIONS = (
    "source_host",
    "destination_host",
    "host_pair",
    "service",
    "source_service",
    "destination_service",
)


def canonical(values):
    values = np.asarray(values, dtype=np.float64)
    valid = (
        np.isfinite(values)
        & (values >= 0)
        & (values <= 2**31 - 2)
        & (values == np.floor(values))
    )
    result = np.full(len(values), -1, dtype=np.int64)
    result[valid] = values[valid].astype(np.int64)
    return result


def relation_keys(src, dst, protocol, destination_port):
    src, dst = (canonical(src), canonical(dst))
    proto, port = (canonical(protocol), canonical(destination_port))
    service = np.column_stack((proto, port))
    keys = (
        src[:, None],
        dst[:, None],
        np.column_stack((np.minimum(src, dst), np.maximum(src, dst))),
        service,
        np.column_stack((src, service)),
        np.column_stack((dst, service)),
    )
    available = (
        src >= 0,
        dst >= 0,
        (src >= 0) & (dst >= 0),
        (proto >= 0) | (port >= 0),
        ((proto >= 0) | (port >= 0)) & (src >= 0),
        ((proto >= 0) | (port >= 0)) & (dst >= 0),
    )
    return (keys, available)


def structured(keys):
    keys = np.ascontiguousarray(keys, dtype=np.int64)
    return keys.view(
        np.dtype([(f"field{i}", np.int64) for i in range(keys.shape[1])])
    ).reshape(-1)


class SourceRelationBank:

    def __init__(self, means, counts, device):
        self.means = [torch.as_tensor(a, device=device) for a in means]
        self.counts = [torch.as_tensor(a, device=device) for a in counts]

    def gather(self, features, indices, exclude_self=False):
        tokens = []
        sizes = []
        masks = []
        for relation, (mean, count) in enumerate(zip(self.means, self.counts)):
            index = indices[:, relation]
            valid = index >= 0
            safe = index.clamp_min(0)
            n = count[safe] * valid
            value = mean[safe]
            if exclude_self:
                numerator = value * n[:, None] - features * valid[:, None]
                n = n - valid.to(n.dtype)
                value = numerator / n.clamp_min(1)[:, None]
            valid = valid & (n > 0)
            tokens.append(value * valid[:, None])
            sizes.append(n)
            masks.append(valid)
        return (torch.stack(tokens, 1), torch.stack(sizes, 1), torch.stack(masks, 1))


class RelationKnowledgeExpert(nn.Module):

    def __init__(
        self, statistics_dim, embedding_dim, classes, hidden=128, heads=4, dropout=0.15
    ):
        super().__init__()
        self.statistics_dim = statistics_dim
        total = statistics_dim + embedding_dim
        self.statistics = nn.Sequential(
            nn.Linear(statistics_dim, hidden), nn.GELU(), nn.LayerNorm(hidden)
        )
        self.payload = nn.Sequential(
            nn.Linear(embedding_dim, hidden), nn.GELU(), nn.LayerNorm(hidden)
        )
        self.focal = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
        )
        self.context = nn.Linear(total, hidden)
        self.contrast = nn.Linear(total, hidden, bias=False)
        self.relation_type = nn.Embedding(len(RELATIONS), hidden)
        self.degree = nn.Linear(1, hidden)
        self.context_norm = nn.LayerNorm(hidden)
        self.global_tokens = nn.Parameter(torch.randn(8, hidden) * 0.02)
        self.attention = nn.ModuleList(
            [
                nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
                for _ in range(2)
            ]
        )
        self.norm = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(2)])
        self.ffn = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden, 2 * hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(2 * hidden, hidden),
                )
                for _ in range(2)
            ]
        )
        self.gate = nn.Parameter(torch.zeros(2))
        self.head = nn.Linear(hidden, classes)

    def forward(self, features, neighbours, counts, valid):
        focal = self.focal(
            torch.cat(
                (
                    self.statistics(features[:, : self.statistics_dim]),
                    self.payload(features[:, self.statistics_dim :]),
                ),
                1,
            )
        )
        types = self.relation_type.weight[None, :, :]
        tokens = self.context_norm(
            self.context(neighbours)
            + self.contrast(neighbours - features[:, None, :])
            + types
            + self.degree(torch.log1p(counts)[:, :, None] / 10.0)
        )
        globals = self.global_tokens[None, :, :].expand(len(features), -1, -1)
        context = torch.cat((tokens, globals), 1)
        mask = torch.cat(
            (
                ~valid,
                torch.zeros(
                    (len(features), len(self.global_tokens)),
                    dtype=torch.bool,
                    device=features.device,
                ),
            ),
            1,
        )
        current = focal
        for i, (attention, norm, ffn) in enumerate(
            zip(self.attention, self.norm, self.ffn)
        ):
            message, _ = attention(
                current[:, None, :],
                context,
                context,
                key_padding_mask=mask,
                need_weights=False,
            )
            strength = 0.05 + 0.9 * torch.sigmoid(self.gate[i])
            current = norm(current + strength * message[:, 0, :])
            current = current + 0.25 * ffn(current)
        return self.head(current)
