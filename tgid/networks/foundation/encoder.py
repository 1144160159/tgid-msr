import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureLinear(nn.Module):

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x)


class TrafficEncoder(nn.Module):

    def __init__(
        self,
        stats_dim,
        netfound_dim=768,
        out_dim=64,
        hid=128,
        dropout=0.1,
        netfound_lora_rank=0,
    ):
        super().__init__()
        self.stats_dim = stats_dim
        self.netfound_dim = netfound_dim
        self.netfound_lora_rank = int(netfound_lora_rank)
        self.register_buffer("statistics_feature_indices", torch.arange(stats_dim))
        self.net = nn.Sequential(
            FeatureLinear(stats_dim + netfound_dim, hid),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            FeatureLinear(hid, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.stats_norm = nn.LayerNorm(stats_dim)
        self.netfound_norm = nn.LayerNorm(netfound_dim)
        if self.netfound_lora_rank > 0:
            self.netfound_lora_A = nn.Linear(
                netfound_dim, self.netfound_lora_rank, bias=False
            )
            self.netfound_lora_B = nn.Linear(
                self.netfound_lora_rank, netfound_dim, bias=False
            )
            nn.init.kaiming_uniform_(self.netfound_lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.netfound_lora_B.weight)

    def forward(self, msg_raw, netfound_emb, normalize=False):
        if (
            msg_raw.shape[-1] != self.stats_dim
            or netfound_emb.shape[-1] != self.netfound_dim
        ):
            raise ValueError(
                "The registered statistics/netFound dimensions must be preserved"
            )
        stats = self.stats_norm(msg_raw.float())
        netfound = self.netfound_norm(netfound_emb.float())
        if self.netfound_lora_rank > 0:
            netfound = netfound + self.netfound_lora_B(self.netfound_lora_A(netfound))
        total_width = self.stats_dim + self.netfound_dim
        stats = stats * math.sqrt(total_width / (2.0 * self.stats_dim))
        netfound = netfound * math.sqrt(total_width / (2.0 * self.netfound_dim))
        z = self.net(torch.cat([stats, netfound], dim=-1))
        return F.normalize(z, dim=-1) if normalize else z
