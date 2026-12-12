from torch_scatter.scatter import scatter_add
from tgid.networks.foundation.normalization import VariationalHidDropout
from tgid.networks.foundation.graph_features import get_act
import os
import torch
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def deterministic_scatter_sum(values, index, dim_size):
    """Stable CUDA segment sum used by the formal deterministic protocol.

    ``torch_scatter.scatter_add`` relies on CUDA atomics, whose accumulation
    order can change when other jobs share the device.  Sorting by index and
    reducing contiguous segments fixes the summation order.  Assignment is
    collision-free because ``unique`` contains each destination once.
    """
    if index.numel() == 0:
        return (
            values.new_zeros((int(dim_size),) + tuple(values.shape[1:]))
            + values.sum() * 0
        )
    order = torch.argsort(index, stable=True)
    sorted_index = index.index_select(0, order)
    sorted_values = values.index_select(0, order)
    unique, counts = torch.unique_consecutive(sorted_index, return_counts=True)
    reduced = torch.segment_reduce(sorted_values, reduce="sum", lengths=counts)
    output = values.new_zeros((int(dim_size),) + tuple(values.shape[1:]))
    output.index_copy_(0, unique, reduced)
    return output


def protocol_scatter_sum(values, index, dim_size):
    if os.environ.get("TGID_MSR_DETERMINISTIC_SCATTER") == "1":
        return deterministic_scatter_sum(values, index, dim_size)
    return scatter_add(values, index, dim=0, dim_size=dim_size)


class Implicit_Func(torch.nn.Module):

    def __init__(
        self,
        hidden_channel,
        middle_channel,
        alpha,
        norm,
        dropout,
        act,
        double_linear,
        rescale,
    ):
        super().__init__()
        self.alpha = alpha
        self.W = torch.nn.Linear(hidden_channel, hidden_channel, bias=False)
        self.double_linear = double_linear
        if self.double_linear:
            self.U = torch.nn.Linear(hidden_channel, middle_channel)
        from tgid.networks.foundation.normalization import LayerNorm

        if norm != "LayerNorm":
            raise ValueError(f"Unsupported graph normalization {norm}")
        self.norm = LayerNorm(middle_channel)
        self.rescale = rescale
        self.act = get_act(act)
        self.drop = VariationalHidDropout(dropout)

    def _reset(self, z):
        self.drop.reset_mask(z)

    def forward(self, z, x, edge_index, norm_factor, batch):
        num_nodes = x.size(0)
        row, col = edge_index
        if self.rescale:
            degree = 1.0 / norm_factor
            degree[degree == float("inf")] = 0.0
        else:
            degree = 1.0
        degree = degree.to(device)
        if self.double_linear:
            WzUx = self.W(z) + degree * self.U(x)
        else:
            WzUx = self.W(z + degree * x)
        WzUx = norm_factor * WzUx
        WzUx = WzUx.index_select(0, row) - WzUx.index_select(0, col)
        if batch is not None:
            WzUx = self.norm(self.act(WzUx), batch.index_select(0, row))
        else:
            WzUx = self.norm(self.act(WzUx))
        new_z = protocol_scatter_sum(WzUx * norm_factor[row], row, num_nodes)
        new_z -= protocol_scatter_sum(WzUx * norm_factor[col], col, num_nodes)
        new_z = -F.linear(new_z, self.W.weight.t())
        z = self.alpha * self.drop(new_z) + (1 - self.alpha) * z
        return z


class Implicit_Module(torch.nn.Module):

    def __init__(
        self,
        hidden_channel,
        middle_channels,
        alpha,
        norm,
        dropout,
        act,
        double_linear,
        rescale,
    ):
        super().__init__()
        Fs = [
            Implicit_Func(
                hidden_channel,
                middle_channel,
                alpha,
                norm,
                dropout,
                act,
                double_linear,
                rescale,
            )
            for middle_channel in middle_channels
        ]
        self.Fs = torch.nn.ModuleList(Fs)

    def _reset(self, z):
        for func in self.Fs:
            func._reset(z)

    def forward(self, z, x, edge_index, norm_factor, batch):
        for func in self.Fs:
            z = func(z, x, edge_index, norm_factor, batch)
        return z
