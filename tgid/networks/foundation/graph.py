from torch import Tensor
import torch
from tgid.networks.foundation.graph_layers import MGD
from tgid.networks.foundation.encoder import TrafficEncoder
from torch_geometric.nn.models.tgn import IdentityMessage
from torch_geometric.nn.models.tgn import TGNMemory
from tgid.networks.foundation.graph_scatter import prepared_topology
from tgid.networks.foundation.graph_features import cal_norm
from tgid.networks.foundation.flow_memory import reset as reset_message_store
import torch.nn as nn


class DeterministicLastAggregator(torch.nn.Module):

    def forward(self, msg: Tensor, index: Tensor, t: Tensor, dim_size: int):
        output = msg.new_zeros((dim_size, msg.size(-1)))
        if msg.size(0) == 0:
            return output
        order = torch.argsort(t, stable=True)
        order = order.index_select(
            0, torch.argsort(index.index_select(0, order), stable=True)
        )
        grouped_index = index.index_select(0, order)
        unique, counts = torch.unique_consecutive(grouped_index, return_counts=True)
        ends = counts.cumsum(0) - 1
        selected = order.index_select(0, ends)
        output.index_copy_(0, unique, msg.index_select(0, selected))
        return output


class ObservedFlowMemory(TGNMemory):
    """PyG TGN message/aggregation/GRU equations with explicit state commits."""

    def _reset_message_store(self):
        reset_message_store(self)

    def train(self, mode=True):
        return nn.Module.train(self, mode)

    def observed(self, src, dst, timestamp, message, use_history=True):
        nodes, inverse = torch.unique(
            torch.cat((src, dst)), sorted=True, return_inverse=True
        )
        si, di = inverse.chunk(2)
        previous = (
            self.memory[nodes]
            if use_history
            else message.new_zeros((len(nodes), self.memory_dim))
        )
        previous = previous.detach()
        old_time = (
            self.last_update[nodes]
            if use_history
            else timestamp.new_full((len(nodes),), -1)
        )
        ds = torch.where(old_time[si] >= 0, timestamp - old_time[si], 0)
        dd = torch.where(old_time[di] >= 0, timestamp - old_time[di], 0)
        ms = self.msg_s_module(
            previous[si], previous[di], message, self.time_enc(ds.to(message.dtype))
        )
        md = self.msg_d_module(
            previous[di], previous[si], message, self.time_enc(dd.to(message.dtype))
        )
        index, times = (torch.cat((si, di)), timestamp.repeat(2))
        aggregated = self.aggr_module(torch.cat((ms, md)), index, times, len(nodes))
        updated = self.gru(aggregated, previous)
        last = self.aggr_module(times[:, None], index, times, len(nodes)).flatten()
        return (nodes, si, di, updated, last)


class FoundationGraphDetector(nn.Module):
    architecture = "TrafficEncoder_TGN_MGD_supervised_v1"

    def __init__(self, config, *, num_classes=2, device="cuda:0"):
        super().__init__()
        if num_classes < 2:
            raise ValueError("At least two classes are required")
        self.num_classes = int(num_classes)
        self.graph_normalization = config.get("graph_normalization", "src_out_degree")
        self.encoder = TrafficEncoder(
            config["statistics_dim"],
            config["netfound_dim"],
            64,
            config.get("encoder_hid", 128),
            config.get("encoder_dropout", 0.1),
            config.get("netfound_lora_rank", 0),
        )
        self.memory = ObservedFlowMemory(
            config["num_nodes"],
            64,
            64,
            64,
            IdentityMessage(64, 64, 64),
            DeterministicLastAggregator(),
        )
        self.mgd = MGD(
            in_channels=64,
            out_channels=64,
            num_layers=1,
            alpha=0.02,
            hidden_channels=64,
            drop_input=True,
            dropout_imp=0.5,
            dropout_exp=0.0,
            iter_nums=[36, 4],
            linear=True,
            double_linear=True,
            act_imp="tanh",
            act_exp="elu",
            rescale=True,
            residual=True,
            norm="LayerNorm",
            final_reduce=None,
        )
        self.classifier = nn.Linear(128, self.num_classes)
        self._pending = None
        self.to(device)
        self.reset_state()

    @torch.no_grad()
    def reset_state(self):
        self.memory.reset_state()
        self.memory.last_update.fill_(-1)
        self._pending = None

    @torch.no_grad()
    def source_state(self):
        """Snapshot train-pool context before any validation/test observation."""
        if self._pending is not None:
            raise RuntimeError(
                "Commit the final training minibatch before saving source state"
            )
        return {
            "memory": self.memory.memory.detach().cpu().clone(),
            "last_update": self.memory.last_update.detach().cpu().clone(),
        }

    @torch.no_grad()
    def inherit_source_state(self, state):
        """Start each held-out pool from the same selected training context."""
        if set(state) != {"memory", "last_update"}:
            raise ValueError("Expected an explicit training-memory snapshot")
        for name, value in state.items():
            target = getattr(self.memory, name)
            if value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f"Incompatible source memory: {name}")
            target.copy_(value)
        self._pending = None

    def _block(self, encoded, src, dst, timestamp, use_history):
        nodes, si, di, temporal, last = self.memory.observed(
            src, dst, timestamp, encoded, use_history
        )
        edges = torch.stack((si, di))
        norm, edges = cal_norm(
            edges,
            num_nodes=len(nodes),
            self_loop=False,
            symmetric=self.graph_normalization == "symmetric_total_degree",
        )
        with prepared_topology(edges, len(nodes)):
            relational = self.mgd(temporal, edges, norm)
        output = self.classifier(torch.cat((relational[si], relational[di]), dim=1))
        pending = (nodes, temporal.detach(), last.detach()) if use_history else ()
        return (output, pending)

    def logits(self, statistics, netfound, src, dst, timestamp, *, use_history=True):
        if self._pending is not None:
            raise RuntimeError(
                "Commit or discard the previous minibatch state before another forward"
            )
        encoded = self.encoder(statistics, netfound)
        if use_history is not None:
            output, self._pending = self._block(
                encoded, src, dst, timestamp, use_history
            )
            return output
        output = encoded.new_empty((len(src), self.num_classes))
        self._pending = ()
        known = timestamp >= 0
        for mask, history in ((known, True), (~known, False)):
            index = torch.nonzero(mask, as_tuple=False).flatten()
            if len(index):
                part, pending = self._block(
                    encoded[index], src[index], dst[index], timestamp[index], history
                )
                output = output.index_copy(0, index, part)
                if history:
                    self._pending = pending
        return output

    @torch.no_grad()
    def commit_state(self):
        if self._pending:
            nodes, memory, last = self._pending
            self.memory.memory.index_copy_(0, nodes, memory)
            self.memory.last_update.index_copy_(0, nodes, last)
        self._pending = None

    def load_parameters(self, state):
        result = self.load_state_dict(state, strict=False)
        if (
            set(result.missing_keys)
            != {"memory.memory", "memory.last_update", "memory._assoc"}
            or result.unexpected_keys
        ):
            raise ValueError(f"Invalid graph checkpoint: {result}")
        self.reset_state()
