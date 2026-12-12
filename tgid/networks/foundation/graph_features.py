from torch_geometric.utils._degree import degree
from torch_geometric.utils.undirected import to_undirected
from torch_scatter.scatter import scatter_add
import torch
import torch.nn.functional as F
import torch.autograd as autograd


def get_act(act_type):
    act_type = act_type.lower()
    if act_type == "identity":
        return torch.nn.Identity()
    if act_type == "relu":
        return torch.nn.ReLU(inplace=True)
    elif act_type == "elu":
        return torch.nn.ELU(inplace=True)
    elif act_type == "tanh":
        return torch.nn.Tanh()
    elif act_type == "sigmoid":
        return torch.nn.LogSigmoid()
    else:
        raise NotImplementedError


def cal_norm(edge_index, num_nodes=None, self_loop=False, cut=False, symmetric=False):
    if num_nodes is None:
        num_nodes = edge_index.max() + 1
    D = degree(edge_index[0], num_nodes)
    if symmetric:
        D = D + degree(edge_index[1], num_nodes)
    if self_loop:
        D = D + 1
    if cut:
        D = torch.sqrt(1 / D)
        D[D == float("inf")] = 0.0
        edge_index = to_undirected(edge_index, num_nodes=num_nodes)
        row, col = edge_index
        mask = row < col
        edge_index = edge_index[:, mask]
    else:
        D = torch.sqrt(1 / 2 / D)
        D[D == float("inf")] = 0.0
    if D.dim() == 1:
        D = D.unsqueeze(-1)
    return (D, edge_index)


@torch.enable_grad()
def regularize(z, x, reg_type, edge_index=None, norm_factor=None):
    z_reg = norm_factor * z
    if reg_type == "Lap":
        row, col = edge_index
        loss = scatter_add(
            ((z_reg.index_select(0, row) - z_reg.index_select(0, col)) ** 2).sum(-1),
            col,
            dim=0,
            dim_size=z.size(0),
        )
        return loss.mean()
    elif reg_type == "Dec":
        zzt = torch.mm(z_reg.t(), z_reg)
        Dig = 1.0 / torch.sqrt(1e-08 + torch.diag(zzt, 0))
        z_new = torch.mm(z_reg, torch.diag(Dig))
        zzt = torch.mm(z_new.t(), z_new)
        zzt = zzt - torch.diag(torch.diag(zzt, 0))
        zzt = F.hardshrink(zzt, lambd=0.5)
        square_loss = F.mse_loss(zzt, torch.zeros_like(zzt))
        return square_loss
    else:
        raise NotImplementedError


class Append_func(torch.nn.Module):

    def __init__(self, coeff, reg_type):
        super().__init__()
        self.coeff = coeff
        self.reg_type = reg_type

    def forward(self, z, x, edge_index, norm_factor):
        if self.reg_type == "" or self.coeff == 0.0:
            return z
        else:
            z = z if z.requires_grad else z.clone().detach().requires_grad_()
            reg_loss = regularize(z, x, self.reg_type, edge_index, norm_factor)
            grad = autograd.grad(reg_loss, z, create_graph=True)[0]
            z = z - self.coeff * grad
            return z
