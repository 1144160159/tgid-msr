from contextlib import contextmanager
import importlib
import torch


@contextmanager
def prepared_topology(edges, nodes):
    module = importlib.import_module("tgid.networks.foundation.implicit_layers")
    original = module.protocol_scatter_sum
    cache = {}
    for index in edges:
        order = torch.argsort(index, stable=True)
        unique, counts = torch.unique_consecutive(index[order], return_counts=True)
        cache[index.data_ptr()] = (order, unique, counts)

    def reduce(values, index, dim_size):
        item = cache.get(index.data_ptr())
        if item is None or int(dim_size) != nodes:
            return original(values, index, dim_size)
        order, unique, counts = item
        if not len(order):
            return (
                values.new_zeros((int(dim_size),) + tuple(values.shape[1:]))
                + values.sum() * 0
            )
        reduced = torch.segment_reduce(
            values.index_select(0, order), reduce="sum", lengths=counts
        )
        result = values.new_zeros((int(dim_size),) + tuple(values.shape[1:]))
        result.index_copy_(0, unique, reduced)
        return result

    module.protocol_scatter_sum = reduce
    try:
        yield
    finally:
        module.protocol_scatter_sum = original
