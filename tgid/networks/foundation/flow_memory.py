import torch
from contextlib import nullcontext
import numpy as np


class EmptyMessageStore(dict):

    def __init__(self, number, empty):
        super().__init__()
        self.number = number
        self.empty = empty


def reset(memory):
    index = memory.memory.new_empty((0,), device=memory.device, dtype=torch.long)
    raw = memory.memory.new_empty((0, memory.raw_msg_dim), device=memory.device)
    empty = (index, index, index, raw)
    memory.msg_s_store = EmptyMessageStore(memory.num_nodes, empty)
    memory.msg_d_store = EmptyMessageStore(memory.num_nodes, empty)


class NativeFeatureCapture:

    def __init__(self, model):
        self.model = model
        self.handles = []
        self.reset()

    def reset(self):
        self.encoded = None
        self.heads = []

    def __enter__(self):

        def encoder(_module, _inputs, output):
            if self.encoded is not None:
                raise RuntimeError("Expected one encoder call per native minibatch")
            self.encoded = output

        def classifier(_module, inputs):
            self.heads.append(inputs[0])

        self.handles = [
            self.model.encoder.register_forward_hook(encoder),
            self.model.classifier.register_forward_pre_hook(classifier),
        ]
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def features(self, timestamp):
        if self.encoded is None or len(self.encoded) != len(timestamp):
            raise RuntimeError("Missing or partial full-batch encoder output")
        known = timestamp >= 0
        positions = [
            torch.nonzero(mask, as_tuple=False).flatten() for mask in (known, ~known)
        ]
        positions = [ix for ix in positions if len(ix)]
        if len(positions) != len(self.heads):
            raise RuntimeError("Classifier calls differ from native time partitions")
        endpoint = self.encoded.new_empty(
            (len(timestamp), self.model.classifier.in_features)
        )
        for ix, head in zip(positions, self.heads):
            if head.shape != (len(ix), endpoint.shape[1]):
                raise RuntimeError(
                    "Classifier feature rows differ from their time partition"
                )
            endpoint.index_copy_(0, ix, head)
        return torch.cat((endpoint, self.encoded), 1)


@torch.no_grad()
def collect_native(model, values, positions, state, *, features=False, batch_size=512):
    """Original ordered forward and memory lifecycle, with complete feature rows."""
    model.eval()
    if state is None:
        model.reset_state()
    else:
        model.inherit_source_state(state)
    n = len(positions)
    logits = np.empty((n, model.num_classes), np.float32)
    feat = np.empty((n, 192), np.float32) if features else None
    manager = NativeFeatureCapture(model) if features else nullcontext()
    with manager as capture:
        for start in range(0, n, batch_size):
            ix = torch.as_tensor(
                positions[start : start + batch_size], device=values["x"].device
            )
            if capture is not None:
                capture.reset()
            batch = {k: values[k][ix] for k in ("x", "e", "src", "dst", "timestamp")}
            output = model.logits(
                *(batch[k] for k in ("x", "e", "src", "dst", "timestamp")),
                use_history=None
            )
            model.commit_state()
            logits[start : start + len(ix)] = output.cpu().numpy()
            if features:
                feat[start : start + len(ix)] = (
                    capture.features(batch["timestamp"]).cpu().numpy()
                )
    return (feat, logits)
