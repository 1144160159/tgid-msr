import numpy as np
import torch
from tgid.networks.support.statistics import stratified_support_folds as balanced_folds
from tgid.networks.transfer.spectral_student import margins


@torch.no_grad()
def extract(host, task, parent, teacher_scores, stat):
    attr = task.attributes()
    encoder = host.base.foundation.graph.encoder
    captured = []
    hook = encoder.net[3].linear.register_forward_pre_hook(
        lambda _, args: captured.append(args[0])
    )
    try:
        z = encoder(
            *(torch.as_tensor(attr[k], device=host.base.device) for k in ("x", "e"))
        )
    finally:
        hook.remove()
    (hidden,) = captured
    torch.testing.assert_close(encoder.net[4](encoder.net[3].linear(hidden)), z)
    edges, odds = teacher_scores[:2]
    raw = np.asarray(attr["x"], dtype=np.float64)

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float32).cpu()

    return dict(
        hidden=hidden.cpu(),
        raw=tensor(np.sign(raw) * np.log1p(np.abs(raw))),
        labels=torch.as_tensor(task.support_labels),
        ids=np.r_[task.support_row_ids, task.query_row_ids],
        edges=torch.as_tensor(edges),
        odds=tensor(odds),
        net_wins=tensor(stat[0] - stat[1]),
        teacher_scores=teacher_scores,
        anchor=tensor(parent),
    )


@torch.no_grad()
def make_episode(host, record, reference):
    device = host.base.device
    rec = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in record.items()
        if key != "teacher_scores"
    }
    sy, edges = (rec["labels"], rec["edges"])
    hidden, raw = (rec["hidden"], rec["raw"])
    code = host.student.norm(host.student.projection(hidden))
    folds = list(balanced_folds(sy.cpu().numpy(), rec["ids"][: len(sy)]))
    contexts = []
    graph = host.student.spectral
    was_training = graph.training
    graph.train()
    try:
        for tr, qu in [*folds, (np.arange(len(sy)), np.arange(len(sy), len(raw)))]:
            tr = torch.as_tensor(tr, device=device)
            qu = torch.as_tensor(qu, device=device)
            ix = torch.cat((tr, qu))
            output = graph(raw[ix], code[ix], sy[tr])
            transition = output.transition.clamp_min(1e-30).log()
            transition.fill_diagonal_(-torch.inf)
            contexts.append((tr, qu, transition, output.affinity_logits.detach()))
    finally:
        graph.train(was_training)

    def mixed_odds(name):
        p = torch.as_tensor(reference[name], device=device, dtype=code.dtype)
        return margins(p.clamp_min(1e-12).log(), edges)

    return dict(
        contexts=contexts,
        hidden=hidden,
        labels=sy,
        edges=edges,
        anchor=rec["anchor"],
        wins=rec["net_wins"],
        teacher=rec["odds"],
        stat=mixed_odds("query"),
        stat_held=mixed_odds("support_cv"),
        ids=torch.as_tensor(rec["ids"], device=device),
    )
