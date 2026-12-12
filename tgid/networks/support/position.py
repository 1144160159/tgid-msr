from contextlib import ExitStack
from contextlib import contextmanager
from tgid.networks.support.classifier import ClassPairClassifier as ClassPairClassifier
from tgid.networks.support.classifier import (
    balanced_folds as class_pair_classifier_balanced_folds,
)
from tgid.networks.support.flow_signal import (
    signal_vector as integrated_detector_signal_vector,
)
from scipy.sparse import block_diag
from scipy.sparse import csr_matrix
from unittest.mock import patch
import tgid.networks.support.foundation as family
import tgid.networks.support.source_scores as weights
import numpy as np
import torch


def overlap(rows, cols):
    """Average piecewise constant slot values over intervals of the other partition."""
    cuts = np.union1d(np.arange(rows + 1) * cols, np.arange(cols + 1) * rows)
    left = cuts[:-1]
    return csr_matrix(
        (np.diff(cuts) / cols, (left // cols, left // rows)), shape=(rows, cols)
    )


class Position:

    def __init__(self, weight, affinity, task):
        self.ns = len(task.support_labels)
        self.nq = len(task.query_row_ids)
        src_s = len(weight) // 4
        src_q = len(weight) - src_s
        assert weight.shape == affinity.shape == (src_s + src_q, src_s + src_q)
        self.native = (self.ns, self.nq) == (src_s, src_q)
        self.matrix = weight.copy()
        np.fill_diagonal(self.matrix, 0)
        self.affinity = affinity
        if not self.native:
            lift = block_diag(
                (overlap(self.ns, src_s), overlap(self.nq, src_q)), format="csr"
            )
            pool = block_diag(
                (overlap(src_s, self.ns), overlap(src_q, self.nq)), format="csr"
            )
            self.matrix = np.asarray(
                (pool.T @ (lift @ self.matrix).T).T, dtype=weight.dtype
            )
            np.fill_diagonal(self.matrix, 0)
            self.affinity = np.asarray(
                lift @ (lift @ affinity).T, dtype=affinity.dtype
            ).T
        self.labels = np.asarray(task.support_labels)
        self.slots = (np.arange(self.ns), np.arange(self.ns, self.ns + self.nq))
        self.direct = self.scores(*self.slots, self.labels)

    def scores(self, train, test, labels):
        values = self.affinity[np.ix_(train, test)].T
        c = np.stack(
            [values[:, labels == i].mean(1) for i in range(int(labels.max()) + 1)],
            axis=1,
        )
        span = np.ptp(c, axis=1, keepdims=True)
        return (c - c.min(1, keepdims=True)) / np.where(span > 0, span, 0.1)

    @contextmanager
    def attach(self, component, gain=1.0):
        """Substitute SelfExpr features and scores in both full and held-support calls."""
        indices = [self.slots]
        original = integrated_detector_signal_vector
        assert integrated_detector_signal_vector is original

        def project(class_signal, posterior):
            values = class_signal["boosted_features"].copy()
            values[:, :128] = self.matrix @ values[:, :128]
            return original(dict(class_signal, boosted_features=values), posterior)

        def score(module, s, q, y):
            tr, te = indices[-1]
            assert (len(s), len(q)) == (len(tr), len(te))
            val = self.scores(tr, te, y.detach().cpu().numpy())
            result = torch.as_tensor(val, device=q.device, dtype=q.dtype) * gain
            return (result, torch.zeros_like(result))

        def held(s, y, ids):
            results = s.new_empty((len(y), int(y.max()) + 1))
            for tr, te in class_pair_classifier_balanced_folds(y, ids):
                indices.append(
                    tuple((torch.as_tensor(v).cpu().numpy() for v in (tr, te)))
                )
                try:
                    results[te], _ = component.relation_scores(s[tr], s[te], y[tr])
                finally:
                    indices.pop()
            return results

        with ExitStack() as ctx:
            ctx.enter_context(patch.object(family, "signal_vector", project))
            ctx.enter_context(patch.object(weights, "signal_vector", project))
            ctx.enter_context(
                patch.object(ClassPairClassifier, "relation_scores", score)
            )
            ctx.enter_context(patch.object(component, "support_crossfit", held))
            yield
