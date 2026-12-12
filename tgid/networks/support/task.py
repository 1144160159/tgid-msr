from dataclasses import dataclass
from tgid.networks.foundation.checkpoints import INPUTS
import numpy as np


@dataclass(frozen=True)
class SupportTask:
    support: dict
    query: dict
    support_labels: np.ndarray
    support_row_ids: np.ndarray
    query_row_ids: np.ndarray

    def validate(self, way=None):
        sy = np.asarray(self.support_labels)
        if sy.dtype.kind not in "iu" or sy.ndim != 1 or (not len(sy)):
            raise ValueError("Integer support labels required")
        classes, count = np.unique(sy, return_counts=True)
        k = len(classes)
        if (
            k < 2
            or not np.array_equal(classes, np.arange(k))
            or (not np.all(count == 5))
        ):
            raise ValueError("Five support observations per task-local class required")
        if way is not None and k != way:
            raise ValueError("Task class-space mismatch")
        ns, nq = (len(sy), len(self.query_row_ids))
        if nq < 1 or len(self.support_row_ids) != ns:
            raise ValueError("Invalid support/query identities")
        ids = np.r_[self.support_row_ids, self.query_row_ids]
        if ids.dtype.kind not in "iu" or len(np.unique(ids)) != ns + nq:
            raise ValueError("Overlapping or repeated task identities")
        for a, n in ((self.support, ns), (self.query, nq)):
            if set(a) != INPUTS or any((len(v) != n for v in a.values())):
                raise ValueError("Only declared observed attributes enter inference")
        return (sy.astype(np.int64), ids.astype(np.int64))

    def attributes(self):
        return {k: np.concatenate((self.support[k], self.query[k])) for k in INPUTS}


class FoundationTransfer:

    def assert_foundation_frozen(self):
        for name in ("graph", "neural", "relation"):
            module = getattr(self.foundation, name)
            if module.training or any((p.requires_grad for p in module.parameters())):
                raise ValueError("Foundation parameters or training mode changed")

FoundationSDSE = FoundationTransfer
