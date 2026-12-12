"""Read a query class distribution from positional, class-score and three-view relations."""

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import block_diag, csr_matrix
from scipy.special import softmax


def normalize_rows(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def position_overlap(rows, slots):
    """Average a piecewise-constant positional signal over the episode's row intervals."""
    cuts = np.union1d(np.arange(rows + 1) * slots, np.arange(slots + 1) * rows)
    left = cuts[:-1]
    return csr_matrix(
        (np.diff(cuts) / slots, (left // slots, left // rows)), shape=(rows, slots)
    )


def unit_frobenius(matrix):
    return matrix / max(np.linalg.norm(matrix), 1e-12)


class MultiRelationReadout:
    def __init__(self, weights):
        self.support, self.position, self.view, dimension, self.power = weights
        self.dimension = int(dimension)

    def forward(self, position_matrix, support_labels, support_cv, fine, views, *, return_embedding=False):
        labels = np.asarray(support_labels)
        known = np.eye(fine.shape[1])[labels]
        boundary = self.support * known + (1 - self.support) * support_cv
        codes = np.concatenate(
            [normalize_rows(views[:, :, i]) for i in range(3)], axis=1
        )
        return self.class_scores(position_matrix, labels, fine, boundary, codes, return_embedding=return_embedding)

    def class_scores(self, position_matrix, labels, fine, boundary, codes, *, return_embedding=False):
        """Embed all flows together and average their positive affinities by support class."""
        support_size = len(labels)
        query_size, classes = fine.shape
        slots = len(position_matrix)
        support_slots = slots // 4
        lift = block_diag(
            (
                position_overlap(support_size, support_slots),
                position_overlap(query_size, slots - support_slots),
            ),
            format="csr",
        ).toarray()
        class_features = np.vstack((boundary, fine))
        class_features = normalize_rows(
            class_features - class_features.mean(axis=1, keepdims=True)
        )
        views = normalize_rows(codes)

        # Factor the three relations in a common orthonormal basis before diagonalization.
        basis, factors = np.linalg.qr(
            np.column_stack((lift, class_features, views)), mode="reduced"
        )
        position, class_features, views = np.split(
            factors, [slots, slots + classes], axis=1
        )
        symmetric = (position_matrix.astype(np.float64) + position_matrix.T) * 0.5
        position_relation = unit_frobenius(position @ symmetric @ position.T)
        class_relation = unit_frobenius(class_features @ class_features.T)
        view_relation = unit_frobenius(views @ views.T)
        content = (1 - self.view) * class_relation + self.view * view_relation
        combined = self.position * position_relation + (1 - self.position) * content

        eigenvalues, eigenvectors = eigh(combined, check_finite=False, driver="evd")
        rank = min(4 * classes + 1, len(basis) - 1, len(eigenvalues))
        order = np.argsort(-abs(eigenvalues))[:rank]
        spectrum = (basis @ eigenvectors[:, order]) * np.sqrt(abs(eigenvalues[order]))
        effective_rank = (
            self.dimension * classes + 1 if self.dimension <= 4 else self.dimension
        )
        embedding = normalize_rows(
            spectrum[:, : min(effective_rank, spectrum.shape[1], len(basis) - 1)]
        )
        affinity = np.maximum(
            embedding[support_size:] @ embedding[:support_size].T, 0.0
        )
        class_members = np.eye(classes)[labels] / np.bincount(labels, minlength=classes)
        scores = (
            np.power(affinity[None], np.asarray([self.power])[:, None, None])
            @ class_members
        )
        scores -= scores.min(axis=2, keepdims=True)
        probabilities = softmax(
            scores / np.maximum(scores.max(axis=2, keepdims=True), 1e-12), axis=2
        )[0]
        return (probabilities, embedding) if return_embedding else probabilities
