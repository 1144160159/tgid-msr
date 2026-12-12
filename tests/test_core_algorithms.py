"""Self-contained verification of TGID-MSR core mathematical modules."""
import ast
import importlib
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class CoreAlgorithmTests(unittest.TestCase):
    def test_all_python_files_parse_cleanly(self):
        for py in sorted(ROOT.rglob("*.py")):
            with self.subTest(file=str(py.relative_to(ROOT))):
                ast.parse(py.read_text(encoding="utf-8"), filename=str(py))

    def test_numpy_core_modules_import(self):
        for mod in [
            "tgid.spectral",
            "tgid.networks.foundation.pair_refinement",
            "tgid.networks.support.statistics",
            "tgid.networks.support.geometry",
            "tgid.networks.transfer.relations",
            "tgid.networks.transfer.reliability",
            "tgid.networks.transfer.initialization",
        ]:
            with self.subTest(module=mod):
                importlib.import_module(mod)

    def test_proposition1_reversal_protection_bound(self):
        """Verify Eq. (4) preserves pair sum and never flips protected wide-margin flows."""
        eta, tau = 0.5, 4.0
        xs = np.linspace(0.05, 12.0, 200)
        for x in xs:
            rho = eta / (1.0 + x / tau)
            d = x
            m = -30.0
            d_prime = d + rho * (m - d)
            s_a, s_b = 1.0, 1.0 + d
            delta = 0.5 * (d_prime - d)
            s_a_p, s_b_p = s_a - delta, s_b + delta
            self.assertAlmostEqual(s_a_p + s_b_p, s_a + s_b, places=10)
            self.assertAlmostEqual(s_b_p - s_a_p, d_prime, places=10)
            if (x * x) / tau + (1.0 - eta) * x >= 30.0 * eta:
                self.assertGreaterEqual(d * d_prime, 0.0)

    def test_hodgerank_closed_form_zero_weighted_mean(self):
        """Verify h* = T @ pi satisfies pi^T h* = 0 for any antisymmetric T."""
        rng = np.random.default_rng(42)
        k = 5
        a = rng.normal(size=(k, k))
        t_mat = a - a.T
        pi = rng.dirichlet(np.ones(k))
        h_star = t_mat @ pi
        self.assertAlmostEqual(float(pi @ h_star), 0.0, places=12)

    def test_position_overlap_and_unit_frobenius(self):
        from tgid.spectral import normalize_rows, position_overlap, unit_frobenius

        rng = np.random.default_rng(7)
        mat = rng.normal(size=(10, 4))
        u = unit_frobenius(mat)
        self.assertAlmostEqual(float(np.linalg.norm(u, "fro")), 1.0, places=6)
        r = normalize_rows(mat)
        np.testing.assert_allclose(np.linalg.norm(r, axis=1), np.ones(10), atol=1e-6)

        b_mat = position_overlap(20, 6)
        self.assertEqual(b_mat.shape, (20, 6))
        np.testing.assert_allclose(np.asarray(b_mat.sum(axis=1)).ravel(), np.ones(20), atol=1e-6)



    def test_runtime_spectral_rank_and_probability_normalization(self):
        """Check the same rank convention and implementation used for inference."""
        from tgid.spectral import MultiRelationReadout
        rng = np.random.default_rng(123)
        k, n_s, n_q = 5, 25, 75
        pos = rng.uniform(size=(16, 16))
        labels = np.repeat(np.arange(k), n_s // k)
        support_cv = np.full((n_s, k), 1.0 / k)
        fine = rng.dirichlet(np.ones(k), size=n_q)
        views = rng.normal(size=(n_s + n_q, k * (k - 1) // 2, 3))
        for multiplier, rank in [(1, 6), (2, 11)]:
            with self.subTest(multiplier=multiplier):
                probs, embedding = MultiRelationReadout((0.95, 0.3, 0.2, multiplier, 3.0)).forward(
                    pos, labels, support_cv, fine, views, return_embedding=True
                )
                probs_direct, emb_direct = MultiRelationReadout((0.95, 0.3, 0.2, rank, 3.0)).forward(
                    pos, labels, support_cv, fine, views, return_embedding=True
                )
                self.assertEqual(embedding.shape[1], rank)
                self.assertEqual(emb_direct.shape[1], rank)
                np.testing.assert_allclose(probs, probs_direct, atol=1e-12)
                np.testing.assert_allclose(embedding, emb_direct, atol=1e-12)
                self.assertEqual(probs.shape, (n_q, k))
                self.assertTrue(np.isfinite(probs).all())
                self.assertTrue((probs >= 0).all())
                np.testing.assert_allclose(probs.sum(1), np.ones(n_q), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
