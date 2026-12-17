from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from singleviper import area, viper, Regulon, prune_regulon, annotate
from singleviper.regulon import fit_tfmode

FIXTURES = Path(__file__).with_name("fixtures")


def fixture(name):
    return pd.read_csv(FIXTURES / f"{name}.tsv", sep="\t", index_col=0)


def network():
    edges = pd.read_csv(FIXTURES / "regulons.tsv", sep="\t")
    return {name: Regulon(tuple(group.target), group.tfmode.to_numpy(), group.likelihood.to_numpy())
            for name, group in edges.groupby("regulator", sort=False)}


class RParityTests(unittest.TestCase):
    def setUp(self):
        self.expression = fixture("expression")
        self.network = network()

    def assert_frame(self, actual, expected, tolerance=1e-11):
        self.assertEqual(list(actual.index), list(expected.index))
        self.assertEqual(list(actual.columns), list(expected.columns))
        np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)

    def test_area_matrix_and_loop_match_R(self):
        for method in ("matrix", "loop"):
            for batch_size in (1, 4, 256):
                with self.subTest(method=method, batch_size=batch_size):
                    result = area(self.expression, self.network, minsize=5, method=method, batch_size=batch_size)
                    self.assert_frame(result.es, fixture(f"area_{method}_es"))
                    self.assert_frame(result.nes, fixture(f"area_{method}_nes"))

    def test_viper_filtering_and_adaptive_size_match_R(self):
        for expected, options in (("viper_filtered", {}), ("viper_unfiltered", {"eset_filter": False}),
                                  ("viper_scale", {"method": "scale"}),
                                  ("viper_adaptive", {"adaptive_size": True, "minsize": 10})):
            with self.subTest(expected=expected):
                self.assert_frame(viper(self.expression, self.network, **{"minsize": 5, **options}), fixture(expected))

    def test_meta_and_pool_match_R(self):
        second = {name: Regulon(reg.targets, -reg.tfmode if name == "G1" else reg.tfmode,
                                reg.likelihood[::-1] if name == "G2" else reg.likelihood)
                  for name, reg in self.network.items() if name in {"G1", "G2"}}
        # Python intentionally returns zero for R's undefined all-zero integration.
        self.assert_frame(viper(self.expression, [self.network, second], minsize=5), fixture("viper_meta").fillna(0))
        pooled = viper(self.expression, [self.network, second], minsize=5, combine="pool")
        expected = fixture("viper_pool")
        np.testing.assert_allclose(pooled.to_numpy(), expected.to_numpy(), rtol=1e-11, atol=1e-11)
        self.assertTrue(pooled.index.is_unique)

    def test_adaptive_pruning_matches_R(self):
        pruned = prune_regulon(self.network, cutoff=8, adaptive=True, eliminate=True)
        self.assert_frame(viper(self.expression, pruned, minsize=3), fixture("viper_pruned"))
        fixed = prune_regulon(self.network, cutoff=30, adaptive=False, eliminate=True)
        self.assertEqual(set(fixed), {"G1", "G2"})

    def test_correlations_match_R_and_align_named_labels(self):
        labels = pd.Series(["A", "B", "C", "D", "E"], index=self.expression.columns[:5])
        for metric in ("pearson", "spearman"):
            result = annotate(self.expression.iloc[:, 5:10], self.expression.iloc[:, :5], labels.iloc[::-1], metric=metric)
            expected = fixture(metric).T
            self.assert_frame(result.scores, expected)
            np.testing.assert_array_equal(result.labels, labels.to_numpy()[expected.to_numpy().argmax(axis=1)])

    def test_tfmode_constrained_mixture_matches_R(self):
        correlations = pd.read_csv(FIXTURES / "tfmode_correlations.tsv", sep="\t").correlation.to_numpy()
        expected = pd.read_csv(FIXTURES / "tfmode_fit.tsv", sep="\t")
        result = fit_tfmode(correlations)
        np.testing.assert_allclose(result.mu, expected.mu, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(result.sigma, expected.sigma, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(result.weights, expected.weight, rtol=1e-7, atol=1e-8)

    def test_no_regulons_pass_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "No regulons"):
            viper(self.expression, self.network, minsize=100)


if __name__ == "__main__":
    unittest.main()
