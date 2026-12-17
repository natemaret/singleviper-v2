"""Scientific integrity checks for the controlled classifier experiments."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from singleviper import ExpressionMatrix
from proposal_classifier_benchmark import (labeled_subset, sample_counts, training_log,
    matrix_hash, feature_hash, FeatureMap, fit_logistic, classification_metrics,
    bootstrap_advantages)


class ProposalClassifierTests(unittest.TestCase):
    def test_nested_balanced_label_subsets(self):
        labels = pd.Series(np.repeat(["A", "B", "C", "D"], 60))
        last = set()
        for size in [5, 10, 20, 40, 60]:
            ix = labeled_subset(labels, size, 3)
            self.assertTrue(last.issubset(set(ix)))
            self.assertEqual(labels.iloc[ix].value_counts().to_dict(), {k: size for k in labels.unique()})
            np.testing.assert_array_equal(ix, labeled_subset(labels, size, 3))
            last = set(ix)

    def test_thinning_is_exact_and_role_specific(self):
        counts = ExpressionMatrix(np.arange(1, 41).reshape(10, 4),
                                   [f"G{i}" for i in range(10)], [f"C{i}" for i in range(4)])
        a = sample_counts(counts, 40, 0, role=0)
        b = sample_counts(counts, 40, 0, role=1)
        np.testing.assert_array_equal(a.dense().sum(axis=0), 40)
        self.assertFalse(np.array_equal(a.dense(), b.dense()))
        self.assertTrue((a.dense() <= counts.dense()).all())

    def test_feature_map_training_anchored_and_cache_verified(self):
        rng = np.random.default_rng(4)
        genes = pd.Index(["TF1", "TF2"] + [f"G{i}" for i in range(78)])
        counts = ExpressionMatrix(rng.poisson(3, (80, 40)), genes, [f"T{i}" for i in range(40)])
        _, selected = training_log(counts)
        record = {"reference_hash": matrix_hash(counts), "feature_hash": feature_hash(selected)}
        edges = pd.DataFrame({"regulator": ["TF1"]*30+["TF2"]*30,
                              "target": [f"G{i}" for i in range(60)], "mi": np.linspace(.1, 1, 60)})
        mapping = FeatureMap(counts, edges, record)
        before = mapping.train_features()["Activity LR"][0].copy()
        query = ExpressionMatrix(rng.poisson(30, (80, 8)), genes, [f"Q{i}" for i in range(8)])
        mapping.transform(query)
        np.testing.assert_array_equal(before, mapping.train_features()["Activity LR"][0])
        self.assertEqual(matrix_hash(counts), record["reference_hash"])
        with self.assertRaises(AssertionError):
            FeatureMap(query, edges, record)

    def test_combined_blocks_have_equal_training_variance(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(60, 25))*np.arange(1, 26)[None, :]
        fit = fit_logistic(x, np.repeat(["A", "B", "C"], 20), expression_split=20,
                           c_grid=[.1, 1])
        z = fit.scaler.transform(x)*fit.factors
        self.assertAlmostEqual(float(z[:, :20].var(axis=0).sum()), 1.)
        self.assertAlmostEqual(float(z[:, 20:].var(axis=0).sum()), 1.)
        prediction, scores = fit.predict(x, ["C", "B", "A"])
        np.testing.assert_allclose(scores.sum(axis=1), 1.)
        self.assertEqual(len(prediction), 60)

    def test_precision_recall_uses_continuous_scores_and_failure_is_explicit(self):
        classes = ["A", "B", "C", "D"]
        y = np.repeat(classes, 3)
        good = np.eye(4)[np.repeat(np.arange(4), 3)]
        perfect, _ = classification_metrics(y, y, good, classes)
        constant, _ = classification_metrics(y, y, np.full((12, 4), .25), classes)
        self.assertAlmostEqual(perfect["macro_ap"], 1.)
        self.assertAlmostEqual(constant["macro_ap"], .25)
        self.assertAlmostEqual(constant["macro_f1"], 1.)
        failed, _ = classification_metrics(y, ["Unassigned"]*12, None, classes)
        self.assertEqual(failed["macro_f1"], 0)
        self.assertTrue(np.isnan(failed["macro_ap"]))
        self.assertEqual(failed["effective_macro_ap"], 0)

    def test_paired_bootstrap_keeps_same_predictions_together(self):
        frames = []
        y = np.repeat(["A", "B"], 6)
        for repeat in range(3):
            for method in ["Activity LR", "Expression LR"]:
                frames.append(pd.DataFrame({"experiment": "test", "depth": 0,
                    "n_labels_per_class": 5, "repeat": repeat, "method": method,
                    "cell": [f"C{i}" for i in range(12)], "truth": y, "prediction": y}))
        result = bootstrap_advantages(pd.concat(frames), repeats=100)
        self.assertEqual(len(result), 1)
        np.testing.assert_array_equal(result[["delta_macro_f1", "CI_low", "CI_high"]], 0)


if __name__ == "__main__":
    unittest.main()
