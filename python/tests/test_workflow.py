from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import json
import unittest
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from singleviper import (ExpressionMatrix, SingleViper, SingleViperConfig, Regulon, ARACNeRunner,
                         annotate, normalize, reference_zscore, generate_metacells, cluster_cells,
                         evaluate, matched_fidelity, thin_to_depth, aracne_to_regulon,
                         load_regulons, save_regulons, read_matrix, write_matrix)
from singleviper.io import write_matrix_market
from singleviper.preprocessing import filter_counts

spec = importlib.util.spec_from_file_location("synthetic", Path(__file__).parents[1] / "examples" / "synthetic.py")
synthetic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(synthetic)


class WorkflowTests(unittest.TestCase):
    def test_sparse_io_normalization_and_gene_alignment(self):
        matrix = ExpressionMatrix(sparse.csc_matrix([[0, 4], [2, 0], [3, 6]]), ["B", "A", "C"], ["c1", "c2"])
        with TemporaryDirectory() as directory:
            write_matrix_market(matrix, directory)
            loaded = read_matrix(directory, gene_column=0)
            np.testing.assert_array_equal(read_matrix(directory).dense(), matrix.dense())
            self.assertTrue(sparse.issparse(loaded.values))
            np.testing.assert_array_equal(loaded.dense(), matrix.dense())
            file = Path(directory) / "matrix.tsv.gz"
            write_matrix(matrix, file)
            np.testing.assert_array_equal(read_matrix(file).dense(), matrix.dense())
            duplicate = Path(directory) / "duplicate.tsv"
            duplicate.write_text("gene\tcell\tcell\nA\t1\t2\n")
            with self.assertRaisesRegex(ValueError, "unique cell"):
                read_matrix(duplicate)
            leading_zero = Path(directory) / "identifiers.csv"
            leading_zero.write_text("gene,c1,c2\n001,1,2\n002,3,4\n")
            self.assertEqual(list(read_matrix(leading_zero).genes), ["001", "002"])
        normalized = normalize(matrix, log=False)
        self.assertTrue(sparse.issparse(normalized.values))
        np.testing.assert_allclose(np.asarray(normalized.values.sum(axis=0)), [[1e6, 1e6]])
        ref = pd.DataFrame([[1, 2, 3], [5, 5, 5]], index=["A", "B"])
        query = pd.DataFrame([[5], [4]], index=["B", "A"])
        rz, qz, scaler = reference_zscore(ref, query)
        np.testing.assert_allclose(rz.loc["A"], [-1, 0, 1])
        self.assertEqual(qz.loc["A"].iloc[0], 2)
        self.assertEqual(qz.loc["B"].iloc[0], 0)
        self.assertEqual(scaler.sd["B"], 1e-6)

    def test_metacells_match_manual_neighbors_and_exclude_self(self):
        counts = pd.DataFrame([[4, 4, 0, 1], [0, 0, 5, 2], [1, 1, 2, 7]],
                              index=["A", "B", "C"], columns=["a", "b", "c", "d"])
        result = generate_metacells(counts, ["0"] * 4, size_threshold=0, n_neighbors=1)
        np.testing.assert_array_equal(result.raw["0"].dense()[:, 0], counts.a + counts.b)
        np.testing.assert_array_equal(result.raw["0"].dense()[:, 1], counts.b + counts.a)
        self.assertEqual(result.normalized["0"].shape, (3, 4))
        with self.assertRaisesRegex(ValueError, "No clusters"):
            generate_metacells(counts, ["0"] * 4, size_threshold=4, n_neighbors=1)

    def test_depth_thinning_is_reproducible_and_conserves_molecules(self):
        frame = pd.DataFrame([[100, 5], [40, 0], [60, 2]], index=["A", "B", "C"], columns=["deep", "shallow"])
        a, b = thin_to_depth(frame, 80, seed=9), thin_to_depth(frame, 80, seed=9)
        np.testing.assert_array_equal(a.dense(), b.dense())
        self.assertTrue((a.dense() <= frame.to_numpy()).all())
        np.testing.assert_array_equal(a.dense()[:, 1], frame.shallow)
        exact = thin_to_depth(frame, 80, seed=9, exact=True)
        self.assertEqual(list(exact.cells), ["deep"])
        self.assertEqual(exact.dense().sum(), 80)
        with self.assertRaisesRegex(ValueError, "integer"):
            thin_to_depth(frame / 3, 2)

    def test_annotation_singletons_ties_constants_and_bad_labels(self):
        ref = pd.DataFrame([[1, 2, 1], [2, 3, 1], [4, 5, 1]], index=["A", "B", "C"], columns=["r1", "r2", "constant"])
        query = ref[["r1"]].rename(columns={"r1": "query"})
        result = annotate(query, ref, ["first", "second", "invalid"])
        self.assertEqual(result.labels.iloc[0], "first")
        self.assertEqual(result.scores.shape, (1, 3))
        constant = pd.DataFrame([[1], [1], [1]], index=ref.index, columns=["q"])
        self.assertIsNone(annotate(constant, ref, ["A", "B", "C"]).labels.iloc[0])
        with self.assertRaisesRegex(ValueError, "one value"):
            annotate(query, ref, ["A"])
        with self.assertRaisesRegex(ValueError, "missing"):
            annotate(query, ref, pd.Series(["A"], index=["wrong"]))

    def test_aracne_conversion_keeps_first_edge_and_negative_sign(self):
        expression = pd.DataFrame([[1, 2, 3, 4], [4, 3, 2, 1], [1, 3, 2, 4]],
                                  index=["TF", "A", "B"], columns=list("abcd"))
        with TemporaryDirectory() as directory:
            headered = Path(directory) / "network.tsv"
            headerless = Path(directory) / "three.tsv"
            headered.write_text("regulator.values\ttarget.values\tmi.values\textra\nTF\tA\t0.5\t1\nTF\tB\t1\t1\n")
            headerless.write_text("TF\tA\t0.5\nTF\tB\t1\n")
            for path in (headered, headerless):
                signed = aracne_to_regulon(path, expression, mode="spearman")["TF"]
                self.assertEqual(set(signed.targets), {"A", "B"})
                self.assertAlmostEqual(signed.tfmode[signed.targets.index("A")], -1)
                positive = aracne_to_regulon(path, expression, mode="positive")["TF"]
                np.testing.assert_array_equal(positive.tfmode, [1, 1])

    def test_evaluation_aligns_cells_and_fidelity_is_matched(self):
        truth = pd.Series(["A", "B", "B"], index=["a", "b", "c"])
        prediction = pd.Series(["B", "A", "A"], index=["c", "a", "b"])
        metrics = evaluate(prediction, truth)
        self.assertAlmostEqual(metrics.accuracy, 2/3)
        self.assertAlmostEqual(metrics.purity, 2/3)
        frame = pd.DataFrame([[1, 2], [2, 4], [4, 1]], index=["G1", "G2", "G3"], columns=["a", "b"])
        np.testing.assert_allclose(matched_fidelity(frame, frame.iloc[::-1, ::-1]), 1)

    def test_full_fixed_network_workflow_and_saved_regulon_round_trip(self):
        reference, query, labels, truth, net = synthetic.make_data()
        config = SingleViperConfig(n_genes=None, minsize=15)
        result = SingleViper(config).fit_predict(reference, query, labels.iloc[::-1], regulons=net)
        self.assertEqual(evaluate(result.labels, truth).accuracy, 1)
        with TemporaryDirectory() as directory:
            result.save(directory, include_signatures=True)
            loaded = load_regulons(Path(directory) / "regulons.json")
            again = SingleViper(config).fit_predict(reference, query, labels, regulons=loaded)
            np.testing.assert_array_equal(result.labels, again.labels)
            np.testing.assert_allclose(result.query_activity, again.query_activity)
            self.assertTrue((Path(directory) / "predictions.tsv").exists())

    def test_log_input_scale_does_not_double_log(self):
        reference, query, labels, _, net = synthetic.make_data()
        config = SingleViperConfig(n_genes=None, minsize=15)
        original = SingleViper(config).fit_predict(reference, query, labels, regulons=net)
        log_config = SingleViperConfig(n_genes=None, minsize=15, reference_scale="log2p1", query_scale="log1p")
        transformed = SingleViper(log_config).fit_predict(np.log2(reference + 1), np.log1p(query), labels, regulons=net)
        np.testing.assert_allclose(original.query_signature, transformed.query_signature, atol=1e-12)
        np.testing.assert_array_equal(original.labels, transformed.labels)

    def test_clustering_selects_valid_resolution_deterministically(self):
        _, query, _, _, _ = synthetic.make_data()
        options = dict(resolutions=[0.4, 0.8, 1.2], n_pcs=8, n_neighbors=8, silhouette_repeats=3,
                       silhouette_sample_size=50, seed=6)
        a, b = cluster_cells(query, **options), cluster_cells(query, **options)
        self.assertEqual(a.best_resolution, b.best_resolution)
        self.assertEqual(a.labels.nunique(), 3)
        np.testing.assert_array_equal(a.labels, b.labels)

    def test_aracne_runner_checks_exit_and_handles_spaces_without_shell(self):
        with TemporaryDirectory(prefix="singleviper test ") as temporary:
            directory = Path(temporary)
            fake = directory / "fake aracne"
            fake.write_text("#!/usr/bin/env python3\nimport pathlib,sys\na=sys.argv\nout=pathlib.Path(a[a.index('-o')+1])\n(out/'consolidated-net_defaultid.tsv').write_text('tf\\ttarget\\tmi\\nTF\\tA\\t1\\n')\n")
            fake.chmod(0o755)
            regulators = directory / "regulators list.txt"
            regulators.write_text("TF\n")
            runner = ARACNeRunner(fake, {"tfs": regulators})
            matrix = pd.DataFrame([[1, 2], [3, 4]], index=["TF", "A"], columns=["c1", "c2"])
            files = runner.run({"0": matrix}, directory / "output")
            self.assertEqual(len(files), 1)
            self.assertTrue(files[0].exists())
            with self.assertRaises(FileExistsError):
                runner.run({"0": matrix}, directory / "output")
            fake.write_text("#!/bin/sh\nexit 17\n")
            with self.assertRaisesRegex(RuntimeError, "exited 17"):
                runner.run({"0": matrix}, directory / "failed")


if __name__ == "__main__":
    unittest.main()
