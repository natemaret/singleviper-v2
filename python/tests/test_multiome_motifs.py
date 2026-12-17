"""Cross-assay scoring checks, including a frozen original R chromVAR oracle."""
from pathlib import Path
import json
import sys
import unittest
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from multiome_motif_benchmark import (
    chromvar_scores, matched_backgrounds, rna_preprocessing, split_cells,
    evaluate, group_permutation,
)


class MultiomeScoringTests(unittest.TestCase):
    def test_original_r_chromvar_oracle(self):
        fixture = json.loads((Path(__file__).parent / "fixtures/chromvar_oracle.json").read_text())
        z, dev = chromvar_scores(sparse.csr_matrix(fixture["counts"]),
            sparse.csc_matrix(fixture["motif_match"]), np.asarray(fixture["background"]),
            np.asarray(fixture["expected"]))
        np.testing.assert_allclose(z, fixture["r_z"], atol=2e-13, rtol=2e-13)
        np.testing.assert_allclose(dev, fixture["r_deviations"], atol=2e-13, rtol=2e-13)

    def test_atac_background_training_only(self):
        rng = np.random.default_rng(9)
        x = rng.poisson(4, (40, 200))
        train = np.arange(30)
        gc = rng.uniform(.2, .8, 200)
        b1, e1, _ = matched_backgrounds(sparse.csr_matrix(x), gc, train, n_iterations=10)
        x[30:] *= rng.integers(1, 20, (10, 200))
        b2, e2, _ = matched_backgrounds(sparse.csr_matrix(x), gc, train, n_iterations=10)
        np.testing.assert_array_equal(b1, b2)
        np.testing.assert_array_equal(e1, e2)
        self.assertFalse((b1 == np.arange(200)[:, None]).any())

    def test_rna_state_training_only(self):
        rng = np.random.default_rng(7)
        x = rng.poisson(rng.uniform(.1, 4, (100, 1)), (100, 80))
        genes = pd.Index([f"G{i}" for i in range(100)])
        cells = pd.Index([f"C{i}" for i in range(80)])
        train = np.arange(60)
        _, log1, pcs1, group1, _ = rna_preprocessing(sparse.csc_matrix(x), genes, cells, train)
        x[:, 60:] *= rng.integers(1, 10, (100, 20))
        _, log2, pcs2, group2, _ = rna_preprocessing(sparse.csc_matrix(x), genes, cells, train)
        np.testing.assert_array_equal(log1.iloc[:, train], log2.iloc[:, train])
        np.testing.assert_allclose(pcs1[train], pcs2[train], atol=1e-10)
        np.testing.assert_array_equal(group1[train], group2[train])

    def test_real_pairing_is_required_for_fixture_prediction(self):
        # Synthetic data is used only for this software test, never biological plots.
        rng = np.random.default_rng(3)
        n = 400
        train, test = split_cells(n)
        groups = rng.integers(0, 8, n)
        a, e = rng.normal(size=(2, n))
        y = 3*a + .2*e + groups + rng.normal(0, .1, n)
        ids = pd.Index([f"C{i}" for i in range(n)])
        qc = pd.DataFrame({"rna_umi": rng.integers(2000, 4000, n),
            "atac_peak_counts": rng.integers(4000, 8000, n), "rna_genes": rng.integers(400, 800, n),
            "atac_detected_peaks": rng.integers(1000, 2000, n), "rna_mito_fraction": rng.uniform(0, .1, n)}, index=ids)
        info = pd.DataFrame({"motif_id": ["test"], "n_motif_peaks": [200]}, index=["TF"])
        activity = pd.DataFrame({"TF": a}, index=ids)
        kwargs = dict(expression=pd.DataFrame([e], index=["TF"], columns=ids),
            motif_z=pd.DataFrame({"TF": y}, index=ids), motif_info=info, qc=qc,
            groups=groups, pcs=rng.normal(size=(n, 20)), train=train, test=test,
            permutations=19, bootstraps=30)
        good, _ = evaluate(activity=activity, **kwargs)
        broken = activity.copy()
        perm = group_permutation(groups[test], rng)
        broken.iloc[test, 0] = a[test][perm]
        bad, _ = evaluate(activity=broken, **kwargs)
        self.assertGreater(good.loc[0, "delta_R2_over_expression"], .4)
        self.assertGreater(good.loc[0, "R2_TF_activity_only"], .4)
        self.assertLess(bad.loc[0, "delta_R2_over_expression"], 0)
        np.testing.assert_array_equal(groups[test][perm], groups[test])


if __name__ == "__main__":
    unittest.main()
