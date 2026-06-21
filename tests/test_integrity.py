import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


class RepositoryIntegrityTests(unittest.TestCase):
    def test_processed_dataset_shape_and_classes(self):
        meta = pd.read_csv(ROOT / "data_processed" / "metadata_clean.csv")
        expr = pd.read_csv(ROOT / "data_processed" / "expression_clean.csv")
        self.assertEqual(len(meta), 60)
        self.assertEqual(len(expr), 60)
        self.assertEqual(expr.shape[1] - 1, 1852)
        self.assertEqual(meta["disease_group"].value_counts().to_dict(),
                         {"COVID": 47, "H1N1": 8, "Normal": 5})

    def test_prohibited_predictors_are_not_expression_features(self):
        expr = pd.read_csv(ROOT / "data_processed" / "expression_clean.csv", nrows=1)
        prohibited = {
            "disease_group", "SlideName", "ScanLabel", "ROILabel",
            "SegmentLabel", "infection_probability", "InfectionProbability",
        }
        self.assertFalse(prohibited.intersection(expr.columns))

    def test_model_loader_uses_expression_columns_only(self):
        # Mirrors the repository's explicit loader contract without importing torch.
        meta = pd.read_csv(ROOT / "data_processed" / "metadata_clean.csv", nrows=1)
        expr = pd.read_csv(ROOT / "data_processed" / "expression_clean.csv", nrows=1)
        features = [c for c in expr.columns if c != "AOI_ID"]
        self.assertEqual(len(features), 1852)
        self.assertFalse(set(meta.columns).intersection(features))

    def test_all_variants_cover_50_outer_folds(self):
        metrics = pd.read_csv(ROOT / "results" / "graphmlp" / "GraphMLP_outer_fold_metrics.csv")
        counts = metrics.groupby("variant")["outer_fold_id"].nunique()
        self.assertEqual(set(counts.index), {
            "GraphMLP_full", "No_graph_MLP", "GraphMLP_no_class_weight",
            "GraphMLP_no_adjustment", "GraphMLP_focal_loss",
        })
        self.assertTrue((counts == 50).all())

    def test_predictions_and_confusion_matrix(self):
        pred = pd.read_csv(ROOT / "results" / "graphmlp" / "GraphMLP_predictions.csv")
        self.assertEqual(len(pred), 600)
        self.assertEqual(pred["outer_fold_id"].nunique(), 50)
        cm = pd.read_csv(ROOT / "results" / "graphmlp" / "GraphMLP_confusion_matrix.csv", index_col=0)
        self.assertEqual(cm.to_numpy().tolist(), [[445, 17, 8], [27, 46, 7], [7, 9, 34]])


if __name__ == "__main__":
    unittest.main()
