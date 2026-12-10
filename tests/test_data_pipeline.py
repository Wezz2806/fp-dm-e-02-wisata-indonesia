"""Pengujian unit untuk logika murni pipeline data, model, dan spesifikasi grafik."""

from __future__ import annotations

from pathlib import Path
import os
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from utils.charts import (
    boxplot_by_category_option,
    confusion_matrix_option,
    correlation_heatmap_option,
    destination_pydeck,
    dt_tuning_option,
    feature_importance_option,
    knn_tuning_option,
    model_comparison_option,
    probability_bar_option,
    stacked_count_option,
    target_donut_option,
    threshold_curve_option,
)
from utils.data_pipeline import (
    CORR_CANDIDATES,
    FINAL_FEATURES,
    build_threshold_curve,
    compute_threshold_metrics,
    explain_decision_path,
    filter_destinations,
    load_or_build_best_model,
    load_processed_artifacts,
    load_raw_csv,
    rebuild_all_from_raw,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestDataPipeline(unittest.TestCase):
    """Memastikan paritas penuh antara notebook, artefak processed, dan fallback raw."""

    def test_processed_artifacts_and_joblib_parity(self) -> None:
        artifacts, used_fallback = load_processed_artifacts(base_dir=REPO_ROOT)
        self.assertFalse(used_fallback)

        df_all = artifacts["dataset"]
        eval_df = artifacts["eval"]
        self.assertEqual(len(df_all), 437)
        self.assertEqual(len(eval_df), 5)

        best_row = eval_df[eval_df["Is_Best"]].iloc[0]
        self.assertEqual(best_row["Model"], "Decision Tree (depth=3, Balanced)")
        self.assertAlmostEqual(float(best_row["Test_F1"]), 0.4842, places=4)

        model, rebuilt = load_or_build_best_model(df_all, base_dir=REPO_ROOT)
        self.assertFalse(rebuilt)
        test_df = df_all[df_all["Split"] == "Test"]
        preds = model.predict(test_df[FINAL_FEATURES])
        reloaded_f1 = round(float(f1_score(test_df["Target"], preds, zero_division=0)), 4)
        self.assertEqual(reloaded_f1, float(best_row["Test_F1"]))

    def test_rebuild_from_raw_matches_processed_csv(self) -> None:
        rebuilt = rebuild_all_from_raw(base_dir=REPO_ROOT)
        processed, _ = load_processed_artifacts(base_dir=REPO_ROOT)

        self.assertEqual(rebuilt["dataset"].shape, processed["dataset"].shape)
        pd.testing.assert_frame_equal(
            rebuilt["eval"].reset_index(drop=True),
            processed["eval"].reset_index(drop=True),
        )
        pd.testing.assert_frame_equal(
            rebuilt["fi"].reset_index(drop=True),
            processed["fi"].reset_index(drop=True),
        )

    def test_zip_fallback_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            shutil.copy(REPO_ROOT / "FP-DM-E-02-DATASET.zip", tmp_root / "FP-DM-E-02-DATASET.zip")
            tourism_df = load_raw_csv("tourism_with_id.csv", base_dir=tmp_root)
            self.assertEqual(len(tourism_df), 437)

    def test_filter_and_threshold_helpers(self) -> None:
        artifacts, _ = load_processed_artifacts(base_dir=REPO_ROOT)
        df_all = artifacts["dataset"]
        test_preds = artifacts["test_preds"]

        self.assertEqual(len(filter_destinations(df_all, [], [], [])), 437)
        yogyakarta_only = filter_destinations(df_all, ["Yogyakarta"], [], ["Unggulan"])
        self.assertTrue((yogyakarta_only["City"] == "Yogyakarta").all())
        self.assertTrue((yogyakarta_only["Target_Label"] == "Unggulan").all())
        self.assertGreater(len(yogyakarta_only), 0)

        y_true = test_preds["y_true"].to_numpy()
        probs = test_preds["prob_Decision_Tree_depth3_Balanced"].to_numpy()
        m50 = compute_threshold_metrics(y_true, probs, 0.50)
        self.assertAlmostEqual(m50["F1-Score"], 0.4842, places=4)
        m70 = compute_threshold_metrics(y_true, probs, 0.70)
        self.assertEqual(m70["FP"], 0)
        self.assertEqual(m70["Precision"], 1.0)

        curve_df = build_threshold_curve(y_true, probs)
        self.assertEqual(len(curve_df), 17)

    def test_explain_decision_path_and_charts(self) -> None:
        artifacts, _ = load_processed_artifacts(base_dir=REPO_ROOT)
        df_all = artifacts["dataset"]
        model, _ = load_or_build_best_model(df_all, base_dir=REPO_ROOT)

        sample = pd.DataFrame(
            [
                {
                    "Price": 0,
                    "Time_Minutes": np.nan,
                    "Is_Free": 1,
                    "Total_Reviews": 22,
                    "Avg_Visitor_Age": 28.5,
                    "In_Tour_Package": 0,
                    "Has_Time_Info": 0,
                    "Category": "Tempat Ibadah",
                    "City": "Bandung",
                }
            ]
        )
        steps = explain_decision_path(model, sample)
        self.assertGreaterEqual(len(steps), 2)

        self.assertIn("dataset", stacked_count_option(df_all, "City"))
        self.assertIn("dataset", boxplot_by_category_option(df_all, "Price", "Harga"))
        self.assertIn("dataset", target_donut_option(df_all))
        self.assertIsNotNone(destination_pydeck(df_all[df_all["Coord_Anomaly_Flag"] == 0]))
        corr_mat = df_all[df_all["Split"] == "Train"][CORR_CANDIDATES].corr(numeric_only=True)
        self.assertIn("series", correlation_heatmap_option(corr_mat))
        self.assertIn("dataset", model_comparison_option(artifacts["eval"]))
        self.assertIn("series", confusion_matrix_option(38, 39, 10, 23))
        self.assertIn("dataset", dt_tuning_option(artifacts["depth"], "balanced"))
        self.assertIn("dataset", knn_tuning_option(artifacts["cv"]))
        curve_df = build_threshold_curve(
            artifacts["test_preds"]["y_true"].to_numpy(),
            artifacts["test_preds"]["prob_Decision_Tree_depth3_Balanced"].to_numpy(),
        )
        self.assertIn("dataset", threshold_curve_option(curve_df, 0.50))
        self.assertIn("dataset", feature_importance_option(artifacts["fi"], "Gini_Importance_Agg", "Gini", color="#0F766E"))
        self.assertIn("dataset", probability_bar_option(0.3, 0.7))

    def test_cross_version_joblib_rebuild_and_cwd_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_proc = Path(tmpdir) / "data" / "processed"
            tmp_proc.mkdir(parents=True, exist_ok=True)
            for csv_path in (REPO_ROOT / "data" / "processed").glob("*.csv"):
                shutil.copy(csv_path, tmp_proc / csv_path.name)
            (tmp_proc / "best_model.joblib").write_bytes(b"incompatible-pickle")

            artifacts, used_fallback = load_processed_artifacts(base_dir=Path(tmpdir))
            self.assertFalse(used_fallback)

            df_all = artifacts["dataset"]
            model, rebuilt = load_or_build_best_model(df_all, base_dir=Path(tmpdir))
            self.assertTrue(rebuilt)
            test_df = df_all[df_all["Split"] == "Test"]
            preds = model.predict(test_df[FINAL_FEATURES])
            rebuilt_f1 = round(float(f1_score(test_df["Target"], preds, zero_division=0)), 4)
            self.assertEqual(rebuilt_f1, 0.4842)
            self.assertGreaterEqual(len(explain_decision_path(model, test_df[FINAL_FEATURES].iloc[[0]])), 2)

        old_cwd = os.getcwd()
        try:
            with tempfile.TemporaryDirectory() as empty_dir:
                os.chdir(empty_dir)
                arts, used_fb = load_processed_artifacts()
                self.assertFalse(used_fb)
                self.assertEqual(len(arts["dataset"]), 437)
        finally:
            os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
