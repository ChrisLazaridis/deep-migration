"""Regression tests for ablation total-migrant reporting outputs."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from Metrics.core import calculate_all_results, eval_total_migrant_metrics
from Metrics.plots import (
    save_ablation_report_plots,
    write_metric_inventory,
    write_total_migrant_summary,
)


class AblationReportingTests(unittest.TestCase):
    def test_total_migrant_error_is_signed_and_exported(self):
        totals = eval_total_migrant_metrics(
            np.array([10.0, 20.0, 5.0]),
            np.array([12.0, 15.0, 5.0]),
        )
        self.assertEqual(totals["Total_Migrants_True"], 35.0)
        self.assertEqual(totals["Total_Migrants_Predicted"], 32.0)
        self.assertEqual(totals["Total_Migrants_Signed_Error"], -3.0)
        self.assertEqual(totals["Total_Migrants_Absolute_Error"], 3.0)
        self.assertEqual(totals["Total_Migrants_Direction"], "Conservative")

        frame = pd.DataFrame(
            {
                "Year": [2023, 2023, 2023],
                "Corridor": ["A_B", "A_C", "B_C"],
                "True_Flow": [10.0, 20.0, 5.0],
                "True_Log": np.log1p([10.0, 20.0, 5.0]),
                "Prev_Flow": [9.0, 15.0, 4.0],
                "Prev_Log": np.log1p([9.0, 15.0, 4.0]),
                "Pred_Flow_Attention Fusion Model (AuxMSE)": [12.0, 15.0, 5.0],
                "Pred_Log_Attention Fusion Model (AuxMSE)": np.log1p([12.0, 15.0, 5.0]),
                "Pred_Flow_Minakawa_GGAE_Test": [11.0, 21.0, 6.0],
                "Pred_Log_Minakawa_GGAE_Test": np.log1p([11.0, 21.0, 6.0]),
            }
        )
        models = ["Attention Fusion Model (AuxMSE)", "Minakawa_GGAE_Test"]
        metrics = calculate_all_results(frame, models, include_corridor_metrics=False)["metrics"]

        fusion_global = metrics[
            (metrics["Eval_Set"] == "Global")
            & (metrics["Aggregation"] == "Year")
            & (metrics["Model"] == "Attention Fusion Model (AuxMSE)")
        ].iloc[0]
        self.assertEqual(fusion_global["Total_Migrants_Signed_Error"], -3.0)
        self.assertEqual(fusion_global["Total_Migrants_Direction"], "Conservative")

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            summary = write_total_migrant_summary(
                metrics, output_dir / "ablation_total_migrants_by_year.csv"
            )
            inventory = write_metric_inventory(
                metrics, output_dir / "ablation_metric_inventory.csv"
            )
            plot_outputs = save_ablation_report_plots(
                metrics, output_dir, years=[2023]
            )

            self.assertIn("Total_Migrants_Signed_Error", summary.columns)
            self.assertIn("Total_Migrants_Direction", summary.columns)
            self.assertIn("Model", inventory["Category"].values)
            self.assertTrue((output_dir / "Plots" / "ablation_plot_data.csv").exists())
            self.assertEqual(plot_outputs["best_ggae"], "Minakawa_GGAE_Test")


if __name__ == "__main__":
    unittest.main()
