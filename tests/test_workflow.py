"""실제 CSV에서 검증과 최종 평가가 분리되는지 점검한다."""
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from run import ROOT, run


class Workflow(unittest.TestCase):
    def test_validation_does_not_evaluate(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            with patch("run.evaluate") as holdout, patch("run.make_brief") as llm:
                decision = run(ROOT / "data/windows.csv", folder, validation_only=True)
                holdout.assert_not_called()
                llm.assert_not_called()
            self.assertFalse((folder / "predictions.csv").exists())
            self.assertEqual(len(pd.read_csv(folder / "thresholds.csv")), 3 * 101)
            scenarios = pd.read_csv(folder / "scenarios.csv")
            self.assertEqual(scenarios.weight.tolist(), [1, 5, 20])
            self.assertEqual(scenarios.iloc[1].model, decision["model"])
            self.assertAlmostEqual(scenarios.iloc[1].threshold, decision["threshold"])

    def test_consistent_report(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            summary = run(ROOT / "data/windows.csv", folder)
            pick = summary["decision"]
            row = summary["test"][pick["model"]]
            pred = pd.read_csv(folder / "predictions.csv")
            self.assertEqual(len(pred), 1200)
            self.assertEqual(summary["brief"]["mode"], "offline")
            self.assertEqual(len(pd.read_csv(folder / "errors.csv")), row["fp"] + row["fn"])
            self.assertEqual(row["cost"], row["fp"] + 5 * row["fn"])
            seg = pd.read_csv(folder / "segments.csv")
            for key in ("tp", "tn", "fp", "fn"):
                self.assertEqual(seg[key].sum(), row[key])
            for name, choice in pick["validation"].items():
                self.assertEqual(summary["test"][name]["threshold"], choice["threshold"])
            html = (folder / "report.html").read_text("utf-8")
            self.assertNotIn("@@", html)
            self.assertIn("경보 기준", html)
