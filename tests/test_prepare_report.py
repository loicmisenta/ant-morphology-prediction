"""Regression tests for rebuilding report inputs and reading separate references."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import predict
import prepare_report as report


class ReportTests(unittest.TestCase):
    def test_common_cohort_uses_all_eligibility_rules(self):
        frame = pd.DataFrame({"specimen_id": ["b", "a", "c", "d"]})
        experiments = [{"model": "SVR", "features": name} for name in ("LF", "L")]
        with patch.object(report, "historical_config", return_value={"experiments": experiments}), \
             patch.object(report, "eligible", side_effect=[
                 (frame.iloc[:3], None, None), (frame.iloc[[0, 1, 3]], None, None)
             ]):
            self.assertEqual(report.cohort(frame, "HL").specimen_id.tolist(), ["a", "b"])

    def test_verify_against_independent_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "reference" / "WL"
            folder.mkdir(parents=True)
            ids = pd.DataFrame({"specimen_id": ["b", "a"]})
            ids.to_csv(folder / "test_ids.csv", index=False)
            ids.assign(y_pred=[1., 2.]).to_csv(folder / "test_predictions.csv", index=False)
            ids.assign(split="test").to_csv(root / "splits.csv", index=False)
            cfg = {"model": "TabPFN", "n_test": 2}
            with patch.object(predict, "predict_rows", return_value=([1., 2.1], None)):
                result = predict.verify("WL", folder, cfg, None, ids, root, 1e-4, 1e-4)
            self.assertFalse(result["passed"])
            self.assertEqual(result["n_outside_tolerance"], 1)
