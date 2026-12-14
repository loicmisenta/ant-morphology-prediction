"""Calibration regression tests without network access or OCR weights."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.preprocessing import scale_extraction as scales


class ScaleTests(unittest.TestCase):
    def test_weighted_vote_and_width_filter(self):
        readings = {
            "bar_px": 100,
            "variants": [
                {"conf": 0.9, "cands": [(3, "mm", "", 30)]},
                {"conf": 0.5, "cands": [(1, "mm", "", 10)]},
            ],
        }
        self.assertEqual(scales.vote_from_readings(readings)[0], 1)
        self.assertEqual(scales.vote_from_readings(readings, prior_other=1)[0], 3)
        self.assertIsNone(scales.vote_from_readings(readings, bounds=(0.1, 5)))

    def test_vote_only_used_by_b_and_c(self):
        gray = np.zeros((100, 500), dtype=np.uint8)
        with (
            patch.object(scales, "first_read", return_value=(None, [])),
            patch.object(
                scales,
                "vote_readings",
                return_value={
                    "bar_px": 100,
                    "variants": [
                        {
                            "texts": ["500 um"],
                            "conf": 1,
                            "cands": [(500, "µm", "", 2.5)],
                        }
                    ],
                },
            ),
        ):
            ocr = scales.run_ocr("test.jpg", gray, None)
        bar = {"type": "black", "width_px": 100, "thickness_px": 3}
        with patch.object(scales, "measure_bar", return_value=(bar, "near text")):
            rows = [
                scales.extract_with_config(gray, "test.jpg", ocr, cfg)
                for cfg in scales.CONFIGS.values()
            ]
        self.assertEqual(
            [row["mm_per_px"] for row in rows], ["", "0.005000", "0.005000"]
        )

    def test_output_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "images" / "original"
            folder.mkdir(parents=True)
            (folder / "test.jpg").touch()
            with self.assertRaises(FileExistsError):
                scales.extract(root, root)
