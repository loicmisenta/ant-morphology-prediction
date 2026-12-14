import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.compare_preprocessing import compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref, self.new = (Path(tmp.name) / name for name in ("ref", "new"))
        for directory, prefix in ((self.ref, "C:\\old\\"), (self.new, "/scratch/new/")):
            (directory / "masks/head").mkdir(parents=True)
            np.save(directory / "masks/head/0.npy", np.array([1, 2]))
            (directory / "splits.csv").write_text(
                "specimen_id,split,fold\na,development,0\n"
            )
            (directory / "errors.csv").write_text("specimen_id,part,stage,error\n")
            (directory / "metadata_quality.csv").write_text("specimen_id,WL\na,1.0\n")
            (directory / "features.csv").write_text(
                f"specimen_id,head_mask_file\na,{prefix}masks/head/0.npy\n"
            )

    def test_relocated_data(self):
        compare(self.ref, self.new)

    def test_detect_fold_change(self):
        (self.new / "splits.csv").write_text(
            "specimen_id,split,fold\na,development,1\n"
        )
        with self.assertRaisesRegex(ValueError, "fold"):
            compare(self.ref, self.new)

    def test_detect_array_change(self):
        np.save(self.new / "masks/head/0.npy", np.array([2, 1]))
        with self.assertRaisesRegex(ValueError, "Array differences"):
            compare(self.ref, self.new)
