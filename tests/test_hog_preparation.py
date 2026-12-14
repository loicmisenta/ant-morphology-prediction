import unittest

import numpy as np

from src.features.descriptors import prepare_hog_image


class HogPreparationTests(unittest.TestCase):
    def test_rgb_rounds_each_channel_before_summing(self):
        rgb = np.random.default_rng(1).random((64, 64, 3), dtype=np.float32)
        weighted = rgb * np.array([0.2125, 0.7154, 0.0721], dtype=np.float32)
        expected = weighted.sum(axis=-1, dtype=np.float32)
        np.testing.assert_array_equal(prepare_hog_image(rgb), expected)
