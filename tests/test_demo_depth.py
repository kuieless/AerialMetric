import unittest

import numpy as np

from demo_infer import apply_colormap, compose_annotated_output, depth_color_limits


class DepthVisualizationTests(unittest.TestCase):
    def test_mixed_depths(self):
        depth = np.array([[np.nan, np.inf, -np.inf, 0, -1, 10, 20]], dtype=np.float32)
        np.testing.assert_allclose(depth_color_limits(depth), [10.2, 19.8])
        colors = apply_colormap(depth)
        self.assertFalse(colors[:, :5].any())
        self.assertTrue(colors[:, 5:].any(axis=-1).all())

    def test_manual_limits(self):
        depth = np.array([[np.nan, 10, 20]])
        self.assertEqual(depth_color_limits(depth, 0, 600), (0, 600))
        np.testing.assert_allclose(depth_color_limits(depth, vmax=100), [10.2, 100])
        np.testing.assert_allclose(depth_color_limits(depth, vmin=5), [5, 19.8])

    def test_empty_and_constant_frames(self):
        depth = np.full((64, 320), np.nan, dtype=np.float32)
        image, points = compose_annotated_output(depth)
        self.assertFalse(image[:64].any())
        self.assertEqual(points, [])
        depth.fill(12)
        lo, hi = depth_color_limits(depth)
        self.assertLess(lo, hi)
        self.assertTrue(apply_colormap(depth).any())
