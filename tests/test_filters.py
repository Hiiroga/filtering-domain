import unittest

import numpy as np

from exercise_data import DEFAULT_IMAGE
from filters import (
    BOX_KERNEL,
    CONVOLUTION_KERNEL,
    WEIGHTED_KERNEL,
    apply_rounding,
    calculate_all,
    explain_pixel,
    linear_filter,
    order_filter,
)


class SpatialFilterTests(unittest.TestCase):
    def test_pdf_preset_shape_and_known_values(self):
        self.assertEqual(DEFAULT_IMAGE.shape, (8, 8))
        np.testing.assert_array_equal(DEFAULT_IMAGE[0], [0, 10, 1, 8, 1, 8, 8, 1])
        np.testing.assert_array_equal(DEFAULT_IMAGE[-1], [29, 30, 3, 1, 5, 0, 1, 6])

        results = calculate_all(DEFAULT_IMAGE, padding="constant")
        self.assertAlmostEqual(results["Box filter"][1, 1], 95 / 9)
        self.assertAlmostEqual(results["Weighted average"][1, 1], 131 / 16)
        self.assertEqual(results["Median filter"][1, 1], 8)
        self.assertEqual(results["Max filter"][1, 1], 29)
        self.assertEqual(results["Min filter"][1, 1], 0)
        self.assertEqual(results["Konvolusi"][1, 1], 95)

    def test_center_pixel_for_all_pdf_operations(self):
        image = np.arange(1, 10, dtype=float).reshape(3, 3)
        results = calculate_all(image, padding="constant")

        self.assertAlmostEqual(results["Box filter"][1, 1], 5.0)
        self.assertAlmostEqual(results["Weighted average"][1, 1], 5.0)
        self.assertEqual(results["Median filter"][1, 1], 5.0)
        self.assertEqual(results["Max filter"][1, 1], 9.0)
        self.assertEqual(results["Min filter"][1, 1], 1.0)
        self.assertEqual(results["Konvolusi"][1, 1], 55.0)

    def test_zero_padding_corner_results(self):
        image = np.arange(1, 10, dtype=float).reshape(3, 3)

        self.assertAlmostEqual(linear_filter(image, BOX_KERNEL)[0, 0], 12 / 9)
        self.assertAlmostEqual(linear_filter(image, WEIGHTED_KERNEL)[0, 0], 21 / 16)
        self.assertEqual(order_filter(image, "median")[0, 0], 0.0)
        self.assertEqual(order_filter(image, "max")[0, 0], 5.0)
        self.assertEqual(order_filter(image, "min")[0, 0], 0.0)

    def test_reflect_and_edge_padding_differ_at_corner(self):
        image = np.arange(1, 10, dtype=float).reshape(3, 3)
        reflected = linear_filter(image, BOX_KERNEL, padding="reflect")
        edged = linear_filter(image, BOX_KERNEL, padding="edge")

        self.assertAlmostEqual(reflected[0, 0], 33 / 9)
        self.assertAlmostEqual(edged[0, 0], 21 / 9)

    def test_true_convolution_flips_asymmetric_kernel(self):
        image = np.arange(1, 10, dtype=float).reshape(3, 3)
        kernel = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=float)
        correlated = linear_filter(image, kernel, convolution=False)
        convolved = linear_filter(image, kernel, convolution=True)

        self.assertEqual(correlated[1, 1], 1.0)
        self.assertEqual(convolved[1, 1], 9.0)

    def test_rounding_modes_include_conventional_half_up(self):
        values = np.array([1.49, 1.5, -1.5])
        np.testing.assert_array_equal(apply_rounding(values, "nearest"), [1, 2, -2])
        np.testing.assert_array_equal(apply_rounding(values, "floor"), [1, 1, -2])
        np.testing.assert_array_equal(apply_rounding(values, "ceil"), [2, 2, -1])

    def test_explanation_matches_filter_output(self):
        image = np.arange(1, 17, dtype=float).reshape(4, 4)
        detail = explain_pixel(
            image, 1, 2, "convolution", convolution_kernel=CONVOLUTION_KERNEL
        )
        full = linear_filter(image, CONVOLUTION_KERNEL, convolution=True)

        self.assertEqual(detail.raw_result, full[1, 2])
        np.testing.assert_allclose(detail.products, detail.neighborhood * detail.kernel_used)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            linear_filter(np.array([1, 2, 3]), BOX_KERNEL)
        with self.assertRaises(ValueError):
            linear_filter(np.ones((3, 3)), np.ones((2, 2)))
        with self.assertRaises(ValueError):
            order_filter(np.ones((3, 3)), "median", size=2)


if __name__ == "__main__":
    unittest.main()
