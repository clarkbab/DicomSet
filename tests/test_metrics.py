import unittest
from unittest.mock import patch

import numpy as np

from dicomset.utils.metrics import centroid_error, dice, distances, kll, mse, ncc, ssim


class MetricDimensionTests(unittest.TestCase):
    def test_explicit_3d_does_not_warn(self):
        labels = np.zeros((2, 2, 2), dtype=bool)
        image = np.zeros((2, 2, 2), dtype=np.float32)

        with patch('dicomset.utils.metrics.logger.warning') as warning:
            self.assertEqual(dice(labels, labels, dim=3), 1.0)
            self.assertEqual(mse(image, image, dim=3), 0.0)

        warning.assert_not_called()

    def test_unspecified_dimension_warns_and_assumes_3d(self):
        labels = np.zeros((2, 2, 2), dtype=bool)

        with patch('dicomset.utils.metrics.logger.warning') as warning:
            self.assertEqual(dice(labels, labels), 1.0)

        warning.assert_called_once()
        self.assertIn("no specified 'dim'", warning.call_args.args[0])

    def test_explicit_2d_computes_per_image_without_warning(self):
        labels = np.zeros((2, 2, 2), dtype=bool)

        with patch('dicomset.utils.metrics.logger.warning') as warning:
            self.assertEqual(dice(labels, labels, dim=2), [1.0, 1.0])

        warning.assert_not_called()

    def test_metric_wrappers_forward_dimension_and_metric_options(self):
        data = np.zeros((2, 2, 2))
        cases = (
            (dice, '__spatial_dice', {}),
            (distances, '__spatial_distances', {'tol': 1}),
            (kll, '__spatial_kll', {'bins': 10}),
            (mse, '__spatial_mse', {}),
            (ncc, '__spatial_ncc', {}),
            (ssim, '__spatial_ssim', {}),
        )
        for metric, inner_name, options in cases:
            with self.subTest(metric=metric.__name__):
                with patch(f'dicomset.utils.metrics.{inner_name}', return_value=0.5) as inner:
                    self.assertEqual(metric(data, data, dim=3, **options), 0.5)
                inner.assert_called_once_with(data, data, **options)

    def test_metric_shortcuts_forward_with_positional_data(self):
        labels = np.zeros((2, 2, 2), dtype=bool)
        affine = np.eye(4)
        with patch('dicomset.utils.metrics.__spatial_distances', return_value={}) as inner:
            self.assertEqual(distances(labels, labels, a=affine, d=3, t=2), {})
            inner.assert_called_once_with(labels, labels, affine=affine, tol=2)
        with patch('dicomset.utils.metrics.__spatial_centroid_error', return_value=0.0) as inner:
            self.assertEqual(centroid_error(labels, labels, a=affine, d=3), 0.0)
            inner.assert_called_once_with(labels, labels, affine=affine)
        with patch('dicomset.utils.metrics.__spatial_kll', return_value=0.0) as inner:
            self.assertEqual(kll(labels, labels, b=10, d=3, e=0.01), 0.0)
            inner.assert_called_once_with(labels, labels, bins=10, eps=0.01)


if __name__ == '__main__':
    unittest.main()
