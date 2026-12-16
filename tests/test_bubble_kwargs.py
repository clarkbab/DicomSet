import inspect
import pydoc
import unittest

import numpy as np

from dicomset.utils.args import alias_kwargs, bubble_kwargs
from dicomset.utils.conversion import to_list
from dicomset.utils import geometry, metrics, transforms
from dicomset.utils.metrics import dice, distances
from dicomset.utils.transforms import crop, minmax


def target(data, alpha=1, *, beta=2):
    return data, alpha, beta


def middle(callback, data, *, scale=3, fixed=4, **options):
    return callback(data, **options)


@alias_kwargs(('s', 'scale'))
def intermediary(callback, data, **options):
    return middle(callback, data, fixed=5, **options)


@bubble_kwargs(target)
def indirect(data, *args, **kwargs):
    return intermediary(target, data, *args, **kwargs)


@bubble_kwargs(middle, target)
def multiple_targets(data, **kwargs):
    return intermediary(target, data, **kwargs)


@bubble_kwargs(target, middle)
def reversed_targets(data, **kwargs):
    return intermediary(target, data, **kwargs)


@bubble_kwargs(target)
def direct(data, **options):
    return target(data, alpha=9, **options)


def recursive(callback, data, depth=0, **options):
    if depth:
        return recursive(callback, data, depth=depth - 1, **options)
    return callback(data, **options)


@bubble_kwargs(target)
def through_recursion(data, **kwargs):
    return recursive(callback=target, data=data, **kwargs)


def required_target(data, *, required):
    return data, required


@bubble_kwargs(required_target)
def required_wrapper(data, **kwargs):
    return required_target(data, **kwargs)


class BubbleKwargsTests(unittest.TestCase):
    def test_distance_help_shows_forwarded_options(self):
        params = inspect.signature(distances).parameters
        self.assertTrue({'affine', 'dim', 'tol'} <= params.keys())
        help_text = pydoc.render_doc(distances, renderer=pydoc.plaintext)
        for name in ('affine', 'dim', 'tol'):
            self.assertIn(name, help_text)

    def test_dice_names_intermediary_explicitly(self):
        self.assertIn('dim', inspect.signature(dice).parameters)

    def test_multilevel_callback_and_fixed_options(self):
        params = inspect.signature(indirect).parameters
        self.assertTrue({'alpha', 'beta'} <= params.keys())
        self.assertNotIn('scale', params)
        self.assertNotIn('fixed', params)
        self.assertEqual(params['args'].kind, inspect.Parameter.VAR_POSITIONAL)
        self.assertEqual(params['alpha'].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual(indirect(1, alpha=6, beta=7, scale=8), (1, 6, 7))

    def test_multiple_targets_include_only_named_options_in_either_order(self):
        for wrapper in (multiple_targets, reversed_targets):
            with self.subTest(wrapper=wrapper.__name__):
                params = inspect.signature(wrapper).parameters
                self.assertTrue({'alpha', 'beta', 'scale'} <= params.keys())
                self.assertNotIn('fixed', params)
                self.assertEqual(wrapper(1, alpha=6, beta=7, scale=8), (1, 6, 7))

    def test_direct_call_and_nonstandard_kwargs_name(self):
        params = inspect.signature(direct).parameters
        self.assertIn('beta', params)
        self.assertNotIn('alpha', params)
        self.assertEqual(direct(1, beta=8), (1, 9, 8))

    def test_recursive_call_chain_and_keyword_callback(self):
        params = inspect.signature(through_recursion).parameters
        self.assertTrue({'alpha', 'beta'} <= params.keys())
        self.assertNotIn('depth', params)
        self.assertEqual(through_recursion(1, depth=2, beta=8), (1, 1, 8))

    def test_required_keyword_only_option(self):
        param = inspect.signature(required_wrapper).parameters['required']
        self.assertEqual(param.kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual(param.default, inspect.Parameter.empty)
        self.assertEqual(required_wrapper(1, required=2), (1, 2))

    def test_existing_conversion_and_transform_signatures(self):
        self.assertIn('dtype', inspect.signature(to_list).parameters)
        crop_params = inspect.signature(crop).parameters
        self.assertIn('dim', crop_params)
        self.assertNotIn('allow_signal', crop_params)
        self.assertEqual(crop_params['args'].kind, inspect.Parameter.VAR_POSITIONAL)
        self.assertIn('dim', inspect.signature(minmax).parameters)
        self.assertNotIn('signal_combine_channels', inspect.signature(minmax).parameters)

    def test_all_channel_wrappers_expose_dispatcher_options(self):
        groups = (
            (metrics, ('centroid_error', 'dice', 'distances', 'kll', 'mse', 'ncc', 'ssim', 'cnr'), 'dim'),
            (transforms, ('centre_crop', 'crop', 'crop_or_pad', 'hist_eq', 'minmax',
                          'one_hot_decode', 'one_hot_encode', 'pad', 'resample',
                          'sample', 'standardise', 'window', 'transpose'), 'dim'),
            (geometry, ('centre_of_mass', 'diameter', 'foreground_fov', 'foreground_fov_centre',
                        'foreground_fov_width', 'volume'), 'combine_channels'),
        )
        for module, names, option in groups:
            for name in names:
                with self.subTest(function=name):
                    self.assertIn(option, inspect.signature(getattr(module, name)).parameters)

    def test_geometry_wrappers_expose_spatial_affine(self):
        names = ('centre_of_mass', 'diameter', 'foreground_fov', 'foreground_fov_centre',
                 'foreground_fov_width', 'volume', 'fov', 'fov_centre', 'fov_width')
        for name in names:
            with self.subTest(function=name):
                self.assertIn('affine', inspect.signature(getattr(geometry, name)).parameters)

    def test_geometry_affine_forwarding_and_dim_alias(self):
        labels = np.ones((2, 2), dtype=bool)
        affine = np.diag([2.0, 3.0, 1.0])
        self.assertEqual(geometry.volume(labels, dim=2, affine=affine), 24.0)
        self.assertEqual(geometry.volume(labels, d=2, affine=affine), 24.0)
        np.testing.assert_array_equal(geometry.foreground_fov_width(labels, dim=2, affine=affine), [3, 4])
        np.testing.assert_array_equal(geometry.fov_width(np.array([2, 2]), affine=affine), [2, 3])


if __name__ == '__main__':
    unittest.main()
