import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from dicomset import config
from dicomset.utils.args import resolve_filepath


class ConfigTests(unittest.TestCase):
    def test_unset_environment_root_at_import(self):
        env = os.environ.copy()
        env.pop('DS_ROOT', None)
        for name in ('datasets', 'files'):
            with self.subTest(name=name):
                result = subprocess.run(
                    [sys.executable, '-c',
                     "import os; from dicomset import config; "
                     f"os.path.join(config.{name}, 'example')"],
                    capture_output=True, text=True, env=env,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('RuntimeError: DicomSet root is not set.', result.stderr)
                self.assertIn('DS_ROOT', result.stderr)
                self.assertIn('set_root', result.stderr)

    def test_root_dependent_paths_require_root(self):
        with patch.object(config, 'root', None):
            for name in ('datasets', 'files'):
                with self.subTest(name=name):
                    with self.assertRaisesRegex(RuntimeError, r'DS_ROOT.*set_root'):
                        os.path.join(getattr(config, name), 'example')
                    with self.assertRaisesRegex(RuntimeError, r'DS_ROOT.*set_root'):
                        exec(f'from dicomset.config import {name}')
            for prefix in ('d', 'dataset', 'datasets', 'f', 'file', 'files'):
                with self.subTest(prefix=prefix):
                    with self.assertRaisesRegex(RuntimeError, r'DS_ROOT.*set_root'):
                        resolve_filepath(f'{prefix}:example')

    def test_set_root_updates_paths_and_creates_directories(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            with patch.object(config, 'root', None):
                for root in (first, second):
                    config.set_root(root)
                    self.assertEqual(config.datasets, os.path.join(root, 'datasets'))
                    self.assertEqual(config.files, os.path.join(root, 'files'))
                    self.assertTrue(Path(config.datasets).is_dir())
                    self.assertTrue(Path(config.files).is_dir())
                    self.assertEqual(resolve_filepath('f:example'), os.path.join(root, 'files', 'example'))
                    self.assertEqual(resolve_filepath('d:example'), os.path.join(root, 'datasets', 'example'))

    def test_environment_root_initializes_paths(self):
        with tempfile.TemporaryDirectory() as root:
            env = dict(os.environ, DS_ROOT=root)
            result = subprocess.run(
                [sys.executable, '-c',
                 'from dicomset import config; print(config.datasets); print(config.files)'],
                capture_output=True, text=True, env=env, check=True,
            )
            self.assertEqual(result.stdout.splitlines(), [
                os.path.join(root, 'datasets'),
                os.path.join(root, 'files'),
            ])
            self.assertTrue(Path(root, 'datasets').is_dir())
            self.assertTrue(Path(root, 'files').is_dir())

    def test_unknown_attribute_raises_attribute_error(self):
        with self.assertRaises(AttributeError):
            getattr(config, 'not_a_config_attribute')


if __name__ == '__main__':
    unittest.main()
