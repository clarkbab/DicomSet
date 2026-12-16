import ast
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from dicomset.nifti.utils import load
from dicomset.utils.conversion import to_numpy
from dicomset.utils.geometry import volume
from dicomset.utils.metrics import dice


class PublicAliasTests(unittest.TestCase):
    def test_numeric_and_metric_aliases(self):
        np.testing.assert_array_equal(to_numpy([1, 2], d=np.float32), np.array([1, 2], dtype=np.float32))
        labels = np.ones((2, 2), dtype=bool)
        self.assertEqual(volume(labels, a=np.diag([2.0, 3.0, 1.0]), d=2), 24.0)
        self.assertEqual(dice(labels, labels, d=2), 1.0)

    def test_registration_study_and_series_aliases(self):
        with patch.object(load, 'NiftiDataset') as dataset, patch.object(load, 'load_nifti') as load_nifti:
            dataset.return_value.path = 'dataset'
            load.load_registered_image(
                'dataset', 'fixed-patient', 'model', 'ct',
                fs='fixed-study', fss='fixed-series',
                mp='moving-patient', ms='moving-study', mss='moving-series',
            )
        path = Path(load_nifti.call_args.args[0])
        self.assertIn('fixed-study', path.parts)
        self.assertIn('fixed-series', path.parts)
        self.assertIn('moving-patient', path.parts)
        self.assertIn('moving-study', path.parts)
        self.assertIn('moving-series', path.parts)

    def test_alias_decorators_have_no_conflicting_mappings(self):
        package = Path(__file__).resolve().parents[1] / 'dicomset'
        for path in package.rglob('*.py'):
            tree = ast.parse(path.read_text(encoding='utf-8-sig'))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for decorator in node.decorator_list:
                    if not (isinstance(decorator, ast.Call) and
                            isinstance(decorator.func, ast.Name) and
                            decorator.func.id == 'alias_kwargs'):
                        continue
                    aliases = {}
                    for entry in decorator.args:
                        names, target = ast.literal_eval(entry)
                        if isinstance(names, str):
                            names = (names,)
                        for name in names:
                            with self.subTest(path=path, function=node.name, alias=name):
                                self.assertNotIn(name, aliases)
                                aliases[name] = target
                    for name, target in aliases.items():
                        with self.subTest(path=path, function=node.name, alias=name):
                            self.assertTrue(target not in aliases or aliases[target] == target)


if __name__ == '__main__':
    unittest.main()
