import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class PlotDataframeStatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dicomset import config

        with tempfile.TemporaryDirectory() as data_dir:
            with patch.object(config, 'data', data_dir):
                from dicomset.utils.plotting import plot_dataframe
        cls.plot_dataframe = staticmethod(plot_dataframe)

    def setUp(self):
        self.fig, self.ax = plt.subplots()
        self.addCleanup(plt.close, self.fig)

    def test_missing_pairs_between_x_values(self):
        data = pd.DataFrame({
            'group': ['A', 'A', 'B', 'B'],
            'subject': ['both', 'left_only', 'both', 'right_only'],
            'value': [1., 2., 3., 4.],
        })

        with self.assertRaises(ValueError) as error:
            self.plot_dataframe(data, x='group', y='value', ax=self.ax,
                                show_stats=True, stats_pairs_index='subject')

        message = str(error.exception)
        self.assertIn("groups: 'A, B'", message)
        self.assertIn("when pairing values by ['subject']; missing or NaN values", message)
        self.assertIn("'A': ['right_only']", message)
        self.assertIn("'B': ['left_only']", message)

    def test_missing_pairs_between_hues_with_multiple_index_columns(self):
        data = pd.DataFrame({
            'region': ['R1'] * 4,
            'group': ['A', 'A', 'B', 'B'],
            'subject': ['both', 'left_only', 'both', 'right_only'],
            'visit': [1, 2, 1, 3],
            'value': [np.nan, 2., 3., 4.],
        })

        with self.assertRaises(ValueError) as error:
            self.plot_dataframe(data, x='region', y='value', hue='group', ax=self.ax,
                                show_stats=True, stats_pairs_index=['subject', 'visit'])

        message = str(error.exception)
        self.assertIn("region: R1, groups: 'A, B'", message)
        self.assertIn("when pairing values by ['subject', 'visit']; missing or NaN values", message)
        self.assertIn("'A': [('both', 1), ('right_only', 3)]", message)
        self.assertIn("'B': [('left_only', 2)]", message)

    def test_unpaired_test_allows_missing_pairs(self):
        data = pd.DataFrame({
            'group': ['A', 'A', 'B', 'B'],
            'subject': ['both', 'left_only', 'both', 'right_only'],
            'value': [1., 2., 3., 4.],
        })

        with patch.object(matplotlib.figure.Figure, 'show'):
            try:
                self.plot_dataframe(data, x='group', y='value', show_stats=True,
                                    stats_pairs_index='subject', stats_paired=False)
            finally:
                plt.close(plt.gcf())

    def test_paired_test_accepts_matching_samples(self):
        data = pd.DataFrame({
            'region': ['R1'] * 6,
            'group': ['A', 'A', 'A', 'B', 'B', 'B'],
            'subject': ['one', 'two', 'three'] * 2,
            'value': [1., 2., 3., 2., 4., 6.],
        })

        with patch.object(matplotlib.figure.Figure, 'show'):
            for hue in (None, 'group'):
                with self.subTest(hue=hue):
                    try:
                        self.plot_dataframe(
                            data, x='group' if hue is None else 'region', y='value',
                            hue=hue, show_stats=True, stats_pairs_index='subject',
                            stats_normality=True,
                        )
                    finally:
                        plt.close(plt.gcf())


if __name__ == '__main__':
    unittest.main()
