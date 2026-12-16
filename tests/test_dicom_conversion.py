import importlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd


conversion = importlib.import_module('dicomset.dicom.utils.conversion')
COLS = [
    'dataset', 'patient-id', 'study-id', 'series-id', 'modality',
    'dicom-dataset', 'dicom-patient-id', 'dicom-study-id',
    'dicom-series-id', 'dicom-modality',
]


def index_row(patient_id, modality='ct', series_id='old'):
    return [
        'dest', patient_id, 'study', series_id, modality,
        'source', patient_id, 'study', series_id,
        'rtstruct' if modality == 'regions' else modality,
    ]


class DicomConversionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dest = self.root / 'dest'
        self.source = self.root / 'source'
        self.dest.mkdir()
        self.source.mkdir()
        self.index_path = self.dest / 'index.csv'

        self.dataset = MagicMock()
        self.dataset.path = str(self.source)
        self.dataset.list_patients.return_value = ['001', '002', '003']
        self.patient = self.dataset.patient.return_value
        self.patient.list_studies.return_value = ['study']
        self.study = self.patient.study.return_value
        self.study.list_ct_series.return_value = ['new']

        patches = {
            'DicomDataset': MagicMock(return_value=self.dataset),
            'create_nifti_dataset': MagicMock(return_value=MagicMock(path=str(self.dest))),
            'StructMap': MagicMock(),
            'save_nifti': MagicMock(),
            'save_csv': lambda data, path: data.to_csv(path, index=False),
            'logger': MagicMock(),
            'tqdm': lambda iterable: iterable,
        }
        patches['StructMap'].load.return_value = None
        self.save_nifti = patches['save_nifti']
        for name, replacement in patches.items():
            patcher = patch.object(conversion, name, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)

    def convert(self, **kwargs):
        options = dict(
            dest_dataset='dest', anonymise_patients=False,
            anonymise_studies=False, anonymise_ct=False,
            convert_mr=False, convert_dose=False,
            convert_landmarks=False, convert_regions=False,
            recreate_patient_ids='002',
        )
        options.update(kwargs)
        conversion.convert_to_nifti('source', **options)
        return pd.read_csv(self.index_path, dtype=str)

    def write_index(self, rows):
        pd.DataFrame(rows, columns=COLS).to_csv(self.index_path, index=False)

    def test_partial_conversion_preserves_other_patients_without_inspection(self):
        retained = [index_row('001', 'regions'), index_row('003', 'dose')]
        self.write_index(retained + [index_row('002')])

        result = self.convert()

        self.dataset.patient.assert_called_once_with('002')
        self.save_nifti.assert_called_once()
        pd.testing.assert_frame_equal(
            result[result['patient-id'] != '002'].reset_index(drop=True),
            pd.DataFrame(retained, columns=COLS),
        )
        selected = result[result['patient-id'] == '002']
        self.assertEqual(selected['series-id'].tolist(), ['new'])

    def test_missing_index_only_inspects_selected_patient(self):
        result = self.convert()
        self.dataset.patient.assert_called_once_with('002')
        self.assertEqual(result['patient-id'].tolist(), ['002'])

    def test_patient_filter_preserves_entries_outside_loaded_patients(self):
        self.write_index([index_row('001'), index_row('002'), index_row('003')])
        self.dataset.list_patients.return_value = ['002']
        result = self.convert(patient_ids='002', recreate_patient_ids='all')
        self.dataset.patient.assert_called_once_with('002')
        self.assertEqual(result['patient-id'].tolist(), ['001', '002', '003'])

    def test_full_conversion_rebuilds_selected_entries(self):
        self.write_index([index_row('001'), index_row('002'), index_row('003')])
        result = self.convert(recreate_patient_ids='all')
        self.assertEqual(self.dataset.patient.call_count, 3)
        self.assertEqual(result['series-id'].tolist(), ['new', 'new', 'new'])

    def test_recreate_does_not_retain_old_index_entries(self):
        self.write_index([index_row('001'), index_row('002'), index_row('003')])
        result = self.convert(recreate=True)
        self.assertEqual(result['patient-id'].tolist(), ['002'])
        self.assertEqual(result['series-id'].tolist(), ['new'])

    def test_existing_selected_output_is_reindexed_without_rewriting(self):
        output = self.dest / 'data' / 'patients' / '002' / 'study' / 'ct' / 'new.nii.gz'
        output.parent.mkdir(parents=True)
        output.touch()
        self.write_index([index_row('001'), index_row('002')])
        result = self.convert()
        self.save_nifti.assert_not_called()
        self.assertEqual(result['patient-id'].tolist(), ['001', '002'])
        self.assertEqual(result['series-id'].tolist(), ['old', 'new'])

    def test_selected_patient_with_no_series_removes_stale_entries(self):
        self.write_index([index_row('002')])
        self.patient.list_studies.return_value = []
        result = self.convert()
        self.assertTrue(result.empty)
        self.assertEqual(result.columns.tolist(), COLS)

    def test_changed_anonymised_mapping_rejects_index_reuse(self):
        row = index_row('pat_0')
        row[6] = '002'
        self.write_index([row])
        original = self.index_path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'Patient ID mappings have changed'):
            self.convert(anonymise_patients=True, recreate_patient_ids='pat_1')
        self.dataset.patient.assert_not_called()
        self.assertEqual(self.index_path.read_bytes(), original)

    def test_custom_patient_order_keeps_anonymised_mapping(self):
        self.dataset.list_patients.return_value = ['003', '002', '001']
        result = self.convert(
            anonymise_patients=True, recreate_patient_ids=['pat_2', 'pat_0'],
        )
        self.assertEqual(
            [call.args[0] for call in self.dataset.patient.call_args_list],
            ['003', '001'],
        )
        self.assertEqual(result['patient-id'].tolist(), ['pat_0', 'pat_2'])
        self.assertEqual(result['dicom-patient-id'].tolist(), ['003', '001'])


if __name__ == '__main__':
    unittest.main()
