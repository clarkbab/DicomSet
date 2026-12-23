# DicomSet

Set `DS_ROOT` to an existing directory before importing DicomSet, or call
`dicomset.config.set_root(path)` before accessing datasets or files. DicomSet creates
`datasets` and `files` directories under the configured root. Accessing
`config.datasets` or `config.files` without a configured root raises a
`RuntimeError`.

For NIfTI region and landmark series, the reference CT is the CT with the
same series ID when available. Otherwise, DicomSet uses the existing default
CT selection; if there are multiple CT series, that fallback logs a warning.
Reference dose selection is unchanged.

Partial DICOM-to-NIfTI conversion reuses existing `index.csv` entries for
unselected patients and only inspects selected patients' studies and series.
Entries for selected patients are regenerated. If no index exists, only the
selected patients are indexed. Retained entries assume their files and ID
mappings are unchanged; use a full conversion with `recreate=True` after
changing anonymised ID ordering or to discard stale entries.

For DICOM CT series, the `ct.inconsistent-z-spacing.allow` index policy also
controls loading. When enabled, slices are snapped to the nearest position on
a regular grid spanning the minimum and maximum slice positions, using the most
frequent positive slice spacing. Empty grid positions are filled with -1024 HU.
If slices overlap, only the slice closest to the grid position is retained
(ties retain the lower-z slice). Warnings report displacement and discarded
slices. This is a lossy approximation, not interpolation: resulting slice
positions can differ from the original DICOM positions. When disabled, off-grid
or overlapping slices are rejected.

DICOM indexing accepts a custom policy file named `custom-policy.yaml`,
`custom_policy.yml`, or `custompolicy.yaml` (case-insensitive). The custom
policy is merged with the defaults when the index policy is created or recreated.

Signal transforms accept pandas Series and DataFrames as well as arrays. Pandas
inputs are converted to NumPy and return arrays without index or column metadata.
For a DataFrame representing multiple signals, each row is a channel; specify
`dim=1`. Tensor inputs retain tensor outputs.

## TotalSegmentator

Install the optional `pred-seg` dependencies and ensure the `TotalSegmentator`
command is available. `dicomset.utils.create_totalseg_predictions(filepaths)`
accepts a NIfTI or NRRD image, a list of images, or a directory of images.
Images are segmented independently; multiple images write masks to separate
image-named subfolders. It also accepts a list or directory of DICOM CT slices,
which must belong to one series and are segmented as one 3D image. Directory
scans are non-recursive and mixed image/DICOM inputs are rejected.

Masks are written alongside the input by default; DICOM files in different
directories require `output_dir`. Pass `output_dir` to choose another folder,
`task_regions` to select tasks and structures, or `overwrite=False` to reject
existing masks. The default is all regions of the `total` task.

`dicomset.nifti.utils.create_totalseg_predictions(dataset)` processes selected
patients, studies, and CT series. It saves predictions under
`data/predictions/segmentation/<patient>/<study>/<series>/totalseg` by default;
set `save_as_labels=True` to additionally save masks as region labels, or
`save_as_predictions=False` to save only labels. The `regions_series_ids`
argument can select different destination series IDs. Both functions return the
paths written, and retain the input image's spatial geometry.

## CT projections

`dicomset.utils.create_projections` creates CTorch forward projections from
a 3D CT volume in Hounsfield units and optional label channels. Install CTorch
and a CUDA-enabled PyTorch environment separately. The volume affine must be
axis-aligned with positive spacing. Array inputs are normalized with
`to_numpy`, and results are NumPy arrays. `labels_output` selects boolean
ray-intersection masks or attenuation-weighted density projections.
`dicomset.utils.fill_background` exposes the CT background replacement used by
the projection utility for NumPy arrays.

# Tenets

## Referencing objects by ID.
Don't make people write 'pat_id' etc. in the API, it's kind of redundant.

How do we refer to patients/studies/series/regions/landmarks/etc. in the code? Do we use pat_id or pat, region or region?
'_id' seems a bit pointless, also why don't we say 'dataset_id'. Maybe just set.list_patients(patient_id='PMCC_ReIrrad_L01') for example.
Or plot_patient('PMCC-REIRRAD', 'PMCC_ReIrrad_L01', landmark='all').

For instances where a function API takes data as well (e.g. plot_image takes landmarks (IDs), plus landmarks data) the data should be referenced explicitly, (landmarks_data=), whilst the landmark IDs are implicity (landmark=). This is primarily because we don't often pass data around but we always pass around IDs.

## Referencing regions/landmarks.
As method args: Do we use singular or plural? In cases where both singular/plural objects are accepted, e.g. plot_patient(dataset, pat_id) accepts single/multiple patients, we use the singular. Use the plural only in cases where the singular is not accepted, i.e. only List[RegionID] is supported.

As method names and variable names:
When referring to regions/landmarks series or data this is a special case as the series contains multiple regions or landmarks, whereas a CT series will only contain one CT image. Therefore, we use something like 'study.regions/landmarks_series()' and 'study.regions/landmarks_data()'. For 'has_landmarks' - this could refer to the presence of a landmarks series, whist 'has_landmark' refers to the presence of a particular landmark ID.

# Plotting

## Simplified API
I think the base plotting unit should be a plot_series method that plots a CT/MR/etc. image with optional
overlaid regions and landmarks. We could build this from the plot_image code.

Plot_patients should build on this by loading the appropriate series and using the series plotting code.

## How do we deal with expansion of patients/studies and series?

- Patients are expanded down the rows - easy!
- Studies and series are expanded along the columns, grouped by studies.

How do we add 'landmark_series'? What's our current use case?
I have 3 studies (moving, fixed, fixed) and I'd like to show different landmark series for each of them.
So passing landmark_series=[series_1, series_1, series_2] should choose series_2 for the second fixed image.
When we pass 'series' it refers to the image series for each study.
- One study, multiple series IDs, the series IDs are assumed to belong to the single study.
- Multiple studies, one series ID, the series is assumed to belong to each study.
- Multiple studies, multiple series IDs, the the number of studies and series IDs should match.
We want the same behaviour for 'landmark_series'.
- One study, multiple image series, landmark series are split over image series.
- Multiple studies, one image series, landmark series are split over image series of different studies.
- Multiple... landmark series are split over

## Should we allow plotting of predictions?

- This could perhaps be a separate codebase.
- We also should just allow propagation of predictions to the main codebase. These would become new series
that can be referenced in the normal patient plotting code.

## Do we need to reference series IDs for registration?

- Currently the file structure only goes down to study IDs, but we could be registering different series within
the same study. Very common, CT and MR registration.
- Should we provide series ID shortcuts? This is very useful for any API that we'll call regularly, e.g. loading registration data,
or plotting, but not necessary for the depths of the code base - just pass everything as args not kwargs.

## Small ideas

- There's a definite difference between what you call a variable in a method argument and what might be best in the code body. For example,
you might want to shorten something for the API for ease of use (e.g. pat, study), whereas pat_id/study_id allows you to differentiate 
between IDs and objects in the code base. Same thing for pat in the API and fixed_pat in the codebase.
