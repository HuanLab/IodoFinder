# Code review and migration

Reviewed the upstream `main/IodoFinder.py`, upstream README and local `IodoFinder_runsamples.py` on 2026-12-22. The upstream script combines configuration, file I/O, scan assignment, spectral processing, prediction, annotation and exports at module scope. Importing it runs an entire analysis. The local copy adds machine-specific paths and debug output but has the same main algorithms.

## Preserved scientific rules

- Select the first maximum-intensity sample per feature.
- Precursor tolerance 10 ppm, RT tolerance 0.2 minutes, nearest RT selection.
- Keep raw intensities strictly greater than 5; normalize to 100; keep relative intensity at least 0.5.
- Negative mode: iodine ion at 126.905022 Da, highest-intensity matching fragment, tolerance 0.01 Da.
- Positive mode: I, HI, I2, CHIN and CHIO loss masses and the same 25-feature ordering; add a missing precursor at intensity 10 within a 20 ppm presence check. I3 count remains an auxiliary output only.
- Predict all rows, including rows with zero spectral features, as the original does.
- Annotate only prediction=1 rows, using 0.05 minute and 20 ppm windows.
- Keep legacy isotope label text, including the ambiguous `M+2` label shared by carbon/chlorine relationships, for output compatibility.

## Intentional changes

- Explicit sample names or a mapping CSV replace filesystem-order matching. Previously, an unnoticed ordering mismatch could assign spectra from the wrong sample.
- Stream each raw file once and retain only the best spectrum per selected feature. This removes repeated file opens, unused MS1 arrays and index-dependent access. Memory scales with selected feature spectra; matching CPU remains proportional to scans times selected features.
- Scalar assignments and initialized floating-point columns replace array-to-cell assignments, integer dtype warnings and chained pandas indexing.
- The positive `[2M+NH4]+` rule now uses `2 * precursor_mz + 16.01927`. The legacy code incorrectly uses `precursor_mz + 16.01927` for this label. This correction affects annotations only, not model predictions.
- Convert declared second-based scan times to minutes, fail on unsupported units and malformed MS2 scans.
- Validate input shape, finite numbers, IDs, mappings, tolerances and model feature schema before lengthy processing.
- Portable configurations, logging, stable output filenames, no implicit overwrite, index-free CSVs and a provenance summary replace global settings and count-based filenames.
- No global NumPy display settings or processing side effects on package import.

## Model compatibility

The local negative pickle identifies scikit-learn 1.5.1 and fails under scikit-learn 1.10.0 (`Tree.__cinit__` argument mismatch). A separate Python 3.11 environment is supplied to avoid modifying the existing environment. The positive artifact also needs validation in its original compatible environment. No model parameters were changed.

## Validation scope

Unit tests cover independent neutral-loss pair enumeration, filtering boundaries, negative-ion selection, first-scan ties, empty spectra, RT conversion, annotations including the corrected dimer, real CSV column ordering, mapping errors, output production and overwrite protection. Local raw-data regression results are recorded in VALIDATION.md. Full legacy-model prediction parity requires the compatible model environment; unit tests alone cannot establish biological accuracy. mzXML is implemented but has no local real-file fixture.
