# Validation performed

Date: 2026-12-22. Runtime: existing project `.venv`, Python 3.13.9, scikit-learn 1.10.0.

## Automated checks

- Eight unittest tests pass, including positive neutral-loss calculations checked against independent pair enumeration, negative-ion peak selection, float32 normalization, scan ties, annotations, mapping and pipeline exports.
- CLI `--version` prints `2.0.0`.
- Built `dist/iodofinder-2.0.0-py3-none-any.whl` successfully with the base Anaconda build tools. The existing `.venv` lacks setuptools; the supplied new environment explicitly includes setuptools and wheel.
- The CLI detects the incompatible supplied negative model before scanning raw files, exits with status 1 and explains the required environment.
- The pipeline output test uses a deterministic test classifier, not the supplied trained model.

## Real negative-mode raw-data regression

Command: `python tests/validate_local_demo.py` after installation.

Both local demo mzML files (approximately 985 MB combined) were read. The refactored streaming matcher and spectral features were compared against an independent batch execution of the original precursor/RT selection, filtering, normalization and negative-ion extraction rules on the same data and explicit sample mapping.

| Check | Result |
|---|---|
| Features | 1,940 |
| Selected sample indices | Match |
| Features with usable MS2 | 776; match |
| Features with iodine fragment | 55; match |
| Negative model input values | Match within 1e-12 absolute/relative tolerance |

Raw intensity float32 precision is preserved, avoiding small numerical changes introduced by promotion to float64. The machine-readable report is written to `results/validation/demo-regression.json`.

The pre-existing demo CSV reports 122 features with MS2 and 1 iodine fragment. Its MS2 presence flags differ in 690 rows from the current raw data under the documented rules. That export does not record the settings, sample-to-file mapping or source-file provenance that produced it, so it is not treated as an authoritative regression baseline. No claim is made about the reason for that discrepancy.

## Remaining validation

Full end-to-end prediction parity using the supplied models has **not** been established. The negative model was saved with scikit-learn 1.5.1 and cannot load in the existing 1.10.0 environment. `environment.yml` specifies a separate Python 3.11 environment with scikit-learn 1.5.1; that environment has not been installed or exercised here. Neither original models nor the existing environment were modified.

Positive-mode feature calculations and annotations have synthetic regression coverage, but no real positive-mode prediction regression was run. The mzXML reader has no local real-file validation. Model accuracy, calibration and scientific interpretation are outside the claims of this refactoring.
