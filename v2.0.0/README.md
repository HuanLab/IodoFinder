# IodoFinder 2.0.0

A modular implementation of the [HuanLab IodoFinder workflow](https://github.com/HuanLab/IodoFinder), retaining the existing trained-model feature definitions for negative and positive ionization. All new source, configuration, documentation and results live under this directory. Both trained models are included in `models/`; raw data remains external.

## Layout

```text
v2.0.0/
  pyproject.toml          Package metadata, dependencies and CLI
  environment.yml        Environment for the supplied legacy models
  examples/              Portable JSON configs and sample-map example
  models/                Supplied negative- and positive-mode trained models
  src/iodofinder/
    config.py            Configuration validation
    io.py                Feature CSV validation and sample mapping
    spectra.py           Streaming mzML/mzXML and scan matching
    features.py          Peak filtering and model feature extraction
    prediction.py        Model loading and feature schema checks
    annotation.py        Isotope and adduct flags
    pipeline.py          Run orchestration and output writing
    cli.py               Command-line interface
  tests/                 Scientific regression and pipeline tests
  docs/                  Review findings and migration notes
  results/               Generated output (ignored by Git)
```

## Install on Windows

Open a terminal in the cloned repository's root folder. Use Anaconda Prompt, or PowerShell with Conda initialized, and run:

```powershell
cd v2.0.0
conda env create -f environment.yml
conda activate iodofinder-v2
python -m pip install --no-deps --no-build-isolation -e .
```

If `conda` is unavailable in PowerShell, use Anaconda Prompt. Run these commands in the terminal, not the Python `>>>` prompt. Select the `iodofinder-v2` Python interpreter in VS Code.

The supplied negative model reports scikit-learn **1.5.1**. It fails to deserialize under the existing Python 3.13 / scikit-learn 1.10 environment. Use Python 3.11 with the environment above for these artifacts. Do not upgrade scikit-learn independently of a serialized model; newly trained models should record their training dependencies. Load only trusted model files: joblib/pickle loading can execute code.

For newly trained models compatible with your current Python environment, install the package normally with `python -m pip install -e .`.

## Run

From `v2.0.0`:

```powershell
python -m iodofinder --config examples/hilic-negative.json
```

Or run the included local demo:

```powershell
python -m iodofinder --config examples/demo.json
```

Paths in JSON resolve relative to the JSON file, independent of your working directory. For positive ionization, change `mode` to `P` and `model` to `../models/positive_model_on_all_train.pkl` in an example config, and select positive-mode input data. Every run requires a fresh output directory to avoid overwriting results. `--debug` includes exception tracebacks.

### Input contract

The first three CSV columns must be `featureID`, `mz`, `rt`, in any order. All remaining columns must be sample intensities, with finite nonnegative values. m/z must be positive, RT is in **minutes**, and feature IDs must be unique. Extra metadata columns must be removed before analysis.

Intensity column names must match raw-file stems exactly, for example `HA_1` maps to `HA_1.mzML`. For other naming conventions, add `"sample_map": "sample-map.csv"` to the JSON and provide a CSV with exactly `sample,file` columns. File paths in that map resolve relative to `raw_directory`. The order of raw files on disk is never used as a sample identifier. Each sample needs a distinct existing raw file. Both mzML and mzXML readers are implemented; mzML is the format exercised with the local demo.

The highest-intensity sample supplies each feature's spectrum. Ties select the first intensity column. Matching uses precursor mass within 10 ppm and RT within 0.2 minutes by default, then chooses the closest RT; equal-distance scans retain the first encountered scan. There is no fallback to a different sample or scan if the selected spectrum filters to empty. Raw scan RT units in seconds are converted to minutes.

### Outputs

- `predictions.csv`: every input feature, selected sample index, filtered spectrum, extracted model features and prediction.
- `iodine_features.csv`: predictions equal to 1, sorted by m/z, with isotope/adduct relationship flags. Flags are annotations; rows are not removed automatically.
- `run_summary.json`: counts, resolved config, sample mapping and runtime package versions.

CSV files omit the unused pandas index column present in legacy exports. Spectrum strings are rounded to four m/z decimals and two intensity decimals; model features use full precision.

## Python API

```python
from pathlib import Path
from iodofinder.config import RunConfig
from iodofinder.pipeline import run

result = run(RunConfig.from_json(Path("examples/demo.json")))
print(result.predictions)
```

## Tests

```powershell
python -m unittest discover -s tests -v
```

See [review and migration notes](docs/MIGRATION.md) for preserved rules, deliberate corrections and validation limits. This refactoring does not retrain models or establish new detection accuracy.

## Attribution

Based on HuanLab/IodoFinder by Tingting Zhao and collaborators. Cite Zhao et al., *IodoFinder: Machine Learning-Guided Recognition of Iodinated Chemicals in Nontargeted LC-MS/MS Analysis*, Environmental Science & Technology (2025), DOI: 10.1021/acs.est.4c12698. The upstream repository identifies its license as MIT; retain its license and attribution when redistributing upstream artifacts.
