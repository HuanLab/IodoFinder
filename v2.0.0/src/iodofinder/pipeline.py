"""Orchestrate a run; reusable independently of the command-line interface."""
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform
from . import __version__
from .annotation import annotate
from .features import extract, model_features, serialize
from .io import read_inputs
from .prediction import load_model
from .spectra import match_spectra

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunResult:
    predictions: Path
    iodine_features: Path
    summary: Path


def run(config):
    table, samples = read_inputs(config)
    model = load_model(config.model, config.mode)
    output = config.output_directory
    targets = [output / name for name in ("predictions.csv", "iodine_features.csv", "run_summary.json")]
    if any(path.exists() for path in targets):
        raise ValueError("Output files already exist; choose a new output_directory")
    if any(path.resolve() in {config.feature_table.resolve(), config.model.resolve(), *(p.resolve() for _, p in samples)} for path in targets):
        raise ValueError("Output paths overlap input files")
    table["ms2_mz"], table["ms2_int"] = "", ""
    for column in model_features(config.mode):
        table[column] = 0.0
    if config.mode == "N":
        table["I_containing"] = 0  # retained legacy output column
    else:
        table["loss_I3_num"] = 0
    for sample_index, (sample, path) in enumerate(samples):
        rows = table.loc[table.highest_sample_num == sample_index]
        logger.info("Processing %s (%d selected features): %s", sample, len(rows), path)
        if rows.empty:
            continue
        for row, spectrum in match_spectra(rows, path, config).items():
            if not spectrum.mz.size:
                continue
            table.at[row, "ms2_mz"] = serialize(spectrum.mz, 4)
            table.at[row, "ms2_int"] = serialize(spectrum.intensity, 2)
            values = extract(spectrum.mz, spectrum.intensity, float(table.at[row, "mz"]),
                             config.mode, config.fragment_tolerance_da)
            for column, value in values.items():
                table.at[row, column] = value
    table["prediction"] = model.predict(table[model_features(config.mode)])
    iodine = annotate(table, config)
    summary = {
        "version": __version__, "config": asdict(config),
        "samples": [{"sample": sample, "file": str(path)} for sample, path in samples],
        "counts": {"features": len(table), "with_ms2": int(table.ms2_mz.ne("").sum()),
                   "iodine_features": len(iodine), "isotopes": int(iodine.isotopes.ne("").sum()),
                   "adducts": int(iodine.adduct.ne("").sum())},
        "environment": {"python": platform.python_version(), **{name: version(name) for name in
                        ("numpy", "pandas", "pyteomics", "psims", "scikit-learn", "joblib")}},
    }
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(targets[0], index=False)
    iodine.to_csv(targets[1], index=False)
    targets[2].write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    logger.info("Completed: %s", summary["counts"])
    return RunResult(*targets)
