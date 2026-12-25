"""Input validation and unambiguous intensity-column to raw-file mapping."""
from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED = ["featureID", "mz", "rt"]


def read_inputs(config):
    table = pd.read_csv(config.feature_table)
    if set(table.columns[:3]) != set(REQUIRED) or len(table.columns) < 4:
        raise ValueError("Feature CSV must start with featureID, mz, rt (in any order), followed only by sample intensities")
    if table.empty or table.featureID.isna().any() or table.featureID.duplicated().any():
        raise ValueError("Feature table must contain rows with unique, nonempty featureID values")
    samples = table.columns[3:].tolist()
    numeric = table[["mz", "rt", *samples]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("m/z, RT and sample intensities must be finite numeric values")
    if (numeric.mz <= 0).any() or (numeric.iloc[:, 1:] < 0).any().any():
        raise ValueError("m/z must be positive; RT and sample intensities must be nonnegative")
    table[numeric.columns] = numeric
    if config.sample_map:
        mapping = pd.read_csv(config.sample_map, dtype=str)
        if mapping.columns.tolist() != ["sample", "file"] or mapping.isna().any().any():
            raise ValueError("Sample map must contain exactly sample,file columns without empty values")
        if mapping['sample'].duplicated().any() or set(mapping['sample']) != set(samples):
            raise ValueError("Sample map must map every intensity column exactly once")
        paths = dict(zip(mapping['sample'], mapping['file']))
        files = [(config.raw_directory / paths[sample]).resolve() for sample in samples]
    else:
        candidates = list(config.raw_directory.glob(config.pattern))
        stems = [p.stem for p in candidates]
        if len(set(stems)) != len(stems):
            raise ValueError("Duplicate raw file stems; provide an explicit sample map")
        by_name = dict(zip(stems, candidates))
        if any(sample not in by_name for sample in samples):
            raise ValueError("Intensity column names must match raw file stems; otherwise provide sample_map (no implicit file ordering)")
        files = [by_name[sample] for sample in samples]
    if len(set(files)) != len(files) or any(not p.is_file() for p in files):
        raise ValueError("Every sample must map to a distinct existing raw file")
    if any(p.suffix.lower() not in {".mzml", ".mzxml"} for p in files):
        raise ValueError("Raw files must be mzML or mzXML")
    table["highest_sample_num"] = np.argmax(table[samples].to_numpy(), axis=1)
    return table, list(zip(samples, files))
