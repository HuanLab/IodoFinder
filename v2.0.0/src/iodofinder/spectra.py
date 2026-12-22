"""Stream each raw file once, retaining only the closest scan for each feature."""
from dataclasses import dataclass
import logging
import numpy as np
from .features import preprocess

logger = logging.getLogger(__name__)


@dataclass
class Spectrum:
    mz: np.ndarray
    intensity: np.ndarray
    retention_time: float
    precursor_mz: float


def retention_minutes(value, default_unit):
    unit = str(getattr(value, "unit_info", default_unit)).lower()
    if unit in {"second", "seconds", "s", "uo:0000010"}:
        return float(value) / 60
    if unit in {"minute", "minutes", "min", "uo:0000031"}:
        return float(value)
    raise ValueError(f"Unsupported retention-time unit: {unit}")


def read_ms2(path):
    from pyteomics import mzml, mzxml
    is_xml = path.suffix.lower() == ".mzxml"
    reader = mzxml.MzXML if is_xml else mzml.MzML
    with reader(str(path), use_index=False) as scans:
        for scan in scans:
            if scan.get("msLevel" if is_xml else "ms level") != 2:
                continue
            try:
                if is_xml:
                    rt = retention_minutes(scan["retentionTime"], "minute")
                    precursor = float(scan["precursorMz"][0]["precursorMz"])
                else:
                    rt = retention_minutes(scan["scanList"]["scan"][0]["scan start time"], "minute")
                    precursor = float(scan["precursorList"]["precursor"][0]["selectedIonList"]["selectedIon"][0]["selected ion m/z"])
                if not np.isfinite([rt, precursor]).all() or rt < 0 or precursor <= 0:
                    raise ValueError("Invalid precursor or retention time")
                mz, intensity = preprocess(scan["m/z array"], scan["intensity array"])
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid MS2 scan {scan.get('id', scan.get('num', '?'))} in {path}: {exc}") from exc
            yield Spectrum(mz, intensity, rt, precursor)


def match_spectra(rows, path, config):
    mz = rows.mz.to_numpy(dtype=float)
    rt = rows.rt.to_numpy(dtype=float)
    best_distance = np.full(len(rows), np.inf)
    matches = {}
    for spectrum in read_ms2(path):
        distance = np.abs(rt - spectrum.retention_time)
        eligible = np.flatnonzero((np.abs(mz - spectrum.precursor_mz) <= mz * config.mz_tolerance_ppm * 1e-6)
                                 & (distance <= config.rt_tolerance) & (distance < best_distance))
        for position in eligible:
            best_distance[position] = distance[position]
            matches[rows.index[position]] = spectrum
    return matches
