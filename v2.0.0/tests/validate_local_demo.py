"""Optional real-data regression against independently executed legacy rules.

Run from v2.0.0 after installation: python tests/validate_local_demo.py
No prediction model is loaded, so spectral regression works in newer environments.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from iodofinder.config import RunConfig
from iodofinder.features import extract
from iodofinder.io import read_inputs
from iodofinder.spectra import match_spectra


def legacy_reference(rows, path):
    """Independent batch implementation of the original selection/filtering rules."""
    from pyteomics import mzml
    with mzml.MzML(str(path), use_index=False) as reader:
        scans = [scan for scan in reader if scan['ms level'] == 2]
    masses = np.array([s['precursorList']['precursor'][0]['selectedIonList']['selectedIon'][0]['selected ion m/z'] for s in scans])
    times = np.array([float(s['scanList']['scan'][0]['scan start time']) for s in scans])
    results = {}
    for row, feature in rows.iterrows():
        candidates = np.where(np.abs(masses - feature.mz) <= feature.mz * 10e-6)[0]
        candidates = candidates[np.abs(times[candidates] - feature.rt) <= .2]
        values = [False, 0., 0.]
        if len(candidates):
            selected = candidates[np.argmin(np.abs(times[candidates] - feature.rt))]
            scan = scans[selected]
            keep = scan['intensity array'] > 5
            mz, intensity = scan['m/z array'][keep], scan['intensity array'][keep]
            if len(intensity):
                intensity = intensity / max(intensity) * 100
                keep = intensity >= .5
                mz, intensity = mz[keep], intensity[keep]
                values[0] = bool(len(mz))
                iodine = np.where(np.abs(mz - 126.905022) <= .01)[0]
                if len(iodine):
                    best = iodine[np.argmax(intensity[iodine])]
                    values[1:] = [mz[best], intensity[best]]
        results[row] = values
    return results


def main():
    root = Path(__file__).resolve().parents[1]
    config = RunConfig.from_json(root / "examples/demo.json")
    table, samples = read_inputs(config)
    reference = pd.read_csv(config.feature_table.parent / "negative mode 1940 features, 122 has ms2 spectra 1 I frag 1 I compounds.csv")
    actual = pd.DataFrame(index=table.index, data={"I_frag_mz": 0., "I_frag_int": 0., "has_ms2": False})
    fresh_reference = actual.copy()
    for index, (_, path) in enumerate(samples):
        print(f"Reading {path.name}", flush=True)
        rows = table.loc[table.highest_sample_num == index]
        for row, spectrum in match_spectra(rows, path, config).items():
            actual.at[row, "has_ms2"] = bool(spectrum.mz.size)
            for column, value in extract(spectrum.mz, spectrum.intensity, table.at[row, "mz"], "N", .01).items():
                actual.at[row, column] = value
        for row, values in legacy_reference(rows, path).items():
            fresh_reference.loc[row, ["has_ms2", "I_frag_mz", "I_frag_int"]] = values
    np.testing.assert_array_equal(table.featureID.to_numpy(), reference.featureID.to_numpy())
    np.testing.assert_array_equal(table.highest_sample_num, reference.highest_sample_num)
    np.testing.assert_array_equal(actual.has_ms2, fresh_reference.has_ms2)
    np.testing.assert_allclose(actual[["I_frag_mz", "I_frag_int"]], fresh_reference[["I_frag_mz", "I_frag_int"]], rtol=1e-12, atol=1e-12)
    report = {"features": len(table), "with_ms2": int(actual.has_ms2.sum()),
              "iodine_fragments": int(actual.I_frag_mz.ne(0).sum()),
              "legacy_spectral_feature_parity": True,
              "stored_export_ms2_flag_differences": int((actual.has_ms2 != reference.ms2_mz.fillna("").ne("")).sum()),
              "model_predictions_validated": False}
    print(json.dumps(report, indent=2))
    output = root / "results/validation"
    output.mkdir(parents=True, exist_ok=True)
    (output / "demo-regression.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
