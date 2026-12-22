"""Scientific regression and boundary tests, using unittest (no test dependency)."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from iodofinder.annotation import annotate
from iodofinder.config import RunConfig
from iodofinder.features import LOSSES, POSITIVE_FEATURES, extract, preprocess
from iodofinder.io import read_inputs
from iodofinder.pipeline import run
from iodofinder.spectra import Spectrum, match_spectra, retention_minutes


class ScienceTests(unittest.TestCase):
    def test_float32_normalization_matches_legacy(self):
        raw = np.array([17., 137.], dtype=np.float32)
        _, actual = preprocess(np.array([100., 200.]), raw)
        np.testing.assert_array_equal(actual, raw / raw.max() * 100)
        self.assertEqual(actual.dtype, np.dtype("float32"))

    def test_thresholds_and_negative_ion_selection(self):
        mz, intensity = preprocess([100, 126.90, 126.905, 200, 300], [5, 10, 1000, 4, 5.1])
        np.testing.assert_allclose(intensity, [1, 100, .51])
        values = extract(mz, intensity, 400, "N", .01)
        self.assertEqual(values, {"I_frag_mz": 126.905, "I_frag_int": 100})
        self.assertEqual(extract(np.array([]), np.array([]), 400, "N", .01)["I_frag_int"], 0)

    def test_positive_features_against_independent_pair_enumeration(self):
        # Includes precursor insertion and multiple matches with different intensities/errors.
        mz = np.array([100., 226.904, 227.912298, 253.915372, 255.907213, 353.808946])
        intensity = np.array([100., 30., 50., 20., 10., 40.])
        values = extract(mz, intensity, 480.713419, "P", .01)
        masses = np.append(mz, 480.713419)
        heights = np.append(intensity, 10.)
        order = np.argsort(masses)[::-1]
        masses, heights = masses[order], heights[order]
        for name, target in LOSSES.items():
            pairs = [(a-b, (ia+ib)/2) for a, ia in zip(masses, heights)
                     for b, ib in zip(masses, heights) if abs(a-b-target) <= .01]
            self.assertEqual(values[f"loss_{name}_num"], len(pairs))
            closest = min(pairs, key=lambda p: abs(p[0]-target))
            highest = max(pairs, key=lambda p: p[1])
            self.assertAlmostEqual(values[f"loss_{name}_mz_closest"], closest[0])
            self.assertAlmostEqual(values[f"loss_{name}_average_int_highest"], highest[1])
        self.assertEqual(len(POSITIVE_FEATURES), 25)

    def test_retention_seconds(self):
        class Seconds(float):
            unit_info = "second"
        self.assertEqual(retention_minutes(Seconds(120), "minute"), 2)
        self.assertEqual(retention_minutes(2, "minute"), 2)

    def test_closest_scan_empty_and_ties_preserve_first(self):
        rows = pd.DataFrame({"mz": [300.], "rt": [2.]}, index=[7])
        first = Spectrum(np.array([]), np.array([]), 2., 300.)
        other = Spectrum(np.array([100.]), np.array([100.]), 2., 300.)
        config = SimpleNamespace(mz_tolerance_ppm=10, rt_tolerance=.2)
        with patch("iodofinder.spectra.read_ms2", return_value=iter([first, other])):
            self.assertIs(match_spectra(rows, Path("test.mzML"), config)[7], first)

    def test_annotations_and_positive_ammonium_dimer(self):
        table = pd.DataFrame({"featureID": [1, 2, 3], "mz": [200., 201.0034, 416.01927],
                              "rt": [1., 1., 1.], "prediction": [1, 1, 1]})
        cfg = SimpleNamespace(mode="P", annotation_rt_tolerance=.05, annotation_mz_tolerance_ppm=20)
        result = annotate(table, cfg)
        self.assertIn("M+1 for F1", result.at[1, "isotopes"])
        self.assertIn("[2M+NH4]+ for F1", result.at[2, "adduct"])
        self.assertEqual(result.at[0, "adduct"], "")
        empty = annotate(table.assign(prediction=0), cfg)
        self.assertTrue(empty.empty)


class InputAndPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "model.pkl").touch()
        (self.root / "sample.mzML").touch()
        pd.DataFrame({"featureID": [1], "rt": [2.], "mz": [300.], "sample": [100.]}).to_csv(self.root / "features.csv", index=False)
        self.config = RunConfig(self.root / "features.csv", self.root, self.root / "model.pkl", self.root / "results")

    def test_actual_input_column_order_and_mapping(self):
        table, samples = read_inputs(self.config)
        self.assertEqual(table.at[0, "highest_sample_num"], 0)
        self.assertEqual(samples[0][0], "sample")
        table.rename(columns={"sample": "unknown"}).drop(columns="highest_sample_num").to_csv(self.config.feature_table, index=False)
        with self.assertRaisesRegex(ValueError, "sample_map"):
            read_inputs(self.config)

    def test_pipeline_outputs_and_no_overwrite(self):
        class Model:
            def predict(self, values):
                return (values.I_frag_int > 0).astype(int).to_numpy()
        spectrum = Spectrum(np.array([126.905022]), np.array([100.]), 2., 300.)
        with patch("iodofinder.pipeline.load_model", return_value=Model()), patch("iodofinder.spectra.read_ms2", return_value=iter([spectrum])):
            result = run(self.config)
            self.assertEqual(pd.read_csv(result.predictions).prediction.tolist(), [1])
            self.assertEqual(len(pd.read_csv(result.iodine_features)), 1)
            with self.assertRaisesRegex(ValueError, "already exist"):
                run(self.config)


if __name__ == "__main__":
    unittest.main()
