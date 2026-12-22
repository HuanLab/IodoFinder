"""Flag isotope and adduct relationships among predicted iodine features."""
import numpy as np

ISOTOPES = ((1.0034, "M+1"), (2.0068, "M+2"), (1.9971, "M+2"), (3.9942, "M+4"))
POSITIVE_ADDUCTS = (("[M+Na]+", 1, 21.98194), ("[M+K]+", 1, 37.95588),
                    ("[M+NH4]+", 1, 17.02655), ("[M+H-H2O]+", 1, -18.010565),
                    ("[M+H+CH3OH]+", 1, 32.026215), ("[2M+H]+", 2, -1.007276),
                    ("[2M+NH4]+", 2, 16.01927))
NEGATIVE_ADDUCTS = (("[M-H2O-H]-", 1, -18.010565), ("[2M-H]-", 2, 1.007276),
                    ("[M+Cl]-", 1, 35.97668), ("[M+I]-", 1, 127.9123))


def annotate(table, config):
    result = table.loc[table.prediction == 1].sort_values("mz", kind="stable").reset_index(drop=True).copy()
    result["isotopes"], result["adduct"] = "", ""
    mz, rt = result.mz.to_numpy(), result.rt.to_numpy()
    adducts = NEGATIVE_ADDUCTS if config.mode == "N" else POSITIVE_ADDUCTS
    for i in range(len(result)):
        neighbors = (np.abs(rt - rt[i]) <= config.annotation_rt_tolerance) & (np.arange(len(result)) != i)
        tolerance = mz[i] * config.annotation_mz_tolerance_ppm * 1e-6
        rules = [("isotopes", label, 1, mass) for mass, label in ISOTOPES]
        rules += [("adduct", label, multiplier, mass) for label, multiplier, mass in adducts]
        for column, label, multiplier, mass in rules:
            for j in np.flatnonzero(neighbors & (np.abs(multiplier * mz[i] + mass - mz) <= tolerance)):
                result.at[j, column] += f";{label} for F{result.at[i, 'featureID']}"
    return result
