"""Pure spectral preprocessing and the trained models' feature contract."""
import numpy as np

LOSSES = {"I": 126.904473, "HI": 127.912298, "I2": 253.808946,
          "CHIN": 153.915372, "CHIO": 155.907213}
SUFFIXES = ("mz_closest", "average_int_closest", "mz_highest", "average_int_highest", "num")
POSITIVE_FEATURES = [f"loss_{name}_{suffix}" for name in LOSSES for suffix in SUFFIXES]
NEGATIVE_FEATURES = ["I_frag_mz", "I_frag_int"]


def model_features(mode):
    return NEGATIVE_FEATURES if mode == "N" else POSITIVE_FEATURES


def preprocess(mz, intensity):
    """Keep raw intensity >5, normalize to 100, then keep intensity >=0.5%."""
    # Preserve raw array precision: float32 normalization is part of the legacy
    # model's input behavior and can matter at a classifier split boundary.
    mz, intensity = np.asarray(mz), np.asarray(intensity)
    if mz.ndim != 1 or mz.shape != intensity.shape:
        raise ValueError("Spectrum m/z and intensity must be equal-length vectors")
    if not (np.isfinite(mz).all() and np.isfinite(intensity).all()):
        raise ValueError("Spectrum contains non-finite values")
    keep = intensity > 5
    mz, intensity = mz[keep], intensity[keep]
    if intensity.size:
        intensity = intensity / intensity.max() * 100
        keep = intensity >= 0.5
        mz, intensity = mz[keep], intensity[keep]
    return mz, intensity


def extract(mz, intensity, precursor_mz, mode, tolerance):
    result = dict.fromkeys(model_features(mode), 0.0)
    if mode == "N":
        candidates = np.flatnonzero(np.abs(mz - 126.905022) <= tolerance)
        if candidates.size:
            best = candidates[np.argmax(intensity[candidates])]
            result.update(I_frag_mz=float(mz[best]), I_frag_int=float(intensity[best]))
        return result
    result["loss_I3_num"] = 0
    if not mz.size:
        return result
    if not np.any(np.abs(mz - precursor_mz) <= precursor_mz * 20e-6):
        mz, intensity = np.append(mz, precursor_mz), np.append(intensity, 10.0)
    order = np.argsort(mz)[::-1]
    mz, intensity = mz[order], intensity[order]
    differences = np.subtract.outer(mz, mz)
    for name, mass in {**LOSSES, "I3": 380.713419}.items():
        errors = np.abs(differences - mass)
        left, right = np.where(errors <= tolerance)
        result[f"loss_{name}_num"] = len(left)
        if name == "I3" or not left.size:
            continue
        closest = np.argmin(errors[left, right])
        highest = np.argmax(intensity[left] + intensity[right])
        for label, index in (("closest", closest), ("highest", highest)):
            a, b = left[index], right[index]
            result[f"loss_{name}_mz_{label}"] = float(differences[a, b])
            result[f"loss_{name}_average_int_{label}"] = float((intensity[a] + intensity[b]) / 2)
    return result


def serialize(values, precision):
    return np.array2string(np.round(values, precision), separator=",", precision=precision,
                           threshold=np.inf, max_line_width=10**9).strip("[]").replace(" ", "")
