"""Load existing trusted model artifacts and enforce their feature schema."""
import joblib
from .features import model_features


def load_model(path, mode):
    try:
        model = joblib.load(path)
    except (TypeError, ValueError, ImportError, AttributeError) as exc:
        raise ValueError("Cannot load model. The supplied legacy models were trained with scikit-learn 1.5.1; use the legacy-model environment described in README.md. " + str(exc)) from exc
    expected = model_features(mode)
    names = getattr(model, "feature_names_in_", None)
    if names is not None and list(names) != expected:
        raise ValueError(f"Model feature schema mismatch: expected {expected}, model has {list(names)}")
    if getattr(model, "n_features_in_", len(expected)) != len(expected):
        raise ValueError("Model feature count does not match selected ionization mode")
    if not callable(getattr(model, "predict", None)):
        raise ValueError("Model must provide predict()")
    return model
