# Trained models

These are unchanged copies of the supplied IodoFinder model artifacts:

- `negative_model_on_all_train.pkl`: negative ionization, two iodine-fragment features.
- `positive_model_on_all_train.pkl`: positive ionization, 25 neutral-loss features.

The copies were verified against the original local artifacts using SHA-256. Models are not retrained by this release. Use the compatible environment in `../environment.yml`; serialized scikit-learn models require compatible training/runtime versions. Load only trusted pickle/joblib files.

Example JSON configurations resolve model paths relative to their own location, using `../models/negative_model_on_all_train.pkl` or `../models/positive_model_on_all_train.pkl`.

The models are distributed alongside the source checkout. They are not embedded in the Python wheel; pass the model path in your run configuration.
