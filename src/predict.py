"""Load the saved models and predict the quality of a wine."""
import joblib
import pandas as pd
import sklearn

from . import config

MODEL_FILE = config.MODEL_DIR / "wine_models.joblib"


def load_bundle():
    """Load the saved models; retrain if missing or made by another version."""
    if MODEL_FILE.exists():
        try:
            bundle = joblib.load(MODEL_FILE)
            if bundle["sklearn_version"] == sklearn.__version__:
                return bundle
        except Exception as exc:
            print("Could not load saved models:", exc)
    print("Training models on this computer (takes a few minutes, only once)...")
    from .train import run_training
    run_training()
    return joblib.load(MODEL_FILE)


def predict_all(bundle, values):
    """values: dict of feature name -> number. Returns {model name: score}."""
    row = pd.DataFrame([values], columns=bundle["features"])
    return {n: float(m.predict(row)[0]) for n, m in bundle["models"].items()}


if __name__ == "__main__":
    b = load_bundle()
    example = b["samples"][0]
    print("Input :", {f: example[f] for f in b["features"]})
    print("Actual:", example["actual"])
    for name, score in predict_all(b, example).items():
        print(f"{name:18s} -> {score:.2f}")
