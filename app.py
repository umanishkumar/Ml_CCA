"""Web demo. Run:  python app.py   then open http://127.0.0.1:5000"""
import math

from flask import Flask, render_template, request, send_from_directory

from src import config
from src.predict import load_bundle, predict_all

app = Flask(__name__)
bundle = load_bundle()

FIGURES = [
    ("quality_distribution.png", "How quality scores are distributed"),
    ("quality_correlation.png", "Correlation of each property with quality"),
    ("correlation_heatmap.png", "Correlation heatmap"),
    ("model_comparison.png", "Model comparison on the test set"),
    ("actual_vs_predicted.png", "Actual versus predicted"),
    ("feature_importance.png", "Most important features"),
]
UNITS = {"fixed acidity": "g/L", "volatile acidity": "g/L", "citric acid": "g/L",
         "residual sugar": "g/L", "density": "g/cm³", "pH": "", "sulphates": "g/L",
         "alcohol": "% vol"}


@app.route("/", methods=["GET", "POST"])
def home():
    samples = bundle["samples"]
    chosen = request.args.get("sample", default=1, type=int)
    chosen = chosen if 0 <= chosen < len(samples) else 1
    values = {f: round(float(samples[chosen][f]), 5) for f in bundle["features"]}
    actual = int(samples[chosen]["actual"])
    predictions, warnings, error = None, [], None

    if request.method == "POST":
        actual = None
        try:
            values = {f: float(request.form[f]) for f in bundle["features"]}
            if not all(math.isfinite(v) and v >= 0 for v in values.values()):
                raise ValueError
            if values["wine_type"] not in (0, 1):
                raise ValueError
        except (KeyError, ValueError):
            error = "Please enter a valid, non-negative number in every box."
            values = {f: request.form.get(f, "") for f in bundle["features"]}

    if not error:
        predictions = predict_all(bundle, values)
        for f, (low, high) in bundle["ranges"].items():
            if not low <= values[f] <= high:
                warnings.append(f"{f} is outside the training range ({low:g} to {high:g}).")

    return render_template(
        "index.html", features=bundle["features"], values=values, units=UNITS,
        predictions=predictions, best=bundle["best_name"], metrics=bundle["metrics"],
        samples=samples, actual=actual, warnings=warnings, error=error,
        figures=[f for f in FIGURES if (config.FIG_DIR / f[0]).exists()])


@app.route("/figures/<path:name>")
def figures(name):
    return send_from_directory(config.FIG_DIR, name)


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000 in your browser. Press Ctrl+C to stop.")
    app.run(host="127.0.0.1", port=5000, debug=False)
