"""Train, tune and compare the four regression models."""
import json
import platform
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, plot_tree

from . import config
from .data_utils import load_raw, clean, split
from .eda import save

SEED = config.RANDOM_STATE


def model_specs():
    """Each model with the hyperparameter grid searched for it."""
    return {
        # Scaling is inside the pipeline, so it is fitted on training folds only
        "Linear Regression": (
            Pipeline([("scale", StandardScaler()), ("model", LinearRegression())]),
            {},
        ),
        "Decision Tree": (
            Pipeline([("model", DecisionTreeRegressor(random_state=SEED))]),
            {"model__max_depth": [3, 4, 5, 6, 8, 10, None],
             "model__min_samples_leaf": [1, 5, 10, 20, 40]},
        ),
        "Random Forest": (
            Pipeline([("model", RandomForestRegressor(random_state=SEED))]),
            {"model__n_estimators": [300],
             "model__max_depth": [10, 20, None],
             "model__min_samples_leaf": [1, 2, 5],
             "model__max_features": ["sqrt", 0.5]},
        ),
        "Gradient Boosting": (
            Pipeline([("model", GradientBoostingRegressor(random_state=SEED))]),
            {"model__n_estimators": [100, 200, 400],
             "model__learning_rate": [0.01, 0.05, 0.1],
             "model__max_depth": [2, 3, 4],
             "model__subsample": [0.8]},
        ),
    }


def metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    err = np.abs(np.asarray(y_true) - y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
        "Within_0.5": float((err <= 0.5).mean() * 100),
        "Within_1": float((err <= 1.0).mean() * 100),
    }


def fit_all(df, features, verbose=True):
    """Tune each model with 5-fold CV on the training set, then test once."""
    X_train, X_test, y_train, y_test = split(df, features)
    cv = KFold(config.CV_FOLDS, shuffle=True, random_state=SEED)
    models, rows = {}, {}
    for name, (pipe, grid) in model_specs().items():
        start = time.time()
        search = GridSearchCV(pipe, grid, cv=cv, n_jobs=-1,
                              scoring="neg_root_mean_squared_error")
        search.fit(X_train, y_train)
        best = search.best_estimator_
        scores = cross_validate(best, X_train, y_train, cv=cv,
                                scoring=("neg_root_mean_squared_error", "r2"))
        test = metrics(y_test, best.predict(X_test))
        train = metrics(y_train, best.predict(X_train))
        rows[name] = {
            **test,
            "CV_RMSE": float(-scores["test_neg_root_mean_squared_error"].mean()),
            "CV_RMSE_std": float(scores["test_neg_root_mean_squared_error"].std()),
            "CV_R2": float(scores["test_r2"].mean()),
            "Train_RMSE": train["RMSE"], "Train_R2": train["R2"],
            "best_params": {k.replace("model__", ""): v
                            for k, v in search.best_params_.items()},
            "combinations": len(search.cv_results_["params"]),
        }
        models[name] = best
        if verbose:
            print(f"{name:18s} CV RMSE={rows[name]['CV_RMSE']:.4f} | test "
                  f"RMSE={test['RMSE']:.4f} MAE={test['MAE']:.4f} R2={test['R2']:.4f} "
                  f"({time.time() - start:.0f}s)")
    return models, rows, (X_train, X_test, y_train, y_test)


def run_training(verbose=True):
    for d in (config.FIG_DIR, config.TABLE_DIR, config.MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    df = clean(raw)

    print("\n--- Main experiment (features from the problem statement) ---")
    models, rows, data = fit_all(df, config.MAIN_FEATURES, verbose)
    X_train, X_test, y_train, y_test = data
    # The final model is chosen by cross-validation, never by the test set
    best_name = min(rows, key=lambda n: rows[n]["CV_RMSE"])
    best = models[best_name]
    print(f"Best model (lowest CV RMSE): {best_name}")

    baseline = metrics(y_test, DummyRegressor().fit(X_train, y_train).predict(X_test))

    print("\n--- Extra experiment (all 11 chemical features + wine type) ---")
    _, rows_all, _ = fit_all(df, config.ALL_FEATURES, verbose)

    print("\n--- Check: effect of keeping duplicate rows ---")
    Xa, Xb, ya, yb = split(raw, config.MAIN_FEATURES)
    dup = {}
    for name, model in models.items():
        m = sklearn.base.clone(model).fit(Xa, ya)
        dup[name] = metrics(yb, m.predict(Xb))
        print(f"{name:18s} R2={dup[name]['R2']:.4f}")

    preds = {n: m.predict(X_test) for n, m in models.items()}
    make_plots(models, rows, best_name, X_test, y_test, preds)

    imp = permutation_importance(best, X_test, y_test, n_repeats=20,
                                 random_state=SEED, n_jobs=-1,
                                 scoring="neg_root_mean_squared_error")
    importance = pd.Series(imp.importances_mean, index=config.MAIN_FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(importance.index, importance.values, color="#5b6c8f")
    ax.set_xlabel("Increase in test RMSE when the feature is shuffled")
    save(fig, "feature_importance.png")

    lin = models["Linear Regression"]["model"]
    coefs = dict(zip(config.MAIN_FEATURES, map(float, lin.coef_)))

    # Errors for each actual quality level
    by_level = (pd.DataFrame({"actual": y_test, "err": np.abs(y_test - preds[best_name]),
                              "pred": preds[best_name]})
                .groupby("actual").agg(count=("err", "size"), mae=("err", "mean"),
                                       mean_pred=("pred", "mean")))
    by_level.to_csv(config.TABLE_DIR / "error_by_quality.csv")

    # Six representative test wines: seeded pick by (quality, wine type)
    picks = []
    for q, wine in ((4, 1), (5, 0), (5, 1), (6, 0), (7, 0), (8, 1)):
        pool = y_test[(y_test == q) & (X_test["wine_type"] == wine)
                      & ~y_test.index.isin(picks)]
        picks.append(pool.sample(1, random_state=SEED).index[0])
    samples = X_test.loc[picks].copy()
    samples["actual"] = y_test.loc[picks]
    for n, m in models.items():
        samples[n] = m.predict(X_test.loc[picks])
    samples.to_csv(config.TABLE_DIR / "sample_predictions.csv", index=False)

    table = pd.DataFrame(rows).T.drop(columns=["best_params"])
    table.to_csv(config.TABLE_DIR / "model_comparison.csv")
    pd.DataFrame(rows_all).T.drop(columns=["best_params"]).to_csv(
        config.TABLE_DIR / "model_comparison_all_features.csv")

    results = {
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__},
        "n_raw": len(raw), "n_clean": len(df), "n_train": len(X_train), "n_test": len(X_test),
        "main": rows, "all_features": rows_all, "with_duplicates": dup,
        "baseline": baseline, "best_model": best_name,
        "importance": importance.to_dict(), "linear_coefficients": coefs,
        "linear_intercept": float(lin.intercept_),
    }
    (config.TABLE_DIR / "results.json").write_text(json.dumps(results, indent=2))

    ranges = {c: [float(df[c].min()), float(df[c].max())] for c in config.MAIN_FEATURES}
    joblib.dump({"models": models, "best_name": best_name, "features": config.MAIN_FEATURES,
                 "metrics": rows, "ranges": ranges, "samples": samples.to_dict("records"),
                 "sklearn_version": sklearn.__version__},
                config.MODEL_DIR / "wine_models.joblib", compress=3)
    print(f"\nSaved models to {config.MODEL_DIR} and results to {config.TABLE_DIR}")
    return results


def make_plots(models, rows, best_name, X_test, y_test, preds):
    names = list(models)
    colors = ["#7f8fa6", "#c08a4e", "#3b7a57", "#6a5a8c"]

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, key in zip(axes, ["RMSE", "MAE", "R2"]):
        values = [rows[n][key] for n in names]
        bars = ax.bar(names, values, color=colors)
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
        ax.set_title({"R2": "R² (higher is better)"}.get(key, f"{key} (lower is better)"))
        ax.tick_params(axis="x", rotation=40, labelsize=8)
        ax.set_ylim(0, max(values) * 1.15)
    save(fig, "model_comparison.png")

    for kind, filename in (("scatter", "actual_vs_predicted.png"), ("resid", "residuals.png")):
        fig, axes = plt.subplots(2, 2, figsize=(9, 8))
        jitter = np.random.default_rng(SEED).uniform(-0.15, 0.15, len(y_test))
        for ax, n in zip(axes.flat, names):
            if kind == "scatter":
                ax.scatter(y_test + jitter, preds[n], s=6, alpha=0.35)
                ax.plot([3, 9], [3, 9], "r--", lw=1)
                ax.set_xlabel("Actual quality")
                ax.set_ylabel("Predicted quality")
            else:
                ax.scatter(preds[n], y_test - preds[n], s=6, alpha=0.35)
                ax.axhline(0, color="red", ls="--", lw=1)
                ax.set_xlabel("Predicted quality")
                ax.set_ylabel("Residual (actual - predicted)")
            ax.set_title(n)
        save(fig, filename)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(y_test - preds[best_name], bins=35, color="#5b6c8f")
    ax.set_xlabel(f"Residual of {best_name}")
    ax.set_ylabel("Number of test wines")
    save(fig, "error_histogram.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    plot_tree(models["Decision Tree"]["model"], max_depth=2, feature_names=config.MAIN_FEATURES,
              filled=True, rounded=True, impurity=False, fontsize=8, ax=ax)
    save(fig, "decision_tree_top.png")


if __name__ == "__main__":
    run_training()
