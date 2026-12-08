"""Exploratory Data Analysis: statistics, tables and plots."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from . import config
from .data_utils import load_raw, clean

CHEMICALS = [c for c in config.ALL_FEATURES if c != "wine_type"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / name, dpi=200)
    plt.close(fig)


def run_eda(verbose=True):
    sns.set_theme(style="whitegrid")
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    df = clean(raw)

    if verbose:
        print(f"Raw shape          : {raw.shape}")
        print(f"Missing values     : {int(raw.isna().sum().sum())}")
        print(f"Duplicate rows     : {int(raw.duplicated().sum())}")
        print(f"Shape after cleaning: {df.shape}\n")
        print("First five records:\n", df.head().to_string(), "\n")
        print("Data types:\n", df.dtypes.to_string(), "\n")

    stats = df[CHEMICALS + [config.TARGET]].describe().T
    stats.to_csv(config.TABLE_DIR / "summary_statistics.csv")
    corr = df[CHEMICALS + ["wine_type", config.TARGET]].corr()
    corr.to_csv(config.TABLE_DIR / "correlation_matrix.csv")
    q_corr = corr[config.TARGET].drop(config.TARGET).sort_values()
    if verbose:
        print("Correlation with quality:\n", q_corr.round(3).to_string())

    # Target distribution, red vs white
    counts = df.groupby(["quality", "wine_type"]).size().unstack(fill_value=0)
    counts.columns = ["Red", "White"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts.plot.bar(ax=ax, color=["#8c2d3f", "#d8b648"], rot=0)
    ax.set_xlabel("Quality score")
    ax.set_ylabel("Number of wines")
    save(fig, "quality_distribution.png")

    # Histograms and box plots
    for kind, name in (("hist", "histograms.png"), ("box", "boxplots.png")):
        fig, axes = plt.subplots(4, 3, figsize=(9, 10))
        for ax, col in zip(axes.flat, CHEMICALS):
            if kind == "hist":
                ax.hist(df[col], bins=40, color="#5b6c8f")
            else:
                ax.boxplot(df[col], vert=False, widths=0.6, flierprops={"markersize": 2})
                ax.set_yticks([])
            ax.set_title(col)
        axes.flat[-1].axis("off")
        save(fig, name)

    # Correlation heatmap
    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                ax=ax, annot_kws={"size": 7})
    save(fig, "correlation_heatmap.png")

    # Correlation with the target
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(q_corr.index, q_corr.values,
            color=np.where(q_corr.values > 0, "#3b7a57", "#a8443a"))
    ax.set_xlabel("Pearson correlation with quality")
    save(fig, "quality_correlation.png")

    # Key chemicals against quality
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, col in zip(axes.flat, ["alcohol", "volatile acidity", "density", "sulphates"]):
        sns.boxplot(data=df, x="quality", y=col, ax=ax, color="#9fb3d1", fliersize=2)
    save(fig, "features_vs_quality.png")

    # Outliers by the 1.5 x IQR rule (reported, not removed)
    q1, q3 = df[CHEMICALS].quantile(0.25), df[CHEMICALS].quantile(0.75)
    iqr = q3 - q1
    out = ((df[CHEMICALS] < q1 - 1.5 * iqr) | (df[CHEMICALS] > q3 + 1.5 * iqr))
    out.sum().rename("outliers").to_csv(config.TABLE_DIR / "outlier_counts.csv")

    return raw, df


if __name__ == "__main__":
    run_eda()
