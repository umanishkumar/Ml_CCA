"""Loading, cleaning and splitting the UCI Wine Quality dataset."""
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw():
    """Read the red and white CSV files and combine them into one table."""
    red = pd.read_csv(config.DATA_DIR / "winequality-red.csv", sep=";")
    white = pd.read_csv(config.DATA_DIR / "winequality-white.csv", sep=";")
    red["wine_type"] = 0      # encoding of the categorical attribute
    white["wine_type"] = 1
    return pd.concat([red, white], ignore_index=True)


def clean(df):
    """Remove exact duplicate rows (the dataset has no missing values)."""
    return df.drop_duplicates().reset_index(drop=True)


def split(df, features):
    """80/20 train-test split, stratified on the quality score."""
    X, y = df[features], df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y,
    )
