"""Project-wide settings: file paths, column names and the random seed."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"
MODEL_DIR = ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET = "quality"

# Features named in the problem statement, plus the wine type (red / white)
MAIN_FEATURES = [
    "fixed acidity", "volatile acidity", "citric acid",   # acidity
    "residual sugar", "density", "pH", "sulphates", "alcohol",
    "wine_type",                                          # 0 = red, 1 = white
]
# Extra experiment: every column available in the dataset
ALL_FEATURES = MAIN_FEATURES + [
    "chlorides", "free sulfur dioxide", "total sulfur dioxide",
]
