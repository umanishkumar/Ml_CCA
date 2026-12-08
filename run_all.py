"""Run the whole project: EDA, preprocessing, training and evaluation."""
from src.eda import run_eda
from src.train import run_training

if __name__ == "__main__":
    print("=" * 60, "\nSTEP 1: Exploratory Data Analysis\n" + "=" * 60)
    run_eda()
    print("\n" + "=" * 60, "\nSTEP 2: Model training and evaluation\n" + "=" * 60)
    run_training()
    print("\nDone. Figures are in outputs/figures, tables in outputs/tables.")
    print("Now start the demo with:  python app.py")
