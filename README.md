# Wine Quality Score Prediction
Machine Learning Case Study - Manish Kumar U and Vishnu M

Predicts the quality score of red and white wine from chemical properties using
Linear Regression, Decision Tree, Random Forest and Gradient Boosting.

## Run (Python 3.10 or newer)
Windows: double-click `setup_and_run.bat`.

Or in a terminal inside this folder:

    python -m venv venv
    venv\Scripts\activate            # Windows
    source venv/bin/activate         # Mac / Linux
    pip install -r requirements.txt
    python run_all.py                # analysis + training (a few minutes)
    python app.py                    # open http://127.0.0.1:5000

## Folders
- `data/`    UCI Wine Quality dataset (CC BY 4.0, https://doi.org/10.24432/C56S3T)
- `src/`     source code
- `outputs/` figures, result tables, training log
- `models/`  saved trained models

## Versions used for the reported results
Python 3.13.18, scikit-learn 1.9.1, pandas 3.0.5, NumPy 2.5.3, Matplotlib 3.11.2.
Other versions may give slightly different numbers.
