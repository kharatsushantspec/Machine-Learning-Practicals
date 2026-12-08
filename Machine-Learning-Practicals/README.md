# Machine Learning Practicals (PR1–PR15)

Python programs extracted and organized from the D. Y. Patil College of Engineering, Akurdi Machine Learning Lab Manual (99-page PDF).

## Contents
- PR1: Correlation and Linear Regression
- PR2: Simple Linear Regression
- PR3: Multiple Linear Regression
- PR4: Polynomial Regression
- PR5: Underfitting and Overfitting
- PR6: Ridge Regression
- PR7: Lasso Regression
- PR8: Regression Evaluation Metrics
- PR9: K-Nearest Neighbors (KNN)
- PR10: Linear Support Vector Machine (SVM)
- PR11: Classification Evaluation Metrics
- PR12: Decision Tree Classification
- PR13: Decision Tree Pruning and Rule Extraction
- PR14: K-Means Clustering
- PR15: Bagging and Random Forest

## Setup
1. Install Python 3.
2. Download or clone this repository.
3. Open a terminal in this folder.
4. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

5. Put the required CSV dataset in this same folder, then run a practical:

```bash
python PR01_Correlation_Linear_Regression.py
```

Use the matching filename shown in each script's `pd.read_csv(...)` line.

## Notes
- The original manual's program code has been transcribed into separate `.py` files.
- A few obvious transcription/programming issues were corrected so the scripts are syntactically valid (for example, missing loop indentation, broken imports, and an undefined plotting variable).
- PR1 uses `weekly_self_study_hours` and `total_score`, matching the sample dataset columns printed in the manual. The manual's PR1 code had inconsistent column names.
- PR3's problem statement mentions house age, but the actual program in the manual uses `area`, `bedrooms`, and `bathrooms`; this repository follows the program.
- CSV datasets are not bundled. Download them from the dataset sources listed in the lab manual and ensure the filename and column names match the script.
