# CI-Medical-Sandbox
Operation Warm-up: a 12-hour medical ML practice sprint, Kaggle submission, model comparison and educational demo. Separate from assessed CIS6005 work.

## Task 02 · Explore the development split

From the repository root, use the project Python environment with requirements.txt
installed. Place the permitted competition files in data/raw/train.csv and
data/raw/test.csv. Keep raw data and executed notebook outputs local.

Run `python -m unittest discover -s tests -v` for the synthetic checks.
Open `jupyter lab notebooks/01_eda.ipynb` and run all cells.

With the documented inputs, expect 587 development, 147 validation and 184
competition rows. Check the feature groups against the competition dictionary,
especially numeric category codes. Review missingness, zeros, shared profiles
and class balance before modelling. If repeated patients are confirmed, switch
to a patient-grouped split before comparing models.

For Task 03 use the raw development split with a new preprocessing pipeline
inside each cross-validation fold. Reserve validation labels for final evaluation.

## Task 03 · Development benchmarks

Run `python -m src.train` from the repository root with the Task 02 CSVs in
place, or run notebooks/02_model_training.ipynb. The command writes aggregate
[fold scores](reports/development_cv.csv). Five shuffled stratified folds
(seed 42) share the same 587 development records across all models. Each fold
fits its own preprocessing pipeline. The 147 validation labels are reserved.

| Model | Mean accuracy with imputation | Fold SD (percentage points) | Mean accuracy retaining cholesterol zeros |
| --- | ---: | ---: | ---: |
| Majority | 55.37% | 0.26 | 55.37% |
| Logistic regression | 84.84% | 1.38 | 85.18% |
| Random forest | 84.68% | 2.83 | 85.18% |
| MLP | 82.98% | 5.39 | 83.15% |

The primary comparison uses Task 02 median imputation. Retaining zero
cholesterol is a sensitivity check. Its small improvement could reflect
missingness patterns. Logistic regression and random forest are close
relative to fold variability. Compare errors in Task 04 before final
validation. These scores are for development only.
