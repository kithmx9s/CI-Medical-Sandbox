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

## Task 04 · Evaluation

Run `python -m src.evaluate` to reproduce the [scores](reports/evaluation.csv),
[confusion matrices and ROC curves](reports/evaluation.png) and
[feature effects](reports/feature_effects.csv). Open notebooks/03_evaluation.ipynb
to inspect the saved results without retraining.

Selection used mean accuracy on the original five development folds with
median imputation. All other development metrics pool predictions made
outside each row's training fold, with class 1 positive. The dummy predicts
everyone positive. Its 100% recall comes with 262 false positives.

Logistic regression correctly classified 498 of 587 development rows, one
more than random forest. The forest missed nine fewer positives but raised
ten more false alarms. Its mean training accuracy of 100% fell to 84.68% on
unseen folds, suggesting more overfitting than logistic regression
(87.18% to 84.84%) or the MLP (84.28% to 82.98%). This narrow lead does
not establish superiority.

Only logistic regression was refitted for holdout scoring, using the 587
development rows. It classified 116 of 147 correctly (78.91%), missing 15
of 81 positives and flagging 16 of 66 negatives. The 5.93 percentage point
drop from development may reflect sampling variation or model selection.
Keep the specification fixed for submission. This holdout has now been
used and cannot independently validate further tuning.

The fitted logistic model assigns a lower score to upward than flat ST
slope, other features fixed. Both indicators also lead the forest's impurity
importance. Coefficients describe log odds on standardized numeric inputs
or one-hot indicators. Impurity importance has no direction and may favor
features with more possible splits. Neither measure establishes causation.
The exercise has no external clinical validation.

## Task 05 · Generate submission.csv

Keep the original test row order. Place the Kaggle template in
data/raw/sample_submission.csv alongside train.csv and test.csv.
Run `python -m src.submission` to refit the selected logistic regression
pipeline on all 734 labelled records and write submissions/submission.csv.
The test features have no ID column, so row position maps to sample IDs
0 through 183. The export follows the template header `id,target`.
The command validates the saved CSV locally and does not upload it.

Kaggle accepted the late submission for Heart Disease Prediction with Dataquest.
The screenshot shows **0.92391 public accuracy** and **0.84782 private accuracy**.
These are post-deadline scores. No official ranking is claimed.

## Task 06 · Local Streamlit demonstration

Use fictional inputs only. The demo requires the original training CSV at
`data/raw/train.csv`. It fits the submission pipeline locally and caches it
in memory until the file changes. It does not write example inputs to disk.

From the repository root with your virtual environment active, run

```shell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501 and change a measurement. The four largest
contributions show changes in log odds relative to the average training
profile, grouped by source feature. The performance tab shows previous
evaluation results. The model has no clinical validation and its probability
should not be interpreted as individual medical risk. Stop with Ctrl+C.
