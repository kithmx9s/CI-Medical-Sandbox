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
