# CI-Medical-Sandbox

**How much does model choice change heart disease classification?** On 587 development rows, logistic regression made one fewer error than random forest. The forest missed nine fewer positives but produced ten more false alarms. The competition scored accuracy, so logistic regression went forward.

Operation Warm-up is a 12-hour practice project separate from assessed CIS6005 work. Use fictional cases only. The app has no clinical validation and cannot diagnose disease or guide care.

[Run locally](#run-locally) · [Architecture](#architecture) · [Results](#results) · [Viva questions](docs/viva_notes.md)

## Run locally

Use Python 3.12 and a fresh virtual environment. Run commands from the repository root after cloning.

**Windows PowerShell**

```powershell
git clone https://github.com/kithmx9s/CI-Medical-Sandbox.git
Set-Location CI-Medical-Sandbox
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

**Linux or macOS** users can create the environment with `python3.12 -m venv .venv`, activate it with `source .venv/bin/activate` and run the same two pip commands.

Download the permitted files from [Heart Disease Prediction with Dataquest](https://www.kaggle.com/competitions/heart-disease-prediction-dataquest/data). Create `data/raw/` and copy the files as follows.

| Download | Local file | Used by |
| --- | --- | --- |
| heart_train.csv | data/raw/train.csv | Demo, training, evaluation and export |
| heart_test.csv | data/raw/test.csv | Schema checks and prediction |
| sample_submission.csv | data/raw/sample_submission.csv | ID and header validation |

Preserve the original row order. Keep raw data, Kaggle credentials, executed notebook outputs and generated submissions local. You can inspect all linked reports without downloading data.

```shell
python -m unittest discover -s tests -v
python -m streamlit run app.py --server.address 127.0.0.1
```

Open [the local app](http://127.0.0.1:8501). Change one fictional input and observe the score and four largest contributions. Use **Model performance** to see the evaluation. Stop with Ctrl+C. The app test skips if the training file is missing.

## Architecture

```mermaid
flowchart TD
    A["734 labelled rows · 11 features"] --> B["587 development rows"]
    A --> C["147 held-out rows"]
    B --> D["Five stratified folds · fit preprocessing inside each fold"]
    D --> E["Select by mean accuracy"]
    E --> F["Fit logistic regression on 587"]
    C --> G["Score holdout once"]
    F --> G
    G --> H["Freeze model specification"]
    H --> I["Refit pipeline on all 734 rows"]
    A --> I
    I --> J["Local Streamlit demo"]
    I --> K["Predict in original test order"]
    L["184 test rows and sample IDs"] --> K
    K --> M["Local submission.csv"]
```

The [preprocessor](src/preprocessing.py) standardizes five numeric features and one-hot encodes six categorical features, including fasting blood sugar. It treats zero cholesterol and resting blood pressure as missing by assumption. Each training fold supplies numeric medians and categorical modes. The stratified split and shuffled folds use seed 42.

## Reproduce the experiment

| Command | Output |
| --- | --- |
| `python -m src.train` | [Fold scores](reports/development_cv.csv) for two cholesterol treatments |
| `python -m src.evaluate` | [Metrics](reports/evaluation.csv), [feature effects](reports/feature_effects.csv) and figures |
| `python -m src.submission` | Local `submissions/submission.csv` with 184 binary predictions, no upload |

Run these commands in order to regenerate the reports. Repeating evaluation reuses the same holdout. Further tuning would require fresh evaluation data.

For interactive exploration open [EDA](notebooks/01_eda.ipynb), [training](notebooks/02_model_training.ipynb) and [evaluation](notebooks/03_evaluation.ipynb) in Jupyter with the project kernel. See [dataset provenance](docs/dataset_provenance.md) and [development findings](docs/eda_findings.md).

## Results

The selection column averages accuracy across five folds. The other metrics pool out-of-fold predictions, with class 1 positive. SD is the sample standard deviation across folds in percentage points.

| Model | Mean accuracy ± SD | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority | 55.37% ± 0.26 | 55.37% | 100% | 71.27% | 0.500 |
| **Logistic regression** | **84.84% ± 1.38** | 86.20% | 86.46% | 86.33% | 0.920 |
| Random forest | 84.68% ± 2.83 | 84.06% | 89.23% | 86.57% | 0.923 |
| Small neural network | 82.98% ± 5.39 | 81.69% | 89.23% | 85.29% | 0.905 |

**Holdout.** Logistic regression correctly classified 116 of 147 rows (78.91%). It missed 15 of 81 positives and flagged 16 of 66 negatives. Precision was 80.49%, recall 81.48%, F1 80.98% and ROC-AUC 0.898.

**Kaggle.** The late submission scored **0.92391 public** and **0.84782 private**. The final fit used all 734 labels. No official ranking is claimed. The export matched the accepted sample header `id,target` and used IDs 0–183 in order.

![Four development confusion matrices, logistic holdout errors and development ROC curves](reports/evaluation.png)

## Interpretation and limits

- The forest scored 100% on training folds and 84.68% on validation folds, suggesting overfitting. Logistic regression fell from 87.18% to 84.84%. The narrow accuracy lead does not establish superiority.
- Keeping cholesterol zeros raised both leading models to about 85.18%. Missingness may encode how data were collected. The primary analysis retained median imputation.
- Upward ST slope had a lower fitted logistic coefficient than flat slope. Both ranked highly in forest importance. Neither establishes causation.
- The app reports shifts in log odds relative to the average transformed training profile. Its probability has no established calibration for individual care. Subgroup fairness and performance in other populations remain unverified. Never enter identifiable patient information.
