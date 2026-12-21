# Viva guide · CI-Medical-Sandbox

## Opening summary

I compared three classifiers with a majority baseline using 11 predictors. I chose logistic regression by five-fold accuracy. It scored 84.84% during development and 78.91% on the holdout. After I fixed the specification and refitted on all 734 labelled examples, Kaggle reported 84.782% private accuracy. The most instructive result was that two models with almost identical accuracy made different kinds of errors.

## Questions to practise

### 1. What did you predict?

The binary HeartDisease label. Class 1 denotes a positive dataset label. Predicting the recorded label does not establish a diagnosis or future disease risk.

### 2. Why use both cross-validation and a holdout?

The five folds rotate the validation role among 587 development rows. I used them to choose the algorithm. The separate 147 rows supplied one check after selection. Repeatedly tuning against those labels would weaken that check.

### 3. How did you prevent leakage?

I excluded identifiers and the target, then fitted imputation, scaling and one-hot encoding inside each training fold. I kept the test rows in their original order. No exact profiles overlapped the splits, although different visits from the same person could still overlap. With patient IDs I would split by patient.

### 4. Why change zero cholesterol?

There were 106 zeros among 587 development rows. I treated them as potentially missing and used the training median. I preserved meaningful zeros such as the fasting blood sugar category. Keeping cholesterol zeros raised logistic accuracy from 84.84% to 85.18%. That small change cannot tell us what the zeros mean.

### 5. Why include a dummy classifier?

The majority rule predicts positive for everyone. It achieves 55.37% accuracy and perfect recall yet creates 262 false positives. This shows why recall alone can mislead.

### 6. Why choose logistic regression when random forest had higher recall?

The competition rewards accuracy. Logistic regression made 89 errors and the forest made 90 across development folds. The forest missed 35 positives versus 44 but generated 55 false positives versus 45. A different objective could change the decision. One correct prediction is weak evidence of a general advantage.

### 7. How do you read the holdout confusion matrix?

The model found 66 positives and correctly rejected 50 negatives. It missed 15 positives and incorrectly flagged 16 negatives.

| Measure | Calculation | Meaning |
| --- | --- | --- |
| Accuracy | 116 / 147 = 78.91% | Share of all labels classified correctly |
| Precision | 66 / 82 = 80.49% | Share of predicted positives that were positive |
| Recall | 66 / 81 = 81.48% | Share of actual positives detected |
| F1 | 132 / 163 = 80.98% | Harmonic mean of precision and recall |

### 8. How can ROC-AUC be 0.898 while accuracy is 78.91%?

AUC measures how well scores rank positives above negatives across thresholds. Accuracy counts correct decisions at one threshold. Neither tells us whether predicted probabilities are calibrated.

### 9. What evidence suggests overfitting?

The forest achieved 100% training accuracy but averaged 84.68% on unseen folds. Logistic regression had a smaller gap of 2.34 percentage points. The neural network had the most variable fold accuracy, with a standard deviation of 5.39 percentage points.

### 10. Why do the public and private scores differ?

Kaggle evaluates different test subsets. The public score was 92.391% and the private score was 84.782%. The private score closely matches cross-validation, but a single split can agree by chance. The late submission gives no basis for claiming a competition rank.

### 11. What does the app explain?

It subtracts the mean transformed training vector from the fictional input, multiplies by the fitted coefficients and groups terms by original field. The four largest absolute changes are displayed in log odds. These associations cannot show that changing a feature would change a person's health.

### 12. What would you do before considering a real-world use?

Verify data provenance and missing-value conventions, check representative subgroups, evaluate calibration and test with independent populations. Clinical oversight, privacy safeguards and a clearly defined intended use would also be essential. The current demo is for teaching only.

## Two-minute demonstration

1. Open **Explore a case** and explain the 50% threshold.
2. Change one fictional input while keeping the others fixed. Describe the score change and the sign of a contribution.
3. Open **Model performance** and identify the 15 false negatives and 16 false positives.
4. Explain why the app fits 734 rows while the holdout result came from a fit on 587.

[Return to the project guide](../README.md)
