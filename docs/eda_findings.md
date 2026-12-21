# Task 02 · Heart disease data review

The uploaded heart_train.csv and heart_test.csv were copied locally as
data/raw/train.csv and data/raw/test.csv. Both have the same 11 predictors.
Neither includes an ID. Preserve test row order and verify IDs against the
sample submission before exporting predictions.

## Development split

A stratified 80/20 split with seed 42 gave 587 development and 147 validation
rows. The 184 competition rows remain separate. There were no repeated
development profiles, exact matches across development and validation, or
exact matches between labelled and competition features. Exact matching
cannot rule out multiple visits by the same patient.

Of 587 development labels, 325 were positive (55.4%) and 262 negative.
Always predicting positive would score 55.4% here. Median maximum heart rate
was 126 for positive labels and 150 for negative labels. Median age was 57
and 51.5 respectively. These are descriptive associations in this sample.

## Preprocessing decisions

No development features were blank. Cholesterol was zero in 106 rows (18.1%).
Resting blood pressure ranged from 92 to 200. Treat zero readings in those
two fields as missing by assumption, pending source confirmation. Keep all
rows and retain legitimate zero codes such as FastingBS. Raw plots include
zeros, so interpret the cholesterol distribution with caution.

Use median imputation and standardization for Age, RestingBP, Cholesterol,
MaxHR and Oldpeak. Use most-frequent imputation and one-hot encoding for Sex,
ChestPainType, FastingBS, RestingECG, ExerciseAngina and ST_Slope.

For Task 03 compare models on the same five stratified development folds,
fitting preprocessing inside each fold. Check whether retaining raw cholesterol
zeros changes cross-validation accuracy. Reserve the 147 validation labels
for the selected model. This exercise does not establish clinical validity.
