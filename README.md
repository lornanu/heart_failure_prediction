
# Heart Disease Prediction Using Logistic Regression

## Project Overview
This project uses logistic regression in R to predict whether a patient has heart disease using health information such as age, cholesterol, blood pressure and chest pain type.


## Dataset

The dataset contains **918 patients and 12 variables**: 11 predictors and one outcome, `HeartDisease`.
- `0`: No heart disease
- `1`: Heart disease

Predictors include age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, maximum heart rate, exercise-induced angina, Oldpeak and ST slope.

This data used is from Kaggle's [Heart Failure Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction).

## Data Preparation

1. Converted categorical variables into factors.
2. Treated cholesterol and resting blood pressure values of zero as missing measurements.
3. Checked missing values using `mice`.
4. Created a stratified **80% training / 20% testing** split.
5. Replaced missing cholesterol and blood pressure measurements with medians calculated from the training data only. The same training medians were applied to the test data.

## Models and Evaluation

Three logistic regression models were compared:

- **Full model:** All 11 predictors.
- **AIC model:** Eight predictors selected using stepwise AIC.
- **BIC model:** Six predictors selected using stepwise BIC.

I used **5-fold cross-validation** on the training data. Each round trained the model on four groups and checked its predictions on the remaining group.

### Cross-Validation Results

| Model | Predictors | Accuracy |
|---|---:|---:|
| Full | 11 | **85.58%** |
| AIC | 8 | 85.17% |
| BIC | 6 | 85.30% |

The full model had the highest cross-validation accuracy, but the differences were small.

### Test Results

| Metric | Full model | BIC model |
|---|---:|---:|
| Accuracy | **88.52%** | 87.43% |
| Sensitivity | **94.06%** | 91.09% |
| Specificity | 81.71% | **82.93%** |
| ROC-AUC | 0.9388 | 0.9397 |

- **Accuracy:** How often predictions were correct.
- **Sensitivity:** How many patients with heart disease were correctly identified.
- **Specificity:** How many patients without heart disease were correctly identified.
- **ROC-AUC:** How well the model separates patients with and without heart disease across different prediction thresholds. Higher is better.

## Key Findings

- The full model had slightly higher test accuracy and identified more heart disease cases at the chosen threshold.
- The BIC model used only six predictors and performed almost as well.
- Both models had ROC-AUC values around **0.94**, which suggests that there strong separation between the two groups.

## Limitations

- Median imputation replaces missing measurements with a single value, which can affect relationships in the data - particularly because it's unknown if data is MAR or MNAR.
- Imputation and variable selection were done pre- cross-validation, so cross-validation results may a little optimistic.

## Libraries

- **caret:** Cross-validation and model evaluation
- **mice:** Exploring missing values
- **pROC:** ROC curves and AUC
- **Base R:** Logistic regression and stepwise selection
