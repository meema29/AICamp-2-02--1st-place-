# Salary Category Prediction

## Project overview

This project predicts the **salary category** of job postings using structured company/job metadata and text-derived features.

The task is a **4-class classification problem** where each job posting must be assigned to one of the following classes:

- `High`
- `Low`
- `Medium-High`
- `Medium-Low`

The notebook builds a complete machine learning pipeline that starts from raw job-posting data, performs feature engineering, trains several models, and finishes with an optimized stacked ensemble.

---

## Problem statement

Given a job posting and its related company information, the goal is to predict the target variable:

- **Target:** `Salary_Category`

This means the model learns the relationship between job title, job description, company attributes, location, industry, company size, revenue, and other metadata in order to estimate the salary bucket of each listing.

---

## Data description

The dataset is built around **job listings** and includes both job-level and company-level information.

### Main raw columns used

- `id`: unique identifier
- `Job Title`
- `Job Description`
- `Rating`
- `Company Name`
- `Location`
- `Headquarters`
- `Size`
- `Founded`
- `Type of ownership`
- `Industry`
- `Sector`
- `Revenue`
- `Competitors`
- `Easy Apply`
- `Job_Category`
- `Salary_Category` *(target in train only)*

### Dataset size used in the final pipeline

- **Training rows:** 8,721
- **Test rows:** 3,738
- **Final engineered features:** 51

---

## What is being predicted?

The model predicts the **salary class** for each job posting.

This is not a salary regression task. It is a **multiclass classification** task where the output is one of the four salary categories listed above.

---

## Steps followed in the notebook

### 1. Data loading
The notebook starts by loading:

- `train.csv`
- `test.csv`

The target labels are then mapped to numeric values for modeling:

- `High -> 0`
- `Low -> 1`
- `Medium-High -> 2`
- `Medium-Low -> 3`

---

### 2. Data cleaning and preprocessing

A unified `process()` function is applied to both train and test so that feature engineering remains consistent.

#### Company name cleaning
- Removed rating artifacts appended to company names
- Kept only the clean company name string

#### Location and headquarters splitting
- Split `Location` into:
  - `location_city`
  - `location_state`
- Split `Headquarters` into:
  - `hq_city`
  - `hq_state`

#### Geographic consistency feature
- Built `is_hq_location` to indicate whether the job is posted in the same state as company headquarters

#### Numeric conversions
- Converted `Rating` and `Founded` to numeric values
- Created `company_age = 2025 - Founded`

#### Easy Apply cleaning
- Standardized `Easy Apply` into a binary feature:
  - `easy_apply`

#### Industry and sector normalization
- Cleaned inconsistent casing / whitespace
- Replaced invalid placeholder values such as `-1` or missing-like text

#### Ownership cleaning
- Standardized `Type of ownership`
- Derived:
  - `ownership_type`
  - `ownership_category` (`Public`, `Private`, `Other`)

#### Company size engineering
- Converted `Size` into an ordinal scale:
  - from small companies to `10000+ employees`

#### Revenue engineering
- Parsed revenue ranges into numeric values
- Created:
  - `revenue_numeric`
  - `log_revenue`

#### Competitor features
- Built:
  - `has_competitors`
  - `n_competitors`

---

### 3. Feature engineering from job title

The job title was cleaned and used to derive seniority and role signals.

#### Seniority-related binary features
- `is_senior`
- `is_junior`
- `is_lead`
- `is_manager`
- `is_intern`
- `is_staff`

#### Role extraction
The title was mapped into coarse role groups such as:

- `data_scientist`
- `ml_engineer`
- `data_engineer`
- `data_analyst`
- `business_analyst`
- `analyst_other`
- `other`

---

### 4. Feature engineering from job description

Keyword-based indicators were extracted from the job description.

#### Technical skill keywords
Binary flags were created for tools / technologies such as:

- Python
- SQL
- Spark
- AWS
- Azure
- GCP
- TensorFlow
- PyTorch
- Tableau
- Power BI
- Scala
- Hadoop
- Kafka
- Docker
- Kubernetes
- MLOps

A summary feature was also created:

- `desc_n_tech`: count of detected technical keywords

#### Compensation / benefits keywords
Binary indicators were added for terms such as:

- competitive salary
- equity
- stock
- bonus
- 401k
- comprehensive benefits

#### Text size feature
- `desc_length`: number of words in the description

---

### 5. Encoding categorical information

#### One-hot encoding
- `Job_Category` was one-hot encoded

#### Label encoding
High-cardinality categorical columns were label-encoded jointly on train and test:

- `Industry_clean`
- `Sector_clean`
- `ownership_type`
- `ownership_category`
- `location_state`
- `hq_state`
- `title_role`

---

### 6. Final feature matrix construction

The final matrix combines:

- engineered numeric features
- title-based indicators
- description keyword indicators
- encoded categorical variables
- one-hot job-category variables

Missing values were filled with `-1` before training.

---

### 7. Train / validation split

A stratified split was used to preserve class balance:

- **Train split:** 6,976 rows
- **Validation split:** 1,745 rows

Evaluation metric:
- **Macro F1-score**

This metric is appropriate because the task is multiclass and gives equal importance to each class.

---

## Models tried

The notebook contains a few exploratory attempts early on, then a cleaner final pipeline.

### Early experiments
- XGBoost
- Random Forest (an exploratory regressor-based attempt appears in the notebook, but it is not part of the final valid approach)
- LightGBM baseline

### Final tuned base models
Using Optuna for hyperparameter optimization, the following models were trained:

- **XGBoost**
- **LightGBM**
- **CatBoost**
- **Random Forest**

### Final ensemble approach
The best final system is a **stacked ensemble**:

1. Train the four base models with cross-validation
2. Generate out-of-fold class probabilities
3. Use those probabilities as meta-features
4. Train a **LightGBM meta-learner**
5. Retrain base models on full data and produce final predictions

---

## Performance

### Single-model LightGBM pipeline
- **Best CV Macro F1:** `0.4768`
- **Holdout Macro F1:** `0.4760`

### Tuned XGBoost pipeline
- **Best CV Macro F1:** `0.4785`
- **Holdout Macro F1:** `0.4720`

### Out-of-fold scores of base models in the stacking setup
- **XGBoost OOF F1-macro:** `0.4810`
- **LightGBM OOF F1-macro:** `0.4788`
- **CatBoost OOF F1-macro:** `0.4786`
- **Random Forest OOF F1-macro:** `0.4848`

### Final stacked ensemble
- **Best meta-learner CV Macro F1:** `0.4914`
- **Final stack holdout Macro F1:** `0.4932`

**Best final reported performance in the notebook:** `0.4932` macro F1 on the holdout validation set.

---

## Why the final model performed best

The stacked model improved over single models because it combined complementary strengths:

- boosting models captured nonlinear feature interactions well
- random forest added diversity to the ensemble
- the meta-learner learned how to combine model probabilities more effectively than simple averaging

---

## Output

The final pipeline generates a submission file with predictions for the test set.

Examples of generated files in the notebook include:

- `submission.csv`
- `submission_xgb.csv`
- `submission_ST.csv`

---

## Reproducibility notes

To reproduce the final result, use the **final full pipeline and stacking section** of the notebook, not the earliest exploratory cells.

Main libraries used:
- pandas
- numpy
- scikit-learn
- lightgbm
- xgboost
- catboost
- optuna

Evaluation metric:
- macro F1-score

Cross-validation:
- stratified K-fold

---

## Summary

In short, this project predicts job salary categories from job posting metadata and text-derived signals. The workflow includes data cleaning, structured feature engineering, keyword extraction from job descriptions, categorical encoding, Optuna hyperparameter tuning, and a stacked ensemble of XGBoost, LightGBM, CatBoost, and Random Forest. The best reported result in the notebook is a **macro F1-score of 0.4932** on the holdout set.
