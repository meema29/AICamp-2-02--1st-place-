# 🧠 NLP Multiclass Sentiment Classification

## 📌 Project Overview
This project tackles a **multiclass text classification problem** where the goal is to classify text into three sentiment categories:
- **Negative**
- **Neutral**
- **Positive**

The project combines **classical NLP techniques (TF-IDF)** with **advanced ensemble methods (Boosting + Stacking)** to improve predictive performance.

---

## 📊 Dataset Description
- Input: Raw text data (user-generated content / sentences)
- Output: Sentiment label (`negative`, `neutral`, `positive`)

### Feature Construction
The pipeline builds a **hybrid feature space**:
- **TF-IDF vectors** (high-dimensional sparse representation)
- **Custom linguistic features** from SpaCy preprocessing

Final feature matrix:
- Train shape: `(7038, 6437)`
- Validation shape: `(1760, 6437)`

---

## 🎯 Problem Statement
We aim to:
> Predict the sentiment class of a given text input.

This is a **supervised multiclass classification task**.

---

## ⚙️ Methodology

### 1. Text Preprocessing
- Cleaning (basic normalization)
- Stopword removal
- Tokenization using SpaCy
- Feature extraction via custom transformer

---

### 2. Feature Engineering
- TF-IDF vectorization
- Additional handcrafted linguistic features
- Final matrix:
```python
X_all = hstack([TF-IDF, extra_features])
```

---

### 3. Models Tried

#### 🔹 Classical Boosting (Dense)
- AdaBoost (Decision Trees)
- Gradient Boosting

#### 🔹 Tree Boosting (Sparse-friendly)
- LightGBM
- XGBoost (attempted)

#### 🔹 Linear & Probabilistic Models (Stacking)
- Logistic Regression
- Calibrated Linear SVM
- SGD Classifier
- Complement Naive Bayes

---

### 4. Ensemble Strategy (Stacking)
- Out-of-Fold predictions with Stratified K-Fold
- Meta-learner: Logistic Regression

---

## 📈 Model Performance

### AdaBoost
- Accuracy: **0.546**
- Macro F1: **0.54**

### Gradient Boosting (Best)
- Accuracy: **0.579**
- Macro F1: **0.58**

### LightGBM
- Accuracy: **0.542**
- Macro F1: **0.54**

---

## 📊 Observations
- Neutral class easiest to predict
- Positive class hardest (low recall)
- Sparse data challenges tree models

---

## 🚀 Key Insights
- TF-IDF + linear models are strong baselines
- Stacking improves generalization

---

