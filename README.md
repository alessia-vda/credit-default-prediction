# Credit Default Prediction
### Binary Classification · R · Data Mining · Université Côte d'Azur (L3)

*Alessia Van der Auwermeulen — 2024–2025*

---

## Overview

This project builds a classification model to predict whether a bank client will default on a loan.  
The primary metric is **recall on the default class** — the goal is to minimise false negatives (avoid lending to clients who will not repay).

---

## Dataset

| File | Description |
|------|-------------|
| `credit_data_train.csv` | 6,000 labelled clients (default: Yes/No) |
| `credit_data_new_clients.csv` | 500 new clients to classify |

**Features:** age, education, employment tenure, address tenure, income, credit-to-debt ratio, card debt, other debts.

*Dataset provided as part of a university Data Mining course (Université Côte d'Azur, 2024–2025).*

---

## Methodology

**1. Preprocessing**
- Replaced encoded missing values (`999`) with `NA`, imputed with median
- Removed non-informative columns (`client`, `categorie`)
- Log-transformed skewed variables for visualisation
- Converted `education` to an ordered factor

**2. Exploratory Data Analysis**
- Boxplots, histograms coloured by default class
- Contingency tables, scatter plots
- Variable importance via Random Forest

**3. Feature Engineering**
Four derived variables were tested across all classifiers:

| Variable | Formula | Rationale |
|----------|----------|-----------|
| `Quotient_Emploi_Debcred` | `debcred / (emploi + 1)` | Financial pressure vs job stability |
| `Ratio_Credit_Revenu` | `debcred / revenus` | Debt burden relative to income |
| `Ratio_Dettes_Revenus` | `(debcred + debcarte + autres) / revenus` | Global indebtedness ratio |
| `Debcred_Autres` | `debcred + autres` | Simplified total debt |

**Result:** `Quotient_Emploi_Debcred` gave the most consistent improvement → retained in final model.

**4. Model Comparison**

| Classifier | Package | Accuracy | Recall (default) |
|------------|---------|:--------:|:----------------:|
| Decision Tree (rpart) | `rpart` | 78% | ~55% |
| Decision Tree (C5.0) | `C50` | 78% | ~55% |
| Decision Tree (tree) ✅ | `tree` | 77.8% | **61.3%** |
| SVM (radial) | `e1071` | 79% | ~45% |
| Naive Bayes | `naivebayes` | 75% | ~50% |
| Neural Network | `nnet` | 79.3% | ~50% |

**5. Final Model — `tree_tr2`**

Selected for its superior recall on the default class.
---

## How to Run

```r
install.packages(c("rpart", "rpart.plot", "C50", "tree", "e1071",
                   "naivebayes", "nnet", "randomForest", "ggplot2",
                   "gridExtra", "ROCR"))

source("credit_default_prediction.R")
```

---

## Key Takeaways

- A simple ratio (debt / employment tenure) improved recall consistently across all models
- Neural networks achieve the best accuracy but sacrifice recall — suboptimal in a risk context
- Interpretable decision trees can outperform black-box models when recall is the key metric

---

*L3 Mathematics — Data Mining · Université Côte d'Azur · 2024–2025*
