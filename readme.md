# IEEE-CIS Fraud Detection — Robust Ensemble Solution

## Overview

This repository contains a solution for the **IEEE-CIS Fraud Detection** Kaggle competition.  
The task is a **binary classification problem** (`isFraud`) evaluated using **ROC-AUC**.

The primary goal of this project was **not leaderboard hacking**, but building a **robust, time-aware and generalizable solution** that performs well on the **private leaderboard**, not just the public one.

The final solution is based on:
- careful **time-based validation**
- meaningful **feature engineering**
- **model diversification**
- a **low-correlation ensemble** of tree-based models

---

## Problem Description

Fraud detection is a classic example of a **non-stationary, highly imbalanced, real-world ML problem**:
- data distribution shifts over time
- many high-cardinality categorical identifiers
- missing values are informative
- public leaderboard is often misleading

Naive approaches often result in:
- strong public leaderboard performance
- weak private generalization

This project explicitly addresses these issues.

---

## Validation Strategy

### Time-based split
- Data is split using `TransactionDT`
- No random cross-validation
- No data leakage
- One fixed **forward-in-time validation split**

This setup mirrors a real production scenario:
> models are trained on past data and evaluated on future data

Validation ROC-AUC: **~0.912**, stable across experiments.

---

## Feature Engineering

Feature engineering focused on **robust, time-agnostic signals** rather than leaderboard-driven heuristics.

### Numerical Features
- `TransactionAmt`
- `TransactionDT`
- `D*`, `V*` features

### Categorical Handling

Two complementary strategies were used.

#### 1. Native categorical handling (CatBoost)
- raw categorical features (`card*`, `addr*`, `ProductCD`, `M*`)
- missing values preserved
- unseen categories handled naturally

#### 2. Frequency Encoding
- category frequencies computed **only on training data**
- mappings applied to validation and test sets
- unseen categories mapped to zero

**Examples:**
- `card1_freq`
- `addr1_freq`

These features turned out to be among the **most important** in the final models.

### Aggregated Features
Category-based aggregates were added to capture behavioral patterns:
- mean transaction amount per card
- standard deviation per card
- ratio features relative to historical behavior

**Examples:**
- `card1AmtMean`
- `card1AmtStd`
- `TransactionAmt / card1AmtMean`

These features are:
- time-agnostic
- stable across splits
- highly informative for fraud detection

### Time-based Aggregates (Important Note)
Day-based aggregates (e.g. mean transaction amount per day) were tested during experimentation.

**Empirical observations:**
- such features are sensitive to distribution shift
- often inflate public leaderboard score
- may hurt private leaderboard performance

**As a result:**
- they were not relied upon in the final solution
- feature importance analysis confirmed that models did not depend on them

---

## Models

### CatBoostClassifier
Two CatBoost models were trained:
- `depth=8`
- `depth=10`
- early stopping enabled
- `use_best_model=True`

**Validation ROC-AUC:** **~0.911–0.912**

Prediction correlation between the two models: **~0.99**

These models provide a strong and stable baseline.

### LightGBM
A separate LightGBM model was trained using:
- numerical features only
- categorical information injected via frequency encoding
- missing values left as-is

**Purpose:** introduce **model-level and feature-level diversity**

Correlation with CatBoost predictions: **~0.92**

This diversification proved crucial for improving private leaderboard performance.

---

## Ensemble Strategy

### Step 1 — CatBoost Averaging
cb_mean = 0.5 * CB_depth8 + 0.5 * CB_depth10

Due to very high correlation, this step mainly stabilizes predictions.

### Step 2 — Final Blend
final_pred = 0.6 * CatBoost + 0.4 * LightGBM

Blend weights were chosen based on:
- validation stability
- correlation analysis
- private leaderboard behavior

---

## Results

| Model | Public AUC | Private AUC |
|-------|------------|-------------|
| CatBoost only | ~0.924 | ~0.8956 |
| CatBoost + LightGBM | 0.9303 | 0.8995 |

**Key observations:**
- LightGBM provided a real private boost
- ensemble improved robustness, not just public score
- final solution reached top-100 public leaderboard

---

## Feature Importance Analysis
Feature importance was analyzed using CatBoost’s `PredictionValuesChange`.

**Top contributors included:**
- `card1_freq`
- `addr1_freq`
- `card1AmtMean`
- `card1AmtStd`
- `TransactionAmt`

**Notably:**
- time-based aggregates were not dominant
- handcrafted features showed consistent importance
- rankings were stable across different CatBoost depths

This confirms that feature engineering choices were sound and generalizable.

---

## Key Takeaways
- Public leaderboard is a poor proxy for generalization
- Time-aware validation is essential
- Feature robustness matters more than feature quantity
- Model diversity matters more than model count
- Prediction correlation is more important than individual AUC
- Simple, well-motivated features often outperform complex heuristics

---

## Repository Structure

- **notebooks/**
  - `exploring.ipynb` - training & feature engineering
  - `testing_kaggle.ipynb` - test inference & submission
- **features/**
  - `cat_cols.txt` - categorical columns
  - `freq_cols.txt` - frequency encoded columns  
  - `cb_features.txt` - CatBoost features
  - `lgb_features.txt` - LightGBM features
- `README.md` - this file
- `requirements.txt` - dependencies
- `.gitignore` - ignored files
Kaggle data, trained models, and generated artifacts are intentionally excluded from the repository.

---

## Reproducibility
1. Download the IEEE-CIS dataset from Kaggle
2. Place the data into a local `data/` directory
3. Run `exploring.ipynb` to train models and build features
4. Run `testing_kaggle.ipynb` to generate predictions and submission file

---

## Final Notes
This project prioritizes generalization and correctness over leaderboard exploitation.  
It reflects a real-world ML mindset rather than competition-specific tricks.

Feedback and discussion are welcome.