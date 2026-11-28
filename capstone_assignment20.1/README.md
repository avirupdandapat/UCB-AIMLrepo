# Indian Two-Wheeler Market Assessment — Capstone 20.1

## Purpose

This repository demonstrates an end-to-end data-science workflow for a two-wheeler dataset: data-quality checks, exploratory analysis, resale-price regression, leakage auditing, demand classification, cross-validation, hyperparameter tuning, and exploratory clustering.

> **Data limitation:** `bike_sales_india.csv` should be treated as a **synthetic / simulated coursework dataset**, not as verified real Indian market data. The file contains highly regular brand/fuel distributions and very similar state profiles. Conclusions therefore demonstrate analytical methods rather than real market behavior.

## Research question

Which factors are associated with two-wheeler resale value in this dataset, and what can a leakage-safe modeling workflow demonstrate about a derived demand label?

## Repository contents

| File | Description |
|---|---|
| `bike_sales_india.csv` | Input dataset used by the notebook. |
| `Indian_Two_Wheeler_EDA_Corrected.ipynb` | Corrected, executed notebook containing data checks, leakage audit, baselines, cross-validation, tuning, regression, classification, and exploratory clustering. |
| `README_Corrected.md` | This documentation file. |

Do not commit `.DS_Store`, `.ipynb_checkpoints/`, virtual environments, or notebook `pip install` output.

## Key corrections made

### 1. Dataset framing
The analysis no longer describes the CSV as verified real-world market data. Patterns in the file are consistent with synthetic/simulated generation, so the project is framed as a methods demonstration.

### 2. Demand-target leakage
The earlier `high_demand` label was generated from counts at `state × brand × segment`, while `segment` was engineered from `fuel_type` and `engine_capacity`. This created a strong target shortcut.

For the corrected classification experiment, the following are excluded from predictors:

- `state`
- `brand`
- `segment`
- `fuel_type`
- `engine_capacity`
- `model`

The notebook also states that a genuine demand study should use an independently observed outcome such as monthly sales or registrations over time.

### 3. Naive baselines
The corrected analysis includes:

- Mean predictor baseline for resale-price regression.
- Majority-class baseline for demand classification.

In this dataset, the majority classifier is expected to achieve about 62.8% accuracy, so trained classifiers must be judged against that baseline rather than accuracy alone.

### 4. Cross-validation and tuning
Models are evaluated with 5-fold cross-validation. Small `GridSearchCV` grids are included for Gradient Boosting regression and classification.

### 5. Numerical stability
Numeric predictors are standardized inside `ColumnTransformer` pipelines before Linear Regression and Logistic Regression. The notebook contains no `pip install` cell and avoids carrying installation logs into the submission.

### 6. Clustering interpretation
The 10 state profiles are very similar. The notebook reports their coefficients of variation and silhouette scores, and explicitly treats K-Means as an exploratory methods demonstration rather than evidence of meaningful state market segments.

## How to run

Place these files in the same directory:

```text
bike_sales_india.csv
Indian_Two_Wheeler_EDA_Corrected.ipynb
README_Corrected.md
```

Then open the notebook and run all cells in a Python environment with:

```text
numpy
pandas
matplotlib
seaborn
scikit-learn
jupyter
```

## Submission interpretation

The strongest defensible result is the resale-price modeling workflow. The original demand-classification result should not be used as a business conclusion because the previous target definition leaked through engineered segment inputs. The corrected classification section is retained to demonstrate leakage prevention, baseline comparison, cross-validation, and model tuning.

## Recommended next step for a real project

Use a genuine longitudinal dataset containing actual sales or registration counts by month, state, brand, and model. Define demand from future observed sales and evaluate with a time-based holdout. This would allow the project to make market conclusions rather than methods-only conclusions.
