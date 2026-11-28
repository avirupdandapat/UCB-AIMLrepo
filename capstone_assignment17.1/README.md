# Bank Marketing Campaign: Classifier Comparison

**Practical Application Assignment 17.1** · [Notebook](notebooks/bank_marketing_analysis.ipynb)

## Business Problem

A Portuguese bank ran 17 telephone campaigns (May 2008 to November 2010) to sell term deposits. Most calls fail, and each one costs agent time. The goal is to **rank clients before the call** by how likely they are to subscribe, so agents work the most promising clients first.

## Data

| | |
|---|---|
| File | `data/bank-full.csv` ([UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), Moro et al., 2014) |
| Rows | 41,188 contacts (41,176 after removing 12 exact duplicates) |
| Features | 20 inputs: client attributes, campaign contact details and 5 economic indicators |
| Target | `y`: subscribed (11.3% yes), an imbalance of about 7.9 : 1 |

**Data preparation**

- **`duration` is dropped.** Call length is only known after the call, and on its own it scores ROC-AUC 0.82 because it leaks the outcome. Keeping it would make the model unusable for deciding whom to call.
- **`pdays = 999`** ("never contacted") is replaced by a binary `prev_contacted` flag.
- **`unknown`** values are kept as their own category.
- **All categorical features are one-hot encoded**, with numeric features standardised, inside a scikit-learn `ColumnTransformer` + `Pipeline` fitted on training data only.

## Approach

1. **Bank-client features only** (age, job, marital, education, default, housing, loan): baseline, simple logistic regression, then all four models with **default settings**, comparing train time and accuracy.
2. **All pre-call features** (still no `duration`): Logistic Regression, KNN, Decision Tree and SVM tuned with `GridSearchCV` (5-fold stratified, scoring = ROC-AUC, `class_weight='balanced'` where supported).
3. **Same 80/20 stratified test set** (8,236 clients) for every model.

## Results

### Default settings, bank-client features only

| Model | Train Time (s) | Train Accuracy | Test Accuracy | Test ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.06 | 0.887 | 0.887 | **0.648** |
| KNN | 0.03 | 0.890 | 0.877 | 0.593 |
| Decision Tree | 0.51 | 0.918 | 0.863 | 0.584 |
| SVM | 52.7 | 0.888 | 0.888 | 0.585 |
| *Baseline (always "no")* | – | – | *0.887* | *0.500* |

Accuracy can't separate the models: they all sit at the baseline. Client demographics alone give only a weak signal. The unpruned Decision Tree overfits, and SVM trains about 850× slower than Logistic Regression for no gain.

### Tuned models, all pre-call features (no `duration`)

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Recall (yes) | Precision (yes) | Top-20% capture | Fit time (s) |
|---|---|---|---|---|---|---|---|
| Decision Tree (depth 10) | 0.785 ± 0.011 | 0.804 | 0.466 | 0.635 | 0.360 | 63.8% | 0.1 |
| **Logistic Regression (C = 0.1)** | **0.791 ± 0.008** | 0.800 | 0.445 | 0.647 | 0.358 | 64.3% | 0.3 |
| KNN (k = 101) | 0.784 ± 0.009 | 0.796 | 0.450 | 0.208 | 0.668 | 64.8% | 0.1 |
| SVM (RBF, C = 1, γ = 0.01) | 0.772 ± 0.033\* | 0.782 | 0.403 | 0.639 | 0.367 | 64.4% | 63.3 |

\*The SVM grid search ran on an 8,000-row stratified subsample because one fit takes about 1 minute; the final model was refit on the full training set. Train times will vary slightly between runs.

![ROC and cumulative gains](images/roc_and_gains.png)

### Imbalance, speed and interpretability

| Model | Handles imbalance | Training speed | Interpretability |
|---|---|---|---|
| Logistic Regression | Yes (`class_weight`) | Sub-second | **High**: coefficients and odds ratios |
| Decision Tree | Yes (`class_weight`) | Sub-second | High when shallow; the tuned depth-10, 82-leaf tree is not practical to read |
| KNN | **No** class weighting (21% recall) | No training; slow prediction | **Low**: no coefficients or rules |
| SVM (RBF) | Yes (`class_weight`) | **Slowest** (about 1 min per fit) | **Low**: no per-feature coefficients, no native probabilities |

## Recommended Model: Logistic Regression

- **Ranking is as good as the best.** The test ROC-AUC is within 0.004 of the Decision Tree, which is smaller than the CV spread. LR has the **highest and most stable CV score** (0.791 ± 0.008).
- **It is explainable.** Odds ratios tell the campaign team why a client ranks high. The tree only matches it at 82 leaves.
- **It handles imbalance** (65% recall with `class_weight='balanced'`) and **retrains in under a second** before each campaign.
- **Use it to rank.** Class weighting inflates the probabilities, so sort clients by score and calibrate before treating scores as true probabilities.

**Deployment:** score every prospect with the Logistic Regression model before each campaign and call from the top of the list. On the held-out test set:

- The **top 10%** of the list converted at **50.4%**, against 11.3% on average (**4.5× lift**).
- Calling the **top 12%** reaches **half** of all subscribers, and the **top 20%** reaches **64%**.

## Business Insights

All of these come from pre-call data and are rates computed on the full dataset.

| Insight | Evidence | Action |
|---|---|---|
| Previous success is the strongest client signal | `poutcome = success`: **65.1%** subscribe vs 11.3% average (**5.8×**) | Call past subscribers first |
| Mobile beats landline | Cellular **14.7%** vs telephone **5.2%** (**2.8×**) | Prefer mobile numbers; collect them |
| Students and retirees convert best | Students **31.4%**, retired **25.3%**, blue-collar **6.9%** | Tailor offers and scripts by segment |
| The economy drives demand | `nr.employed` < 5,090: **44.5%** vs > 5,150: **4.8%** (**9×**) | Scale campaign volume with the rate environment |
| May is over-called | May: 33% of all calls at **6.4%**; Mar/Sep/Oct/Dec: **44–51%** on about 2,000 calls | Spread calls across the year |

![Subscription rates](images/subscription_rates.png)
![Logistic Regression odds ratios](images/lr_odds_ratios.png)

## Next Steps

1. Choose the call cut-off on the ranked list from call cost and deposit value, not the 0.5 threshold.
2. Validate on later campaigns (a time-ordered split), because economic conditions shift over time.
3. Try gradient boosting with SHAP values for possible AUC gains that stay explainable.
4. Reduce multicollinearity among the economic indicators (|r| up to 0.97) for cleaner coefficients.
5. Retrain when macro conditions change.

## Repository Structure

```
capstone_assignment17.1/
├── README.md                              ← this file
├── data/
│   └── bank-additional-full.csv           ← UCI dataset (41,188 rows, semicolon-delimited)
├── images/
│   ├── roc_and_gains.png
│   ├── subscription_rates.png
│   └── lr_odds_ratios.png
└── notebooks/
    └── bank_marketing_analysis.ipynb      ← full analysis (Problems 1–11 + recommendation)
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # .venv is git-ignored
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
cd notebooks && jupyter notebook bank_marketing_analysis.ipynb
```

Tested with Python 3.13, scikit-learn 1.9, pandas 3.0. A full run takes about 6 minutes, mostly SVM.
