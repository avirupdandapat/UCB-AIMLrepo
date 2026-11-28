# Bank Marketing Campaign: Classifier Comparison

**Practical Application Assignment 17.1** · [Notebook](notebooks/bank_marketing_analysis.ipynb)

## Business Problem

A Portuguese bank ran 17 telephone campaigns (May 2008 to November 2010) to sell term deposits. Most calls fail, and each one costs agent time. The goal is to **rank clients before the call** by how likely they are to subscribe, so agents work the most promising clients first.

## Data

| | |
|---|---|
| File | `data/bank-full.csv` ([UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), Moro et al., 2014) |
| Rows | 45,211 contacts (no duplicates) |
| Features | 16 inputs: client attributes (age, job, marital, education, default, balance, housing, loan) and contact/campaign details (contact, day, month, duration, campaign, pdays, previous, poutcome) |
| Target | `y`: subscribed (11.7% yes), an imbalance of about 7.5 : 1 |

**Data preparation**

- **`duration` is dropped.** Call length is only known after the call, and on its own it scores ROC-AUC 0.81 because it leaks the outcome. Keeping it would make the model useless for deciding whom to call.
- **`pdays = -1`** ("never contacted", 82% of rows) is replaced by a binary `prev_contacted` flag.
- **`unknown`** values (in job, education, contact and poutcome) are kept as their own category.
- **All categorical features are one-hot encoded**, with numeric features standardised, inside a scikit-learn `ColumnTransformer` + `Pipeline` fitted on training data only.

## Approach

1. **Bank-client features only**: baseline, simple logistic regression, then all four models with **default settings**, comparing train time and accuracy.
2. **All pre-call features** (still no `duration`): Logistic Regression, KNN, Decision Tree and SVM tuned with `GridSearchCV` (scoring = ROC-AUC, `class_weight='balanced'` where supported). Every model is then scored on the **same 5-fold CV of the full training set**.
3. **Same 80/20 stratified test set** (9,043 clients) for every model.

## Results

### Default settings, bank-client features only

| Model | Train Time (s) | Train Accuracy | Test Accuracy | Test ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.08 | 0.883 | 0.883 | **0.666** |
| KNN | 0.03 | 0.897 | 0.872 | 0.645 |
| Decision Tree | 0.83 | 0.987 | 0.834 | 0.624 |
| SVM | 73.3 | 0.883 | 0.883 | 0.575 |
| *Baseline (always "no")* | – | – | *0.883* | *0.500* |

Accuracy can't separate the models: they all sit at the baseline. The unpruned Decision Tree overfits (98.7% train vs 83.4% test), and SVM trains about 1,000× slower than Logistic Regression.

### Tuned models, all pre-call features (no `duration`)

| Model | 5-fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Recall (yes) | Precision (yes) | F1 (yes) | Top-20% capture | Fit time (s) |
|---|---|---|---|---|---|---|---|---|
| **SVM (RBF, C = 10, γ = 0.01)** | **0.783 ± 0.006** | **0.791** | **0.421** | 0.579 | 0.378 | **0.458** | **60.3%** | 54.0 |
| Decision Tree (depth 10) | 0.773 ± 0.004 | 0.773 | 0.406 | 0.613 | 0.299 | 0.402 | 58.3% | 0.2 |
| Logistic Regression (C = 0.1) | 0.764 ± 0.003 | 0.773 | 0.409 | 0.635 | 0.268 | 0.377 | 56.1% | 0.2 |
| KNN (k = 101, distance) | 0.766 ± 0.005 | 0.772 | 0.405 | 0.119 | 0.724 | 0.205 | 57.3% | 0.1 |

SVM hyperparameters were searched on an 8,000-row stratified subsample (one fit takes about 1 minute). Its CV score above uses the same full-training-set folds as the other models. Train times vary slightly between runs.

![ROC and cumulative gains](images/roc_and_gains.png)

### Imbalance, speed and interpretability

| Model | Handles imbalance | Training speed | Interpretability |
|---|---|---|---|
| Logistic Regression | Yes (`class_weight`) | Sub-second | **High**: coefficients and odds ratios |
| Decision Tree | Yes (`class_weight`) | Sub-second | High when shallow; the tuned 168-leaf tree is not practical to read |
| KNN | **No** class weighting (12% recall) | No training; slow prediction | **Low**: no coefficients or rules |
| SVM (RBF) | Yes (`class_weight`) | **Slowest** (about 1 min per fit) | **Low**: no coefficients or probabilities; global view only via permutation importance |

## Recommended Model: SVM (RBF)

The objective is to **rank clients before calling**, so ranking quality decides.

- **It ranks best, consistently.** CV ROC-AUC is **0.783 ± 0.006**, against at most 0.773 for the others. Test ROC-AUC is **0.791**, a lead of 0.018–0.019, about three times the fold-to-fold spread.
- **It finds more subscribers for the same calls.** The top 20% of the list reaches **60.3%** of subscribers, against 56.1% with Logistic Regression.
- **It handles the imbalance.** It has the best F1 on subscribers (0.458) using `class_weight='balanced'`.
- **Its cost is acceptable.** Training takes about 1 minute, which is fine for scoring once before each campaign. Use the scores to rank, and calibrate them if true probabilities are ever needed.
- **Trade-off accepted:** no explanation for individual predictions. Permutation importance shows **month, contact channel, previous contact / outcome, day and housing loan** drive the ranking.

![SVM permutation importance](images/svm_permutation_importance.png)

**Deployment:** score every prospect with the SVM before each campaign and call from the top of the list. On the held-out test set:

- The **top 10%** of the list converted at **50.7%**, against 11.7% on average (**4.3× lift**).
- Calling the **top 13%** reaches **half** of all subscribers, and the **top 36%** reaches **75%**.

**Caveat:** `month` and `day` rank among the top features and together identify *when* a campaign ran. A time-based validation should confirm the lead holds on future campaigns before rollout.

## Business Insights

All of these come from pre-call data and are rates computed on the full dataset.

| Insight | Evidence | Action |
|---|---|---|
| Past success is the strongest client signal | `poutcome = success`: **64.7%** vs 11.7% average (**5.5×**) | Call previous subscribers first |
| Contact data quality matters | Unknown channel: **4.1%** vs cellular **14.9%** | Capture a valid mobile number before calling |
| Students and retirees convert best | **28.7%** and **22.8%**, against **7.3%** for blue-collar | Tailor offers and scripts by segment |
| Free cash flow helps | No housing loan **16.7%** vs **7.7%**; top balance quartile (> €1,428) **16.2%** vs bottom (< €72) **7.2%** | Prioritise clients without loans and with higher balances |
| May is over-called | May: **30%** of calls at **6.7%**; Mar/Sep/Oct/Dec: **44–52%** on about 2,000 calls | Spread campaign volume across the year |

![Subscription rates](images/subscription_rates.png)

## Next Steps

1. Choose the call cut-off on the ranked list from call cost and deposit value, not the default threshold.
2. **Validate on a time-based split** (train on earlier campaigns, test on later ones). This is the priority given the importance of `month`/`day`.
3. Add economic context: the `bank-additional-full.csv` version of this data includes five macro indicators that strongly predict demand.
4. Try gradient boosting with SHAP values for possible AUC gains that stay explainable.
5. Retrain each campaign season and monitor drift.

## Repository Structure

```
capstone_assignment17.1/
├── README.md                              ← this file
├── data/
│   └── bank-full.csv                      ← UCI dataset (45,211 rows, semicolon-delimited)
├── images/
│   ├── roc_and_gains.png
│   ├── subscription_rates.png
│   └── svm_permutation_importance.png
└── notebooks/
    └── bank_marketing_analysis.ipynb      ← full analysis (Problems 1–11 + recommendation)
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # .venv is git-ignored
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
cd notebooks && jupyter notebook bank_marketing_analysis.ipynb
```

Tested with Python 3.13, scikit-learn 1.9, pandas 3.0. A full run takes about 9 minutes, mostly the SVM fits and CV.
