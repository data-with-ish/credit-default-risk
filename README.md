# Credit Default Risk: Who Should a Lender Approve?

A Python project that predicts loan default and turns the prediction into an approval rule based on business cost, not accuracy alone.

## Business question
Approving a borrower who defaults is far more expensive than turning away a good one. The dataset's documentation sets the ratio at **5 to 1**. Which cut-off gives the lowest total cost?

## Data
[Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data), UCI Machine Learning Repository, by Hans Hofmann, licensed CC BY 4.0. It has 1,000 loan applications, 30% of them bad. It is an old, small, widely used teaching dataset.

## Method
1. Decode the main categorical fields and leave out age, sex/marital status and foreign-worker status.
2. Hold out 20% as a test set.
3. Compare three models with 5-fold cross-validation.
4. Choose the approval cut-off on training data only.
5. Measure cost and risk drivers on the test set.

## Results

**Across 20 different train/test splits**, the tuned model cost 109 units on average, against 140 for rejecting everyone (about 22% less).

| Model (20 splits) | Test AUC, mean (range) | Cost, mean (range) |
|---|---|---|
| Gradient boosting | 0.785 (0.737 to 0.836) | 109 (86 to 133) |
| Logistic regression | 0.783 (0.697 to 0.835) | 111 (88 to 169) |

The two models are practically tied on average. Logistic regression is easier to explain to a lender; gradient boosting was steadier in cost. It beat "reject everyone" in all 20 splits, logistic regression in 19.

### One split in detail

| Model | Cross-validated AUC |
|---|---|
| Logistic regression | 0.768 |
| Random forest | 0.788 |
| Gradient boosting | 0.793 |

Gradient boosting scored highest, only marginally ahead of random forest. Its test AUC is 0.783.

| Lending policy (200 test applicants) | Cost units |
|---|---|
| Approve everyone | 300 |
| Model, 0.50 cut-off | 183 |
| Reject everyone | 140 |
| Model, 0.15 cut-off | 113 |

- The tuned cut-off costs **19% less than rejecting everyone**, the cheapest do-nothing policy.
- At 0.50 the model does worse than rejecting everyone, so the cut-off matters as much as the model.
- Trade-off: it approves only 34.5% of applicants and rejects 56% of good ones. A real lender would also weigh lost revenue and customers.
- Default rate among approved applicants is 10.1%, against 30% overall.
- Checking account status is the strongest risk driver, followed by loan duration and purpose.

## The approval decision in pictures

![Cost at every cut-off](outputs/cost_curve.png)

The chosen cut-off comes from training data, so it need not be the lowest point on the test curve.

![Predicted risk by outcome](outputs/score_distribution.png)
![Decisions at the cut-off](outputs/confusion_matrix.png)
![Calibration](outputs/calibration.png)

With 200 test applicants, the calibration curve is only a rough check.

![Results across splits](outputs/stability.png)

## Fairness check by age

Age is not a model input, but outcomes still differ (gradient boosting, pooled over the 20 splits):

| Age group | Rejected | Good borrowers rejected | Actual default rate |
|---|---|---|---|
| 25 and under (186 applicants) | 76% | 65% | 43% |
| Over 25 (802 applicants) | 65% | 55% | 27% |

Younger applicants default more often here, but good borrowers in that group are also turned away more often. A real lender would need to review this before using the model. Only age was audited.

![Outcomes by age group](outputs/fairness_by_age.png)

## What the logistic regression says

![Logistic regression effects](outputs/logistic_effects.png)

These are associations. Some look backwards: a "critical account" history goes with *lower* risk, a known quirk of this dataset that should be questioned before any real use.

![Lending cost by policy](outputs/policy_costs.png)
![Top risk drivers](outputs/risk_drivers.png)
![Default rate by checking status](outputs/default_rate_by_checking.png)
![ROC curve](outputs/roc_curve.png)

## Run it
```bash
pip install -r requirements.txt
python credit_risk.py   # trains the models and rewrites outputs/
pytest                  # runs the checks
```

## Project structure
```
credit_risk.py   data loading, models, cost-based cut-off, charts
data/            raw dataset
notebooks/       walkthrough with results
outputs/         tables and charts
tests/           automated checks
```

## Limitations
- The test set is small, so the figures can shift noticeably with a different split.
- Removing sensitive fields does not guarantee fairness, since other fields can act as proxies.
- The data only covers applicants and terms from decades ago. Do not use this model for real lending decisions.
