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
| Model | Cross-validated AUC |
|---|---|
| Logistic regression | 0.768 |
| Random forest | 0.792 |
| Gradient boosting | 0.793 |

Gradient boosting scored highest, only marginally ahead of random forest. Its test AUC is **0.783**.

| Lending policy (200 test applicants) | Cost units |
|---|---|
| Approve everyone | 300 |
| Model, 0.50 cut-off | 183 |
| Reject everyone | 140 |
| **Model, 0.15 cut-off** | **113** |

- The tuned cut-off costs 38% less than the default 0.50 cut-off.
- At 0.50 the model does worse than rejecting everyone, so the cut-off matters as much as the model.
- **Trade-off:** it approves only 34.5% of applicants and rejects 56% of good ones. A real lender would also weigh lost revenue and customers.
- Default rate among approved applicants is 10.1%, against 30% overall.
- Checking account status is the strongest risk driver, followed by loan duration and purpose.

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
- Removing sensitive fields does not guarantee fairness, since other fields can act as proxies. No fairness audit was done.
- The data only covers applicants and terms from decades ago. Do not use this model for real lending decisions.
