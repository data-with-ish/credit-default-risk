"""Credit default risk: which loan applications should a lender approve?"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
SEED = 42
# Cost matrix published with the dataset: approving a bad loan is 5x worse
# than rejecting a good applicant.
COST_BAD_APPROVED, COST_GOOD_REJECTED = 5, 1

COLUMNS = [
    "checking_status", "duration_months", "credit_history", "purpose", "credit_amount",
    "savings", "employment_since", "installment_rate_pct", "personal_status_sex",
    "other_debtors", "residence_since", "property", "age", "other_installment_plans",
    "housing", "existing_credits", "job", "dependents", "telephone", "foreign_worker", "target",
]
# Sensitive attributes: a lender should not score applicants on these.
EXCLUDED = ["personal_status_sex", "age", "foreign_worker"]

LABELS = {
    "checking_status": {"A11": "below 0 DM", "A12": "0-200 DM", "A13": "200+ DM", "A14": "no account"},
    "credit_history": {"A30": "no credits / all paid", "A31": "all paid at this bank",
                       "A32": "paying on time", "A33": "past delays", "A34": "critical account"},
    "savings": {"A61": "below 100 DM", "A62": "100-500 DM", "A63": "500-1000 DM",
                "A64": "1000+ DM", "A65": "unknown / none"},
}


def load_data(path=ROOT / "data" / "german_credit.csv"):
    df = pd.read_csv(path, header=None, names=COLUMNS)
    df["default"] = (df.pop("target") == 2).astype(int)  # source: 1 = good, 2 = bad
    return df.replace(LABELS)


def build_pipeline(model, X):
    categorical = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    numeric = [c for c in X.columns if c not in categorical]
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", StandardScaler(), numeric),
    ])
    return make_pipeline(prep, model)


def lending_cost(y_true, prob, threshold):
    """Total cost when applicants with default probability >= threshold are rejected."""
    _, fp, fn, _ = confusion_matrix(y_true, prob >= threshold, labels=[0, 1]).ravel()
    return int(fn * COST_BAD_APPROVED + fp * COST_GOOD_REJECTED)


def run():
    df = load_data()
    X, y = df.drop(columns=["default", *EXCLUDED]), df["default"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = {
        "Logistic regression": LogisticRegression(C=0.5, max_iter=2000),
        "Random forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=3, random_state=SEED),
        "Gradient boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_depth=3, max_iter=150, random_state=SEED),
    }
    scores = {name: cross_val_score(build_pipeline(m, X), X_train, y_train, cv=cv, scoring="roc_auc")
              for name, m in models.items()}
    comparison = pd.DataFrame({"cv_auc_mean": {n: s.mean() for n, s in scores.items()},
                               "cv_auc_std": {n: s.std() for n, s in scores.items()}})
    best = comparison["cv_auc_mean"].idxmax()
    pipe = build_pipeline(models[best], X)

    # Pick the approval cut-off on training data only, so the test set stays unseen.
    oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    threshold = float(grid[np.argmin([lending_cost(y_train, oof, t) for t in grid])])

    pipe.fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]
    policies = pd.DataFrame({"test_cost": {
        "Approve everyone": lending_cost(y_test, prob, 1.01),
        "Reject everyone": lending_cost(y_test, prob, 0.0),
        "Model, 0.50 cut-off": lending_cost(y_test, prob, 0.5),
        f"Model, {threshold:.2f} cut-off": lending_cost(y_test, prob, threshold),
    }})
    importance = pd.Series(
        permutation_importance(pipe, X_test, y_test, scoring="roc_auc",
                               n_repeats=30, random_state=SEED).importances_mean,
        index=X.columns).sort_values(ascending=False)
    rejected = prob >= threshold
    summary = {
        "rows": len(df), "default_rate": float(y.mean()), "best_model": best,
        "test_auc": float(roc_auc_score(y_test, prob)), "threshold": threshold,
        "approval_rate": float((~rejected).mean()),
        "default_rate_approved": float(y_test[~rejected].mean()),
        "defaults_caught": float(rejected[y_test == 1].mean()),
        "good_rejected": float(rejected[y_test == 0].mean()),
    }
    return {"df": df, "comparison": comparison, "policies": policies, "importance": importance,
            "summary": summary, "model": pipe, "y_test": y_test, "prob": prob}


def save_outputs(r, out=ROOT / "outputs"):
    import matplotlib.pyplot as plt
    out.mkdir(exist_ok=True)
    r["comparison"].round(3).to_csv(out / "model_comparison.csv", index_label="model")
    r["policies"].to_csv(out / "policy_costs.csv", index_label="policy")

    def finish(name):
        plt.tight_layout()
        plt.savefig(out / name, dpi=150)
        plt.close()

    rate = r["df"].groupby("checking_status")["default"].mean().sort_values() * 100
    ax = rate.plot.barh(figsize=(7, 3.5), title="Default rate by checking account status")
    ax.set(xlabel="Default rate (%)", ylabel="")
    finish("default_rate_by_checking.png")

    RocCurveDisplay.from_predictions(r["y_test"], r["prob"], name=r["summary"]["best_model"],
                                     plot_chance_level=True)
    plt.title("ROC curve (test set)")
    finish("roc_curve.png")

    ax = r["policies"]["test_cost"].plot.barh(figsize=(7, 3.5), title="Lending cost on test set (lower is better)")
    ax.invert_yaxis()
    ax.set(xlabel="Cost units", ylabel="")
    finish("policy_costs.png")

    ax = r["importance"].head(8)[::-1].plot.barh(figsize=(7, 4), title="Top risk drivers")
    ax.set(xlabel="Drop in test AUC when shuffled")
    finish("risk_drivers.png")


if __name__ == "__main__":
    matplotlib.use("Agg")
    results = run()
    save_outputs(results)
    print(results["comparison"].round(3), results["policies"], results["importance"].head(8).round(3), sep="\n\n")
    print()
    for key, value in results["summary"].items():
        print(f"{key}: {value:.3f}" if isinstance(value, float) else f"{key}: {value}")
