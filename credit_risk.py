"""Credit default risk: which loan applications should a lender approve?"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, confusion_matrix, roc_auc_score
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
    "purpose": {"A40": "new car", "A41": "used car", "A42": "furniture / equipment", "A43": "radio / TV",
                "A44": "appliances", "A45": "repairs", "A46": "education", "A47": "vacation",
                "A48": "retraining", "A49": "business", "A410": "other"},
    "employment_since": {"A71": "unemployed", "A72": "under 1 year", "A73": "1-4 years",
                         "A74": "4-7 years", "A75": "7+ years"},
    "other_debtors": {"A101": "none", "A102": "co-applicant", "A103": "guarantor"},
    "property": {"A121": "real estate", "A122": "savings plan / life insurance",
                 "A123": "car or other", "A124": "unknown / none"},
    "other_installment_plans": {"A141": "bank", "A142": "stores", "A143": "none"},
    "housing": {"A151": "rent", "A152": "own", "A153": "free"},
    "job": {"A171": "unemployed / unskilled non-resident", "A172": "unskilled resident",
            "A173": "skilled", "A174": "management / self-employed"},
    "telephone": {"A191": "none", "A192": "yes"},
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


def build_models():
    return {
        "Logistic regression": LogisticRegression(C=0.5, max_iter=2000),
        "Random forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=3, random_state=SEED),
        "Gradient boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_depth=3, max_iter=150, random_state=SEED),
    }


def pick_threshold(pipe, X_train, y_train, cv):
    """Cheapest approval cut-off, chosen from out-of-fold predictions on training data."""
    oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    return float(grid[np.argmin([lending_cost(y_train, oof, t) for t in grid])])


def repeated_splits(n_splits=20):
    """Repeat train/test on different splits to see how much the results move.

    Also records who gets rejected by age group. Age is never a model input.
    """
    df = load_data()
    X, y = df.drop(columns=["default", *EXCLUDED]), df["default"]
    results, audit = [], []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for seed in range(n_splits):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=seed)
        for name, model in build_models().items():
            if name == "Random forest":
                continue
            pipe = build_pipeline(model, X)
            threshold = pick_threshold(pipe, X_train, y_train, cv)
            prob = pipe.fit(X_train, y_train).predict_proba(X_test)[:, 1]
            results.append({"split": seed, "model": name, "test_auc": roc_auc_score(y_test, prob),
                            "cost": lending_cost(y_test, prob, threshold),
                            "reject_all_cost": lending_cost(y_test, prob, 0.0)})
            audit.append(pd.DataFrame({
                "model": name, "row": X_test.index,
                "age_group": np.where(df.loc[X_test.index, "age"] <= 25, "25 and under", "over 25"),
                "rejected": prob >= threshold, "default": y_test.to_numpy()}))
    audit = pd.concat(audit)
    groups = audit.groupby(["model", "age_group"])
    fairness = pd.DataFrame({
        "applicants": groups["row"].nunique(),
        "rejection_rate": groups["rejected"].mean(),
        "default_rate": groups["default"].mean(),
        # Share of borrowers who repaid but were still turned away.
        "good_rejected_rate": audit[audit["default"] == 0].groupby(["model", "age_group"])["rejected"].mean(),
    })
    return pd.DataFrame(results), fairness


def logistic_effects(X_train, y_train):
    """Logistic regression coefficients: positive raises predicted default risk."""
    pipe = build_pipeline(build_models()["Logistic regression"], X_train).fit(X_train, y_train)
    names = pipe[0].get_feature_names_out()
    coef = pd.Series(pipe[-1].coef_[0], index=[n.split("__", 1)[1] for n in names])
    return coef.sort_values()


def run():
    df = load_data()
    X, y = df.drop(columns=["default", *EXCLUDED]), df["default"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = build_models()
    scores = {name: cross_val_score(build_pipeline(m, X), X_train, y_train, cv=cv, scoring="roc_auc")
              for name, m in models.items()}
    comparison = pd.DataFrame({"cv_auc_mean": {n: s.mean() for n, s in scores.items()},
                               "cv_auc_std": {n: s.std() for n, s in scores.items()}})
    best = comparison["cv_auc_mean"].idxmax()
    pipe = build_pipeline(models[best], X)

    # Pick the approval cut-off on training data only, so the test set stays unseen.
    threshold = pick_threshold(pipe, X_train, y_train, cv)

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
            "summary": summary, "model": pipe, "y_test": y_test, "prob": prob,
            "effects": logistic_effects(X_train, y_train)}


def decision_charts(r, finish):
    """Charts that explain the approval decision, all on the test set."""
    import matplotlib.pyplot as plt
    y, prob, t = r["y_test"], r["prob"], r["summary"]["threshold"]

    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(grid, [lending_cost(y, prob, x) for x in grid], label="Model")
    ax.axhline(lending_cost(y, prob, 0.0), color="gray", ls=":", label="Reject everyone")
    ax.axvline(t, color="#c0604d", ls="--", label=f"Chosen cut-off {t:.2f}")
    ax.set(title="Cost at every approval cut-off (test set)", xlabel="Reject if default probability is at least",
           ylabel="Cost units")
    ax.legend()
    finish("cost_curve.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 21)
    ax.hist(prob[y == 0], bins, alpha=0.65, label="Repaid", color="#3b6ea8")
    ax.hist(prob[y == 1], bins, alpha=0.65, label="Defaulted", color="#c0604d")
    ax.axvline(t, color="black", ls="--", label=f"Cut-off {t:.2f}")
    ax.set(title="Predicted risk by actual outcome", xlabel="Predicted default probability", ylabel="Applicants")
    ax.legend()
    finish("score_distribution.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y, prob >= t, display_labels=["Repaid", "Defaulted"],
                                            cmap="Blues", colorbar=False, ax=ax)
    ax.set_xticklabels(["Approve", "Reject"])
    ax.set(title=f"Decisions at the {t:.2f} cut-off", xlabel="Decision", ylabel="Actual outcome")
    finish("confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    CalibrationDisplay.from_predictions(y, prob, n_bins=5, strategy="quantile", name="Model", ax=ax)
    ax.set(title="Calibration: predicted vs actual default rate",
           xlabel="Mean predicted probability", ylabel="Actual default rate")
    finish("calibration.png")


def split_charts(splits, fairness, finish):
    """How much results move between splits, and how age groups compare."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, column, title in [(axes[0], "test_auc", "Test AUC"), (axes[1], "cost", "Lending cost")]:
        names = sorted(splits["model"].unique())
        ax.boxplot([splits.loc[splits["model"] == n, column] for n in names])
        ax.set_xticklabels([n.replace(" ", "\n") for n in names])
        ax.set_title(f"{title} over {splits['split'].nunique()} splits")
    axes[1].axhline(splits["reject_all_cost"].mean(), color="gray", ls=":", label="Reject everyone")
    axes[1].legend()
    finish("stability.png")

    rates = fairness.loc["Gradient boosting", ["rejection_rate", "good_rejected_rate", "default_rate"]] * 100
    rates.columns = ["Rejected", "Good borrowers rejected", "Actually defaulted"]
    ax = rates.T.plot.bar(figsize=(7, 4), rot=0, color=["#c0604d", "#3b6ea8"])
    ax.set(title="Outcomes by age group (gradient boosting)", ylabel="%", xlabel="", ylim=(0, 100))
    ax.legend(title="")
    finish("fairness_by_age.png")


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

    effects = r["effects"]
    ends = pd.concat([effects.head(6), effects.tail(6)])
    ax = ends.plot.barh(figsize=(8, 5), color=np.where(ends > 0, "#c0604d", "#3b6ea8"),
                        title="Logistic regression: what lowers or raises default risk")
    ax.set(xlabel="Coefficient (positive = higher risk)")
    finish("logistic_effects.png")

    splits, fairness = repeated_splits()
    splits.round(3).to_csv(out / "stability.csv", index=False)
    fairness.round(3).to_csv(out / "fairness_audit.csv")
    decision_charts(r, finish)
    split_charts(splits, fairness, finish)
    print(splits.groupby("model")[["test_auc", "cost"]].agg(["mean", "min", "max"]).round(3).T)
    print((splits["cost"] < splits["reject_all_cost"]).groupby(splits["model"]).sum())
    print(fairness.round(3), end="\n\n")


if __name__ == "__main__":
    matplotlib.use("Agg")
    results = run()
    save_outputs(results)
    print(results["comparison"].round(3), results["policies"], results["importance"].head(8).round(3), sep="\n\n")
    print()
    for key, value in results["summary"].items():
        print(f"{key}: {value:.3f}" if isinstance(value, float) else f"{key}: {value}")
