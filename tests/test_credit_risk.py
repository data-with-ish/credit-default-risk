import numpy as np

from credit_risk import EXCLUDED, load_data, lending_cost, run


def test_data_shape_and_target():
    df = load_data()
    assert len(df) == 1000
    assert df["default"].sum() == 300
    assert not df.isna().any().any()


def test_cost_matrix():
    y = np.array([1, 0])
    prob = np.array([0.2, 0.8])  # the bad loan scores low, the good one high
    assert lending_cost(y, prob, 0.5) == 6  # 5 for the bad approval + 1 for the good rejection


def test_model_beats_baselines_without_sensitive_fields():
    r = run()
    used = r["model"].feature_names_in_
    assert not set(EXCLUDED) & set(used)
    assert r["summary"]["test_auc"] > 0.70
    costs = r["policies"]["test_cost"]
    assert costs.iloc[-1] < min(costs["Approve everyone"], costs["Reject everyone"])
