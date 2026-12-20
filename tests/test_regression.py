from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shopstats import metrics, regression


@pytest.fixture
def confounded():
    """loyal -> coupon AND loyal -> value; coupon's true effect on log value = -0.10."""
    rng = np.random.default_rng(0)
    n = 20_000
    loyal = (rng.random(n) < 0.3).astype(int)
    coupon = (rng.random(n) < np.where(loyal, 0.5, 0.1)).astype(int)
    items = 1 + rng.poisson(1, n)
    log_value = 3.5 + 0.4 * loyal - 0.10 * coupon + 0.8 * np.log(items) + rng.normal(0, 0.5, n)
    return pd.DataFrame({"log_value": log_value, "has_coupon": coupon, "is_loyalty_member": loyal,
                         "log_items": np.log(items), "device": rng.choice(["a", "b"], n)})


def test_adjusting_for_confounder_recovers_truth(confounded):
    demo = regression.coupon_confounding_demo(confounded)
    assert demo.adjusted_coef == pytest.approx(-0.10, abs=0.02)
    assert demo.naive_coef > 0  # the confounder even flips the sign


def test_ols_recovers_coefficients(confounded):
    r = regression.fit_ols("log_value ~ has_coupon + is_loyalty_member + log_items", confounded)
    assert r.params["log_items"] == pytest.approx(0.8, abs=0.03)
    assert r.params["is_loyalty_member"] == pytest.approx(0.4, abs=0.03)


def test_diagnostics_detect_heteroskedasticity():
    rng = np.random.default_rng(1)
    x = rng.uniform(1, 10, 3_000)
    df = pd.DataFrame({"x": x, "y": 2 * x + rng.normal(0, x)})  # noise grows with x
    d = regression.diagnostics(regression.fit_ols("y ~ x", df, robust=False))
    assert d["breusch_pagan_p"] < 0.001
    assert 1.8 < d["durbin_watson"] < 2.2  # no autocorrelation planted


def test_vif_flags_collinearity():
    rng = np.random.default_rng(2)
    a = rng.normal(size=2_000)
    df = pd.DataFrame({"a": a, "b": a + rng.normal(0, 0.1, 2_000), "c": rng.normal(size=2_000)})
    v = regression.vif_table(df, ["a", "b", "c"])["vif"]
    assert v["a"] > 10 and v["b"] > 10 and v["c"] < 1.5


def test_real_data_models(clean):
    users = metrics.experiment_user_table(clean)
    ate = regression.regression_adjusted_ate(users)
    assert ate.loc["adjusted", "se"] <= ate.loc["unadjusted", "se"]
    logit = regression.fit_logit(users)
    ort = regression.odds_ratio_table(logit)
    assert (ort["odds_ratio"] > 0).all()
    assert ort.loc["log_pre_orders", "odds_ratio"] > 1  # past buyers buy again
    me = regression.marginal_effects(logit)
    assert "treatment" in me.index
