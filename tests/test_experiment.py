"""A/B testing helpers: sizing against known values, SRM, CUPED, delta method,
guardrails and the decision rule."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.power import NormalIndPower, TTestIndPower

from shopstats import experiment as e
from shopstats import metrics
from shopstats.hypothesis import two_proportion_ztest
from shopstats.report import render_memo


# ---------------------------------------------------------------- sizing
def test_sample_size_known_value_proportions():
    # Classic textbook case: 10% -> 12%, alpha 0.05 two-sided, 80% power.
    assert e.sample_size_two_proportions(0.10, 0.12) == 3841


def test_sample_size_known_value_means():
    # Cohen's d = 0.5 -> 63 per group with the normal approximation...
    assert e.sample_size_two_means(delta=0.5, sigma=1.0) == 63
    # ...and statsmodels agrees (normal approx 62.8, exact t-test 63.8).
    assert NormalIndPower().solve_power(0.5, alpha=0.05, power=0.8) == pytest.approx(62.8, abs=0.1)
    assert TTestIndPower().solve_power(0.5, alpha=0.05, power=0.8) == pytest.approx(63.77, abs=0.1)


def test_power_at_required_n_is_target():
    n = e.sample_size_two_proportions(0.17, 0.185)
    assert e.power_two_proportions(0.17, 0.185, n) == pytest.approx(0.80, abs=0.005)
    assert e.power_two_proportions(0.17, 0.185, 4 * n) > 0.99


def test_power_formula_agrees_with_simulation():
    p1, p2, n = 0.10, 0.12, 3841
    rng = np.random.default_rng(0)
    rej = 0
    for _ in range(1_500):
        r = two_proportion_ztest(rng.binomial(n, p1), n, rng.binomial(n, p2), n)
        rej += r.p_value < 0.05
    assert rej / 1_500 == pytest.approx(0.80, abs=0.03)


def test_mde_shrinks_with_sqrt_n():
    m1, m4 = e.mde_two_proportions(0.2, 1_000), e.mde_two_proportions(0.2, 4_000)
    assert m1 / m4 == pytest.approx(2.0)


# ------------------------------------------------------------------- SRM
def test_srm_detects_broken_split():
    assert e.srm_check({"control": 51_000, "treatment": 49_000})["srm_detected"]


def test_srm_quiet_on_healthy_split():
    assert not e.srm_check({"control": 50_120, "treatment": 49_880})["srm_detected"]


def test_srm_false_alarm_rate_is_threshold():
    rng = np.random.default_rng(0)
    alarms = sum(
        e.srm_check({"c": int(c), "t": 20_000 - int(c)}, threshold=0.05)["srm_detected"]
        for c in rng.binomial(20_000, 0.5, 4_000)
    )
    assert alarms / 4_000 == pytest.approx(0.05, abs=0.012)


# ----------------------------------------------------------------- CUPED
def _correlated(n=20_000, rho=0.6, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=n)
    return x, y


def test_cuped_reduces_variance_by_rho_squared():
    x, y = _correlated(rho=0.6)
    adj = e.cuped_adjust(y, x)
    reduction = 1 - adj.var() / y.var()
    assert reduction == pytest.approx(0.36, abs=0.02)
    assert adj.mean() == pytest.approx(y.mean())  # mean is preserved


def test_cuped_theta_is_ols_slope():
    x, y = _correlated(rho=0.4)
    slope = np.polyfit(x, y, 1)[0]
    assert e.cuped_theta(y, x) == pytest.approx(slope)


def test_cuped_is_unbiased_and_tighter():
    """Across simulated experiments the CUPED estimate is centred on the truth
    and has a smaller spread than the raw estimate."""
    rng = np.random.default_rng(1)
    raw, cup = [], []
    for _ in range(400):
        x = rng.normal(size=2_000)
        t = rng.random(2_000) < 0.5
        y = 0.7 * x + rng.normal(size=2_000) + 0.1 * t
        raw.append(y[t].mean() - y[~t].mean())
        a = e.cuped_adjust(y, x)
        cup.append(a[t].mean() - a[~t].mean())
    assert np.mean(cup) == pytest.approx(0.1, abs=0.01)
    assert np.std(cup) < 0.85 * np.std(raw)


def test_cuped_with_useless_covariate_changes_nothing():
    rng = np.random.default_rng(2)
    y, x = rng.normal(size=5_000), rng.normal(size=5_000)
    assert 1 - e.cuped_adjust(y, x).var() / y.var() < 0.01


# ------------------------------------------------------ delta method & quantiles
def test_delta_method_matches_bootstrap():
    rng = np.random.default_rng(0)
    orders = rng.poisson(1.5, 3_000) + 1
    revenue = orders * rng.lognormal(3, 0.5, 3_000)
    r, var_r = e.ratio_metric(revenue, orders)
    boots = []
    for _ in range(1_000):
        i = rng.integers(0, 3_000, 3_000)
        boots.append(revenue[i].sum() / orders[i].sum())
    assert r == pytest.approx(revenue.sum() / orders.sum())
    assert np.sqrt(var_r) == pytest.approx(np.std(boots), rel=0.1)


def test_relative_change_ci_contains_point():
    rel, lo, hi = e.relative_change_ci(10.0, 0.04, 11.0, 0.04)
    assert rel == pytest.approx(0.1) and lo < rel < hi


def test_weighted_quantile_equals_repeated_data():
    v = np.array([1.0, 2, 3, 4])
    w = np.array([1.0, 1, 1, 5])
    rep = np.repeat(v, w.astype(int))
    assert e.weighted_quantile(v, w, 0.5) == np.quantile(rep, 0.5, method="inverted_cdf")


# --------------------------------------------------- guardrails & decisions
@pytest.mark.parametrize(
    "bad,lo,hi,expected",
    [
        ("increase", -0.02, 0.05, "pass"),
        ("increase", 0.12, 0.20, "fail"),
        ("increase", 0.02, 0.15, "harm_detected"),
        ("increase", -0.05, 0.15, "underpowered"),
        ("decrease", -0.03, 0.02, "pass"),
        ("decrease", -0.20, -0.08, "fail"),
    ],
)
def test_guardrail_status(bad, lo, hi, expected):
    g = e._guardrail("m", bad, 0.05 if bad == "decrease" else 0.10, (lo + hi) / 2, lo, hi)
    assert g.status == expected


def _primary(p=0.001, diff=0.02):
    return e.MetricResult("conversion", 0.17, 0.17 + diff, diff, diff / 0.17,
                          diff - 0.01, diff + 0.01, p, "z")


def test_decision_rule_priorities():
    ok = [e._guardrail("aov", "decrease", 0.05, 0, -0.01, 0.01)]
    srm = {"srm_detected": True}
    assert e.decide(srm, _primary(), ok, 0.05, []).startswith("DO NOT DECIDE")
    healthy = {"srm_detected": False}
    assert e.decide(healthy, _primary(), ok, 0.05, []) == "SHIP"
    assert e.decide(healthy, _primary(p=0.3), ok, 0.05, []).startswith("DO NOT SHIP")
    bad = [e._guardrail("rr", "increase", 0.1, 0.2, 0.15, 0.25)]
    assert e.decide(healthy, _primary(), bad, 0.05, []).endswith("guardrail breach")
    weak = [e._guardrail("rr", "increase", 0.1, 0.0, -0.1, 0.2)]
    assert "monitoring" in e.decide(healthy, _primary(), weak, 0.05, [])


# ------------------------------------------------------------ end to end
def test_end_to_end_on_small_data(clean):
    users = metrics.experiment_user_table(clean)
    assert users["user_id"].is_unique
    assert set(users["converted"]) <= {0, 1}
    assert (users["orders"] >= users["converted"]).all()
    rep = e.analyze_experiment(users, metrics.experiment_orders(clean),
                               metrics.experiment_sessions(clean))
    assert not rep.srm["srm_detected"]
    assert rep.primary.abs_diff > 0  # the planted effect points the right way
    memo = render_memo(rep)
    assert memo.startswith("# A/B Test Decision Memo")
    assert rep.decision in memo
    assert isinstance(rep.segments, pd.DataFrame)
