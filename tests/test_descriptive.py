"""Statistical helpers are verified by SIMULATION: we know the truth, so we can
check that '95% confidence' really means ~95% coverage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shopstats import descriptive as d


def test_describe_numeric_basics():
    s = pd.Series([1.0, 2, 2, 3, 100])
    out = d.describe_numeric(s)
    assert out["median"] == 2 and out["mode"] == 2
    assert out["mean"] == pytest.approx(21.6)
    assert out["skew"] > 1  # right-skewed: mean >> median


def test_t_interval_coverage_normal():
    cov = d.ci_coverage(lambda rng: d.mean_ci(rng.normal(10, 3, 30)), true_value=10, n_sims=2_000)
    assert 0.93 <= cov <= 0.97


def test_t_interval_coverage_skewed_large_n():
    # Exponential(1) is skewed, but with n=200 the CLT makes the t-interval work.
    cov = d.ci_coverage(lambda rng: d.mean_ci(rng.exponential(1.0, 200)), true_value=1.0,
                        n_sims=2_000, seed=1)
    assert 0.92 <= cov <= 0.97


def test_wilson_beats_wald_for_rare_events():
    p, n = 0.02, 60

    def make(method):
        return lambda rng: d.proportion_ci(int(rng.binomial(n, p)), n, method=method)

    wald = d.ci_coverage(make("wald"), p, n_sims=3_000, seed=2)
    wilson = d.ci_coverage(make("wilson"), p, n_sims=3_000, seed=2)
    assert wald < 0.90, "Wald undercovers for rare events"
    assert wilson > 0.93


def test_bootstrap_ci_contains_estimate_and_covers():
    x = np.random.default_rng(0).lognormal(0, 1, 400)
    ci = d.bootstrap_ci(x, np.median, n_boot=2_000)
    assert ci.low < ci.estimate < ci.high
    true_median = 1.0  # median of lognormal(0, 1) = e^0
    cov = d.ci_coverage(lambda rng: d.bootstrap_ci(rng.lognormal(0, 1, 300), np.median,
                                                   n_boot=500, seed=int(rng.integers(1e9))),
                        true_median, n_sims=300, seed=3)
    assert 0.88 <= cov <= 0.99


def test_bootstrap_diff_ci():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 500), rng.normal(0.5, 1, 500)
    ci = d.bootstrap_diff_ci(a, b, n_boot=1_000)
    assert ci.low > 0 and ci.contains(0.5)


def test_clt_standard_error_matches_theory():
    pop = np.random.default_rng(0).exponential(2.0, 100_000)
    tab = d.clt_table(pop, ns=(10, 100, 1_000))
    ratio = tab["observed_se"] / tab["theoretical_se"]
    assert np.allclose(ratio, 1, atol=0.05)
    assert tab["skew_of_means"].is_monotonic_decreasing


def test_simpsons_paradox_reversal():
    df = d.simpsons_paradox_example()
    within = df.pivot(index="device", columns="design", values="conversion")
    assert (within["new"] > within["old"]).all()  # new wins in every stratum
    pooled = d.simpsons_summary(df)["conversion"]
    assert pooled["new"] < pooled["old"]  # ...but loses when pooled
