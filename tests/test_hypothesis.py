from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest

from shopstats import hypothesis as h


@pytest.fixture
def ab():
    rng = np.random.default_rng(0)
    return rng.normal(10, 2, 300), rng.normal(10.5, 4, 200)


def test_welch_matches_scipy(ab):
    a, b = ab
    ours = h.welch_ttest(a, b)
    ref = stats.ttest_ind(b, a, equal_var=False)
    assert ours.statistic == pytest.approx(ref.statistic)
    assert ours.p_value == pytest.approx(ref.pvalue)
    assert ours.ci_low < ours.effect < ours.ci_high


def test_student_matches_scipy(ab):
    a, b = ab
    ref = stats.ttest_ind(b, a, equal_var=True)
    assert h.student_ttest(a, b).p_value == pytest.approx(ref.pvalue)


def test_two_proportion_z_matches_statsmodels():
    ours = h.two_proportion_ztest(170, 1000, 200, 1000)
    z, p = proportions_ztest([200, 170], [1000, 1000])
    assert ours.statistic == pytest.approx(z)
    assert ours.p_value == pytest.approx(p)


def test_chi_square_equals_z_squared_for_2x2():
    z = h.two_proportion_ztest(170, 1000, 200, 1000)
    chi = h.chi_square_independence([[830, 170], [800, 200]])
    assert chi.statistic == pytest.approx(z.statistic**2)
    assert chi.p_value == pytest.approx(z.p_value)


def test_mann_whitney_effect_is_probability():
    rng = np.random.default_rng(1)
    r = h.mann_whitney(rng.normal(0, 1, 200), rng.normal(1, 1, 200))
    assert 0.7 < r.effect < 0.85  # P(B > A) for a 1-sd shift is ~0.76
    assert r.p_value < 1e-6


def test_type_i_error_is_alpha():
    rate = h.simulate_rejection_rate(lambda rng: (rng.normal(size=100), rng.normal(size=100)),
                                     n_sims=3_000)
    assert 0.04 <= rate <= 0.06


def test_power_matches_textbook():
    # d = 0.5, n = 64 per group -> power ~0.80 for a two-sided t-test at alpha 0.05.
    rate = h.simulate_rejection_rate(
        lambda rng: (rng.normal(0, 1, 64), rng.normal(0.5, 1, 64)), n_sims=3_000, seed=1)
    assert 0.77 <= rate <= 0.83


def test_p_values_uniform_under_null():
    p = h.p_value_distribution_under_null(n_sims=2_000)
    assert stats.kstest(p, "uniform").pvalue > 0.01


def test_peeking_inflates_false_positives():
    res = h.simulate_peeking(n_per_arm=2_000, looks=10, n_sims=400, seed=0)
    assert res["false_positive_single_look"] < 0.08
    assert res["false_positive_peeking"] > 2 * res["false_positive_single_look"]


@pytest.mark.parametrize("ours,method", [(h.bonferroni, "bonferroni"), (h.holm, "holm"),
                                         (h.benjamini_hochberg, "fdr_bh")])
def test_corrections_match_statsmodels(ours, method):
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    assert np.allclose(ours(p), multipletests(p, method=method)[1])


def test_family_wise_error():
    assert h.family_wise_error(1) == pytest.approx(0.05)
    assert h.family_wise_error(20) == pytest.approx(0.6415, abs=1e-3)
