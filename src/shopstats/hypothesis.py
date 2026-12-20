"""Hypothesis tests, error rates and multiple-testing corrections.

Theory: docs/04-hypothesis-testing.md. Notebook: notebooks/03_hypothesis_testing.ipynb.

Every test returns a ``TestResult`` with the same fields so the A/B pipeline can
treat them uniformly. Where scipy/statsmodels already implement a test we call
them (battle-tested), but the two-proportion z-test and the multiple-testing
corrections are written out by hand because seeing the formula IS the lesson;
tests/test_hypothesis.py checks them against statsmodels.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class TestResult:
    test: str
    statistic: float
    p_value: float
    effect: float = float("nan")  # difference in the natural unit of the test
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    extra: dict[str, float] = field(default_factory=dict)

    def significant(self, alpha: float = 0.05) -> bool:
        return self.p_value < alpha


# Stop pytest from trying to collect TestResult as a test class.
TestResult.__test__ = False  # type: ignore[attr-defined]


# ------------------------------------------------------------------- mean tests
def welch_ttest(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> TestResult:
    """Two-sample t-test WITHOUT assuming equal variances (the safe default).

    effect = mean(b) - mean(a); CI uses the Welch-Satterthwaite degrees of freedom.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    diff = b.mean() - a.mean()
    t = diff / se
    p = 2 * stats.t.sf(abs(t), df)
    tc = stats.t.ppf(1 - alpha / 2, df)
    return TestResult("welch_t", t, p, diff, diff - tc * se, diff + tc * se, {"df": df, "se": se})


def student_ttest(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> TestResult:
    """Classic pooled-variance t-test (assumes equal variances)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp2 = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    se = np.sqrt(sp2 * (1 / na + 1 / nb))
    diff = b.mean() - a.mean()
    t = diff / se
    df = na + nb - 2
    p = 2 * stats.t.sf(abs(t), df)
    tc = stats.t.ppf(1 - alpha / 2, df)
    return TestResult("student_t", t, p, diff, diff - tc * se, diff + tc * se, {"df": df, "se": se})


def mann_whitney(a: np.ndarray, b: np.ndarray) -> TestResult:
    """Rank-based test: is a random b larger than a random a more than half the time?

    effect = common-language effect size P(B > A) + 0.5 P(B = A). It does NOT test
    a difference in means or medians unless the distributions have the same shape.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    res = stats.mannwhitneyu(b, a, alternative="two-sided")
    cles = res.statistic / (len(a) * len(b))
    return TestResult("mann_whitney_u", float(res.statistic), float(res.pvalue), cles)


# ------------------------------------------------------------ proportion tests
def two_proportion_ztest(x_a: int, n_a: int, x_b: int, n_b: int, alpha: float = 0.05) -> TestResult:
    """z-test for p_b - p_a.

    The test statistic uses the POOLED proportion (under H0 both groups share one
    p); the confidence interval uses the UNPOOLED standard error (no H0 assumed).
    """
    pa, pb = x_a / n_a, x_b / n_b
    p_pool = (x_a + x_b) / (n_a + n_b)
    se0 = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z = (pb - pa) / se0
    p = 2 * stats.norm.sf(abs(z))
    se1 = np.sqrt(pa * (1 - pa) / n_a + pb * (1 - pb) / n_b)
    zc = stats.norm.ppf(1 - alpha / 2)
    diff = pb - pa
    return TestResult(
        "two_proportion_z", z, p, diff, diff - zc * se1, diff + zc * se1,
        {"p_a": pa, "p_b": pb, "relative_lift": diff / pa if pa else np.nan},
    )


def chi_square_independence(table: pd.DataFrame | np.ndarray) -> TestResult:
    """Chi-square test of independence on an r x c contingency table.

    For a 2x2 table without continuity correction this is identical to the
    two-proportion z-test (chi2 = z^2). Effect = Cramer's V."""
    t = np.asarray(table, float)
    chi2, p, dof, expected = stats.chi2_contingency(t, correction=False)
    v = np.sqrt(chi2 / (t.sum() * (min(t.shape) - 1)))
    return TestResult("chi_square", chi2, p, v, extra={"dof": dof, "min_expected": expected.min()})


# ------------------------------------------------------- error rates by simulation
def simulate_rejection_rate(
    sampler: Callable[[np.random.Generator], tuple[np.ndarray, np.ndarray]],
    test: Callable[[np.ndarray, np.ndarray], TestResult] = welch_ttest,
    alpha: float = 0.05,
    n_sims: int = 2_000,
    seed: int = 0,
) -> float:
    """Share of simulated experiments where ``test`` rejects H0.

    If the sampler draws A and B from the SAME distribution this estimates the
    type I error rate (should be ~alpha). If there is a real difference, it
    estimates power (1 - type II error rate)."""
    rng = np.random.default_rng(seed)
    rejections = 0
    for _ in range(n_sims):
        a, b = sampler(rng)
        rejections += test(a, b).p_value < alpha
    return rejections / n_sims


def simulate_peeking(
    n_per_arm: int = 5_000, looks: int = 10, alpha: float = 0.05, n_sims: int = 1_000,
    p: float = 0.1, seed: int = 0,
) -> dict[str, float]:
    """A/A test (no true effect) where the analyst checks the p-value at ``looks``
    evenly spaced interim points and stops at the first p < alpha.

    Returns the false-positive rate with a single final look vs with peeking. The
    peeking rate is far above alpha: that is why "stop when significant" is banned
    unless you use a sequential method (alpha spending, mSPRT, always-valid CIs).
    """
    rng = np.random.default_rng(seed)
    checkpoints = np.linspace(n_per_arm / looks, n_per_arm, looks).astype(int)
    fp_final = fp_peek = 0
    for _ in range(n_sims):
        a = rng.random(n_per_arm) < p
        b = rng.random(n_per_arm) < p
        ca, cb = np.cumsum(a), np.cumsum(b)
        pvals = [two_proportion_ztest(ca[k - 1], k, cb[k - 1], k).p_value for k in checkpoints]
        fp_final += pvals[-1] < alpha
        fp_peek += any(pv < alpha for pv in pvals)
    return {"false_positive_single_look": fp_final / n_sims, "false_positive_peeking": fp_peek / n_sims}


def p_value_distribution_under_null(n_sims: int = 2_000, n: int = 200, seed: int = 0) -> np.ndarray:
    """Under H0, a valid p-value is Uniform(0, 1). Histogram this to see it."""
    rng = np.random.default_rng(seed)
    return np.array(
        [welch_ttest(rng.normal(size=n), rng.normal(size=n)).p_value for _ in range(n_sims)]
    )


# -------------------------------------------------------- multiple comparisons
def bonferroni(pvals: np.ndarray | list[float]) -> np.ndarray:
    """Adjusted p = min(1, m * p). Controls the family-wise error rate (FWER)."""
    p = np.asarray(pvals, float)
    return np.minimum(1.0, p * len(p))


def holm(pvals: np.ndarray | list[float]) -> np.ndarray:
    """Holm step-down: also controls FWER, uniformly more powerful than Bonferroni."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj_sorted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    adj = np.empty(m)
    adj[order] = np.minimum(1.0, adj_sorted)
    return adj


def benjamini_hochberg(pvals: np.ndarray | list[float]) -> np.ndarray:
    """BH step-up: controls the false discovery RATE (expected share of false
    positives among discoveries). Much more power when testing many metrics."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(1.0, adj_sorted)
    return adj


def family_wise_error(m: int, alpha: float = 0.05) -> float:
    """P(at least one false positive) among m independent true-null tests."""
    return 1 - (1 - alpha) ** m
