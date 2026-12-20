"""Descriptive statistics, sampling, the CLT and confidence intervals.

Theory: docs/01-data-and-descriptive-statistics.md, docs/02-probability-and-distributions.md,
docs/03-sampling-clt-and-confidence-intervals.md. Notebook: notebooks/02_inference.ipynb.

Conventions: every function that uses randomness takes a ``rng`` (numpy Generator)
or a ``seed`` so results are reproducible.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class Interval:
    """A point estimate with a confidence interval."""

    estimate: float
    low: float
    high: float
    level: float = 0.95
    method: str = ""

    @property
    def width(self) -> float:
        return self.high - self.low

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.estimate:.4g} [{self.low:.4g}, {self.high:.4g}] ({self.level:.0%} {self.method})"


# ------------------------------------------------------------- describing data
def describe_numeric(x: pd.Series) -> pd.Series:
    """Location, spread and shape in one place (more than pandas .describe())."""
    x = x.dropna()
    q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
    mode = x.mode()
    return pd.Series(
        {
            "n": len(x),
            "mean": x.mean(),
            "median": med,
            "mode": mode.iloc[0] if len(mode) else np.nan,
            "std": x.std(ddof=1),  # sample std: divide by n-1 (Bessel's correction)
            "var": x.var(ddof=1),
            "min": x.min(),
            "q1": q1,
            "q3": q3,
            "iqr": q3 - q1,
            "max": x.max(),
            "cv": x.std(ddof=1) / x.mean() if x.mean() else np.nan,
            "skew": x.skew(),
            "kurtosis_excess": x.kurt(),
            "p95": x.quantile(0.95),
            "p99": x.quantile(0.99),
        }
    )


def frequency_table(x: pd.Series) -> pd.DataFrame:
    """Counts, shares and cumulative shares for a categorical variable."""
    c = x.value_counts(dropna=False)
    out = pd.DataFrame({"count": c, "share": c / c.sum()})
    out["cum_share"] = out["share"].cumsum()
    return out


def correlations(df: pd.DataFrame, cols: list[str]) -> dict[str, pd.DataFrame]:
    """Pearson (linear, outlier-sensitive) vs Spearman (rank, monotonic, robust)."""
    sub = df[cols].dropna()
    return {"pearson": sub.corr("pearson"), "spearman": sub.corr("spearman")}


# --------------------------------------------------------------- CLT by simulation
def sampling_distribution_of_mean(
    population: np.ndarray, n: int, n_samples: int = 5_000, seed: int = 0
) -> np.ndarray:
    """Draw ``n_samples`` samples of size ``n`` (with replacement) and return
    their means. By the CLT the result is ~ Normal(mu, sigma/sqrt(n)) for large n,
    even when the population is very skewed (like order values)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(population), size=(n_samples, n))
    return population[idx].mean(axis=1)


def clt_table(population: np.ndarray, ns: tuple[int, ...] = (2, 10, 30, 100, 500),
              seed: int = 0) -> pd.DataFrame:
    """How the sampling distribution of the mean changes with n.

    Columns: observed SE vs theoretical sigma/sqrt(n), and the skewness of the
    sample means (-> 0 as n grows, i.e. the distribution becomes normal)."""
    sigma = population.std(ddof=0)
    rows = []
    for n in ns:
        means = sampling_distribution_of_mean(population, n, seed=seed)
        rows.append(
            {
                "n": n,
                "mean_of_means": means.mean(),
                "observed_se": means.std(ddof=1),
                "theoretical_se": sigma / np.sqrt(n),
                "skew_of_means": stats.skew(means),
            }
        )
    return pd.DataFrame(rows).set_index("n")


# --------------------------------------------------------- confidence intervals
def mean_ci(x: np.ndarray | pd.Series, level: float = 0.95) -> Interval:
    """t-interval for a mean: xbar +/- t_{n-1} * s / sqrt(n)."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    se = x.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.5 + level / 2, df=n - 1)
    m = x.mean()
    return Interval(m, m - t * se, m + t * se, level, "t")


def proportion_ci(successes: int, n: int, level: float = 0.95, method: str = "wilson") -> Interval:
    """CI for a proportion.

    * ``wald``: p +/- z*sqrt(p(1-p)/n). Simple, but undercovers for small n or p
      near 0/1 (it can even give negative bounds).
    * ``wilson``: inverts the score test; good coverage everywhere. Use this.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    p = successes / n
    z = stats.norm.ppf(0.5 + level / 2)
    if method == "wald":
        se = np.sqrt(p * (1 - p) / n)
        return Interval(p, p - z * se, p + z * se, level, "wald")
    if method == "wilson":
        denom = 1 + z**2 / n
        center = (p + z**2 / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
        return Interval(p, center - half, center + half, level, "wilson")
    raise ValueError(f"unknown method {method!r}")


def bootstrap_ci(
    x: np.ndarray | pd.Series,
    stat: Callable[[np.ndarray], float] = np.mean,
    level: float = 0.95,
    n_boot: int = 5_000,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap CI for any statistic (median, p95, trimmed mean...).

    Idea: the sample is our best picture of the population, so resampling it WITH
    replacement mimics drawing new samples. The spread of the statistic across
    resamples approximates its sampling distribution."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = np.apply_along_axis(stat, 1, x[idx])
    lo, hi = np.quantile(boots, [0.5 - level / 2, 0.5 + level / 2])
    return Interval(float(stat(x)), float(lo), float(hi), level, "bootstrap-percentile")


def bootstrap_diff_ci(
    a: np.ndarray, b: np.ndarray, stat: Callable[[np.ndarray], float] = np.mean,
    level: float = 0.95, n_boot: int = 2_000, seed: int = 0,
) -> Interval:
    """Bootstrap CI for stat(b) - stat(a), resampling each group independently."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = stat(b[rng.integers(0, len(b), len(b))]) - stat(a[rng.integers(0, len(a), len(a))])
    lo, hi = np.quantile(diffs, [0.5 - level / 2, 0.5 + level / 2])
    return Interval(float(stat(b) - stat(a)), float(lo), float(hi), level, "bootstrap-percentile")


def ci_coverage(
    make_interval: Callable[[np.random.Generator], Interval],
    true_value: float,
    n_sims: int = 2_000,
    seed: int = 0,
) -> float:
    """Fraction of simulated intervals that contain the true value.

    This is literally what "95% confidence" means: the PROCEDURE captures the
    true parameter in ~95% of repeated experiments. Any one interval either
    contains it or not."""
    rng = np.random.default_rng(seed)
    hits = sum(make_interval(rng).contains(true_value) for _ in range(n_sims))
    return hits / n_sims


# ------------------------------------------------------------ Simpson's paradox
def simpsons_paradox_example() -> pd.DataFrame:
    """A small, classic-shaped example in our store's language.

    A checkout redesign was rolled out WITHOUT randomization, mostly to mobile
    traffic. Within each device the new design converts better (+1 pp), yet in
    the pooled numbers it looks much worse (7.4% vs 10.6%), because mobile
    converts worse in general and 80% of new-design traffic was mobile. Device is
    a confounder: it affects both who got the design and the outcome."""
    rows = [
        # device, design, sessions, purchases
        ("desktop", "old", 8_000, 960),  # 12.0%
        ("desktop", "new", 2_000, 260),  # 13.0%
        ("mobile", "old", 2_000, 100),  # 5.0%
        ("mobile", "new", 8_000, 480),  # 6.0%
    ]
    df = pd.DataFrame(rows, columns=["device", "design", "sessions", "purchases"])
    df["conversion"] = df["purchases"] / df["sessions"]
    return df


def simpsons_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate conversion per design (ignoring device) to show the reversal."""
    g = df.groupby("design")[["sessions", "purchases"]].sum()
    g["conversion"] = g["purchases"] / g["sessions"]
    return g
