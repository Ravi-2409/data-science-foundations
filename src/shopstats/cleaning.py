"""EDA helpers and data cleaning (notebook 01, docs/01-data-and-descriptive-statistics.md).

The functions here are deliberately small and pure (DataFrame in, DataFrame or
number out) so that they are easy to unit test and to reuse in a pipeline.

Cleaning decisions taken in ``clean_all`` and WHY:

==========================  =====================================================
Problem                     Decision
==========================  =====================================================
duplicate orders            drop exact duplicates on order_id (keep first)
bot users                   flag users whose session count is an extreme outlier
                            (log-scale IQR fence); exclude from ALL analyses
order_value missing (MCAR)  keep the row (it is still an order) but exclude it
                            from value-based metrics; report the share
device missing              label "unknown" (a category, not a guess)
age missing (MAR)           leave as NaN; never mean-impute for inference
bulk orders (value outlier) keep in data, flag; analyses show raw AND winsorized
==========================  =====================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- EDA
def missingness_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count and share of missing values per column, worst first."""
    n = len(df)
    out = pd.DataFrame({"n_missing": df.isna().sum(), "pct_missing": df.isna().mean() * 100})
    out["n_rows"] = n
    return out.sort_values("pct_missing", ascending=False)


def missingness_by_group(df: pd.DataFrame, col: str, by: str) -> pd.DataFrame:
    """Share of missing ``col`` within each level of ``by``.

    If the share differs a lot between groups, the data is NOT missing completely
    at random (MCAR); it is at best missing at random (MAR) given ``by``.
    """
    g = df.groupby(by, observed=True)[col]
    return pd.DataFrame({"n": g.size(), "pct_missing": g.apply(lambda s: s.isna().mean() * 100)})


def iqr_bounds(s: pd.Series, k: float = 1.5) -> tuple[float, float]:
    """Tukey fences: [Q1 - k*IQR, Q3 + k*IQR]. k=1.5 'outlier', k=3 'far out'."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def iqr_outliers(s: pd.Series, k: float = 1.5) -> pd.Series:
    """Boolean mask of values outside the Tukey fences (NaN -> False)."""
    lo, hi = iqr_bounds(s.dropna(), k)
    return (s < lo) | (s > hi)


def zscore_outliers(s: pd.Series, threshold: float = 3.0) -> pd.Series:
    """|z| > threshold. Beware: the mean and std are themselves pulled by outliers
    ("masking"), so z-scores work poorly on heavy-tailed data like revenue."""
    z = (s - s.mean()) / s.std(ddof=1)
    return z.abs() > threshold


def robust_zscore_outliers(s: pd.Series, threshold: float = 3.5) -> pd.Series:
    """Modified z-score (Iglewicz & Hoaglin): 0.6745 * (x - median) / MAD.
    Median and MAD are not dragged by outliers, so this resists masking."""
    med = s.median()
    mad = (s - med).abs().median()
    if mad == 0:
        return pd.Series(False, index=s.index)
    return (0.6745 * (s - med) / mad).abs() > threshold


def winsorize(s: pd.Series, lower_q: float = 0.0, upper_q: float = 0.99) -> pd.Series:
    """Cap values at the given quantiles (keeps n, reduces variance)."""
    lo, hi = s.quantile([lower_q, upper_q])
    return s.clip(lo, hi)


def skewness_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Skew and kurtosis before and after a log1p transform."""
    rows = []
    for c in cols:
        x = df[c].dropna()
        rows.append(
            {
                "column": c,
                "skew": x.skew(),
                "kurtosis": x.kurt(),
                "skew_log1p": np.log1p(x.clip(lower=0)).skew(),
            }
        )
    return pd.DataFrame(rows).set_index("column")


# ---------------------------------------------------------------------- cleaning
def flag_bots(sessions: pd.DataFrame, k: float = 3.0) -> set[str]:
    """Users whose session count is far beyond the log-scale IQR fence.

    Session counts are right-skewed, so a fence on the raw scale would flag many
    real power users. On the log scale the distribution is roughly symmetric and
    a far-out fence (k=3) isolates the bots.
    """
    counts = sessions.groupby("user_id").size()
    _, hi = iqr_bounds(np.log(counts), k=k)
    return set(counts.index[np.log(counts) > hi])


@dataclass
class CleanData:
    users: pd.DataFrame
    sessions: pd.DataFrame
    events: pd.DataFrame
    orders: pd.DataFrame
    assignments: pd.DataFrame
    bot_user_ids: set[str] = field(default_factory=set)
    log: list[str] = field(default_factory=list)  # human-readable audit trail


def clean_all(raw: dict[str, pd.DataFrame]) -> CleanData:
    """Apply the cleaning decisions documented at the top of this module."""
    log: list[str] = []
    orders = raw["orders"]
    n0 = len(orders)
    orders = orders.drop_duplicates(subset="order_id", keep="first")
    log.append(f"orders: dropped {n0 - len(orders)} duplicate rows (at-least-once delivery)")

    bots = flag_bots(raw["sessions"])
    log.append(f"users: flagged {len(bots)} bot accounts via log-IQR fence on session count")

    def drop_bots(df: pd.DataFrame) -> pd.DataFrame:
        return df[~df["user_id"].isin(bots)].copy()

    users, sessions = drop_bots(raw["users"]), drop_bots(raw["sessions"])
    events, orders = drop_bots(raw["events"]), drop_bots(orders)
    assignments = drop_bots(raw["assignments"])

    n_dev = int(sessions["device"].isna().sum())
    sessions["device"] = sessions["device"].cat.add_categories("unknown").fillna("unknown")
    log.append(f"sessions: {n_dev} missing devices labelled 'unknown'")

    n_val = int(orders["order_value"].isna().sum())
    log.append(
        f"orders: {n_val} ({n_val / len(orders):.2%}) missing order_value kept, "
        "excluded from value metrics"
    )
    hi = iqr_bounds(np.log(orders["order_value"].dropna()), k=3.0)[1]
    orders["is_bulk_outlier"] = np.log(orders["order_value"]) > hi
    log.append(
        f"orders: {int(orders['is_bulk_outlier'].sum())} bulk outliers flagged "
        f"(value > {np.exp(hi):,.0f})"
    )
    orders["has_coupon"] = orders["coupon_code"].notna()
    return CleanData(users, sessions, events, orders, assignments, bots, log)
