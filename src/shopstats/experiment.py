"""A/B testing end to end: sizing, sanity checks, analysis, guardrails, decision.

Theory: docs/05-experimentation-and-ab-testing.md and docs/06-metrics-design.md.
Notebook: notebooks/04_ab_test.ipynb. Pipeline entry point: ``analyze_experiment``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from shopstats.config import EXP, ExperimentConfig
from shopstats.hypothesis import TestResult, holm, two_proportion_ztest, welch_ttest


# ------------------------------------------------------------- power & sizing
def _z(q: float) -> float:
    return float(stats.norm.ppf(q))


def sample_size_two_proportions(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users PER GROUP to detect p1 -> p2 with a two-sided z-test.

    n = (z_{1-a/2} * sqrt(2 pbar qbar) + z_{1-b} * sqrt(p1 q1 + p2 q2))^2 / (p2 - p1)^2

    Known value: p1=0.10, p2=0.12, alpha=0.05, power=0.8 -> 3,841 per group.
    """
    if p1 == p2:
        raise ValueError("p1 and p2 must differ")
    pbar = (p1 + p2) / 2
    num = _z(1 - alpha / 2) * math.sqrt(2 * pbar * (1 - pbar)) + _z(power) * math.sqrt(
        p1 * (1 - p1) + p2 * (1 - p2)
    )
    return math.ceil(num**2 / (p2 - p1) ** 2)


def power_two_proportions(p1: float, p2: float, n_per_group: int, alpha: float = 0.05) -> float:
    """Power of the two-sided two-proportion z-test (ignores the tiny far tail)."""
    pbar = (p1 + p2) / 2
    se0 = math.sqrt(2 * pbar * (1 - pbar) / n_per_group)
    se1 = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n_per_group)
    return float(stats.norm.cdf((abs(p2 - p1) - _z(1 - alpha / 2) * se0) / se1))


def sample_size_two_means(delta: float, sigma: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users per group to detect a mean difference ``delta`` (normal approx).

    n = 2 * (z_{1-a/2} + z_{1-b})^2 * sigma^2 / delta^2. In Cohen's d terms
    (d = delta/sigma) with d=0.5 this gives 63 (the t-test needs 64)."""
    return math.ceil(2 * (_z(1 - alpha / 2) + _z(power)) ** 2 * sigma**2 / delta**2)


def mde_two_proportions(p1: float, n_per_group: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest absolute lift detectable with the given n (simple approximation
    using the baseline variance for both arms)."""
    se = math.sqrt(2 * p1 * (1 - p1) / n_per_group)
    return (_z(1 - alpha / 2) + _z(power)) * se


# --------------------------------------------------------- sample ratio mismatch
def srm_check(counts: dict[str, int] | pd.Series, expected: tuple[float, ...] = (0.5, 0.5),
              threshold: float = 0.001) -> dict[str, float | bool]:
    """Chi-square goodness-of-fit of observed group sizes vs the designed split.

    A tiny p-value means the assignment or logging is broken (bot filtering applied
    to one arm, redirects losing users, a crash in the treatment page...). When
    SRM fires, the results are NOT trustworthy: do not analyse, debug.
    """
    obs = np.asarray(list(counts.values()) if isinstance(counts, dict) else counts.to_numpy(), float)
    exp = np.asarray(expected, float) * obs.sum()
    chi2, p = stats.chisquare(obs, exp)
    return {"chi2": float(chi2), "p_value": float(p), "srm_detected": bool(p < threshold)}


# --------------------------------------------------------------------- CUPED
def cuped_theta(y: np.ndarray, x: np.ndarray) -> float:
    """theta = cov(Y, X) / var(X), estimated on BOTH arms pooled."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    vx = x.var(ddof=1)
    return 0.0 if vx == 0 else float(np.cov(y, x, ddof=1)[0, 1] / vx)


def cuped_adjust(y: np.ndarray, x: np.ndarray, theta: float | None = None) -> np.ndarray:
    """Y_cuped = Y - theta * (X - mean(X)).

    X must be measured BEFORE treatment (so it is independent of assignment).
    The mean of Y is unchanged; the variance drops by a factor (1 - corr(Y,X)^2).
    """
    y, x = np.asarray(y, float), np.asarray(x, float)
    th = cuped_theta(y, x) if theta is None else theta
    return y - th * (x - x.mean())


# -------------------------------------------------------- delta method (ratios)
def ratio_metric(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
    """Ratio of sums R = sum(num)/sum(den) (e.g. AOV = revenue / orders) and its
    variance by the delta method, treating the USER as the independent unit.

    Orders from the same user are correlated, so a naive per-order standard error
    is too small. The delta method linearizes R around the means:
    Var(R) ~= (var_y - 2 R cov_xy + R^2 var_x) / (n * mean_x^2)
    """
    y, x = np.asarray(num, float), np.asarray(den, float)
    n = len(y)
    mx, my = x.mean(), y.mean()
    r = my / mx
    vy, vx = y.var(ddof=1), x.var(ddof=1)
    cxy = np.cov(y, x, ddof=1)[0, 1]
    var_r = (vy - 2 * r * cxy + r**2 * vx) / (n * mx**2)
    return float(r), float(var_r)


def relative_change_ci(m_a: float, var_a: float, m_b: float, var_b: float,
                       level: float = 0.95) -> tuple[float, float, float]:
    """Relative change (m_b / m_a - 1) with a delta-method CI.

    var_a, var_b are variances of the ESTIMATES (squared standard errors)."""
    rel = m_b / m_a - 1
    se = math.sqrt(var_b / m_a**2 + (m_b**2 / m_a**4) * var_a)
    z = _z(0.5 + level / 2)
    return rel, rel - z * se, rel + z * se


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w)
    return float(v[np.searchsorted(cw, q * cw[-1])])


def cluster_bootstrap_quantile_diff(
    s: pd.DataFrame, value: str, q: float = 0.95, n_boot: int = 400, seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Relative change in a session-level quantile (e.g. p95 page load) with a
    bootstrap that resamples USERS (clusters), not sessions."""
    rng = np.random.default_rng(seed)
    out = {}
    for v in ("control", "treatment"):
        g = s[s["variant"] == v]
        codes, users = pd.factorize(g["user_id"])
        out[v] = (g[value].to_numpy(float), codes, len(users))
    point = {v: float(np.quantile(out[v][0], q)) for v in out}
    rels = np.empty(n_boot)
    for i in range(n_boot):
        qs = {}
        for v, (vals, codes, nu) in out.items():
            w = np.bincount(rng.integers(0, nu, nu), minlength=nu)[codes]
            qs[v] = weighted_quantile(vals, w.astype(float), q)
        rels[i] = qs["treatment"] / qs["control"] - 1
    lo, hi = np.quantile(rels, [0.5 - level / 2, 0.5 + level / 2])
    return point["treatment"] / point["control"] - 1, float(lo), float(hi)


# ----------------------------------------------------------------- the report
@dataclass
class MetricResult:
    name: str
    control: float
    treatment: float
    abs_diff: float
    rel_diff: float
    ci_low: float  # absolute diff CI
    ci_high: float
    p_value: float
    method: str


@dataclass
class GuardrailResult:
    name: str
    bad_direction: str
    tolerance: float
    rel_change: float
    ci_low: float
    ci_high: float
    status: str  # pass / fail / inconclusive


@dataclass
class ExperimentReport:
    config: ExperimentConfig
    n_per_variant: dict[str, int]
    srm: dict[str, float | bool]
    required_n_per_group: int
    achieved_power: float
    achieved_mde: float
    balance: pd.DataFrame
    primary: MetricResult
    secondary: list[MetricResult]
    cuped: dict[str, float]
    guardrails: list[GuardrailResult]
    segments: pd.DataFrame
    decision: str
    reasons: list[str] = field(default_factory=list)


def _metric_from_test(name: str, ctrl: float, trt: float, r: TestResult, method: str) -> MetricResult:
    return MetricResult(name, ctrl, trt, r.effect, r.effect / ctrl if ctrl else np.nan,
                        r.ci_low, r.ci_high, r.p_value, method)


def _guardrail(name: str, bad: str, tol: float, rel: float, lo: float, hi: float) -> GuardrailResult:
    """Classify a guardrail from the CI of its relative change.

    Written for bad='increase' (mirror for 'decrease'):

    * pass          - whole CI below +tol: harm larger than the tolerance is ruled
                      out (a non-inferiority test).
    * fail          - whole CI above +tol: harm beyond the tolerance is certain.
    * harm_detected - CI excludes 0 on the bad side but crosses +tol: some harm is
                      certain, its size is unclear -> escalate to a human.
    * underpowered  - CI includes 0 and +tol: no harm detected, but the test
                      cannot rule out harm of the tolerated size. Typical for rare
                      ratio metrics (returns); handled with post-launch monitoring.
    """
    sign = 1 if bad == "increase" else -1
    # Work in "badness" units so one code path handles both directions.
    b_lo, b_hi = sorted((sign * lo, sign * hi))
    if b_hi < tol:
        status = "pass"
    elif b_lo > tol:
        status = "fail"
    elif b_lo > 0:
        status = "harm_detected"
    else:
        status = "underpowered"
    return GuardrailResult(name, bad, tol, rel, lo, hi, status)


def analyze_experiment(users: pd.DataFrame, orders: pd.DataFrame, sessions: pd.DataFrame,
                       exp: ExperimentConfig = EXP) -> ExperimentReport:
    """Run the full, pre-registered analysis. Inputs come from shopstats.metrics."""
    reasons: list[str] = []
    ctrl, trt = (users[users["variant"] == v] for v in exp.variants)
    counts = {v: int((users["variant"] == v).sum()) for v in exp.variants}

    # 1. Trust checks first: SRM and covariate balance.
    srm = srm_check(counts, exp.expected_split, exp.srm_alpha)
    bal_rows = []
    for col in ("pre_revenue", "pre_sessions", "is_loyalty_member", "tenure_days"):
        r = welch_ttest(ctrl[col].astype(float), trt[col].astype(float))
        bal_rows.append({"covariate": col, "control": ctrl[col].mean(), "treatment": trt[col].mean(),
                         "p_value": r.p_value})
    balance = pd.DataFrame(bal_rows)
    # Several balance tests -> expect ~5% of them "significant" by chance. Holm
    # keeps the family-wise error rate at alpha.
    balance["p_holm"] = holm(balance["p_value"].to_numpy())

    # 2. Power: what we planned vs what we got.
    p1 = exp.baseline_conversion
    required = sample_size_two_proportions(p1, p1 + exp.mde_abs, exp.alpha, exp.power)
    n_min = min(counts.values())
    achieved_power = power_two_proportions(p1, p1 + exp.mde_abs, n_min, exp.alpha)
    achieved_mde = mde_two_proportions(p1, n_min, exp.alpha, exp.power)

    # 3. Primary metric: user-level conversion, two-proportion z-test.
    zt = two_proportion_ztest(int(ctrl["converted"].sum()), len(ctrl),
                              int(trt["converted"].sum()), len(trt), exp.alpha)
    primary = _metric_from_test("conversion", zt.extra["p_a"], zt.extra["p_b"], zt, "two-proportion z")

    # 4. Secondary metrics: revenue/user (raw, CUPED) and orders/user, Welch t.
    secondary = []
    for m in exp.secondary_metrics:
        r = welch_ttest(ctrl[m], trt[m], exp.alpha)
        secondary.append(_metric_from_test(f"{m}_per_user", ctrl[m].mean(), trt[m].mean(), r, "Welch t"))

    cap = users["revenue"].quantile(0.999)  # cap extreme bulk orders, documented choice
    y = users["revenue"].clip(upper=cap).to_numpy()
    x = users["pre_revenue"].clip(upper=users["pre_revenue"].quantile(0.999)).to_numpy()
    theta = cuped_theta(y, x)
    y_adj = cuped_adjust(y, x, theta)
    is_t = (users["variant"] == "treatment").to_numpy()
    r_raw = welch_ttest(y[~is_t], y[is_t], exp.alpha)
    r_cup = welch_ttest(y_adj[~is_t], y_adj[is_t], exp.alpha)
    cuped = {
        "theta": theta,
        "corr_y_x": float(np.corrcoef(y, x)[0, 1]),
        "var_reduction": 1 - y_adj.var(ddof=1) / y.var(ddof=1),
        "raw_diff": r_raw.effect, "raw_se": r_raw.extra["se"], "raw_p": r_raw.p_value,
        "cuped_diff": r_cup.effect, "cuped_se": r_cup.extra["se"], "cuped_p": r_cup.p_value,
        "cuped_ci_low": r_cup.ci_low, "cuped_ci_high": r_cup.ci_high, "cap": float(cap),
    }
    yc = users["converted"].to_numpy(float)
    xc = users["pre_orders"].clip(upper=10).to_numpy(float)
    yc_adj = cuped_adjust(yc, xc)
    rc_raw = welch_ttest(yc[~is_t], yc[is_t], exp.alpha)
    rc_cup = welch_ttest(yc_adj[~is_t], yc_adj[is_t], exp.alpha)
    cuped.update({
        "conv_corr_y_x": float(np.corrcoef(yc, xc)[0, 1]),
        "conv_var_reduction": 1 - yc_adj.var(ddof=1) / yc.var(ddof=1),
        "conv_raw_se": rc_raw.extra["se"], "conv_cuped_se": rc_cup.extra["se"],
        "conv_cuped_diff": rc_cup.effect, "conv_cuped_p": rc_cup.p_value,
        "conv_cuped_ci_low": rc_cup.ci_low, "conv_cuped_ci_high": rc_cup.ci_high,
    })
    secondary.append(MetricResult("revenue_per_user_capped_cuped", float(y[~is_t].mean()),
                                  float(y[is_t].mean()), r_cup.effect,
                                  r_cup.effect / y[~is_t].mean(), r_cup.ci_low, r_cup.ci_high,
                                  r_cup.p_value, "Welch t on CUPED-adjusted"))

    # 5. Guardrails.
    guardrails = []
    stats_by_v = {}
    for v, g in (("control", ctrl), ("treatment", trt)):
        stats_by_v[v] = {
            "aov": ratio_metric(g["revenue"], g["valued_orders"]),
            "return_rate": ratio_metric(g["returned_orders"], g["orders"]),
        }
    for gname in ("aov", "return_rate"):
        bad, tol = exp.guardrails[gname]
        (ma, va), (mb, vb) = stats_by_v["control"][gname], stats_by_v["treatment"][gname]
        rel, lo, hi = relative_change_ci(ma, va, mb, vb)
        guardrails.append(_guardrail(gname, bad, tol, rel, lo, hi))
    bad, tol = exp.guardrails["p95_page_load_ms"]
    rel, lo, hi = cluster_bootstrap_quantile_diff(sessions, "page_load_ms", 0.95)
    guardrails.append(_guardrail("p95_page_load_ms", bad, tol, rel, lo, hi))

    # 6. Segments (exploratory, Holm-corrected; never the basis of the decision).
    seg_rows = []
    for dev, g in users.groupby("primary_device", observed=True):
        c, t = g[g["variant"] == "control"], g[g["variant"] == "treatment"]
        r = two_proportion_ztest(int(c["converted"].sum()), len(c), int(t["converted"].sum()), len(t))
        seg_rows.append({"segment": f"device={dev}", "n": len(g), "control": r.extra["p_a"],
                         "treatment": r.extra["p_b"], "abs_diff": r.effect, "p_value": r.p_value})
    segments = pd.DataFrame(seg_rows)
    segments["p_holm"] = holm(segments["p_value"].to_numpy())

    # 7. Decision rule (pre-registered).
    decision = decide(srm, primary, guardrails, exp.alpha, reasons)
    return ExperimentReport(exp, counts, srm, required, achieved_power, achieved_mde, balance,
                            primary, secondary, cuped, guardrails, segments, decision, reasons)


def decide(srm: dict[str, float | bool], primary: MetricResult, guardrails: list[GuardrailResult],
           alpha: float, reasons: list[str]) -> str:
    """The pre-registered decision rule, in priority order. Appends why to ``reasons``."""
    if srm["srm_detected"]:
        reasons.append("Sample ratio mismatch: assignment or logging is broken; results untrusted.")
        return "DO NOT DECIDE - investigate SRM"
    if primary.p_value >= alpha:
        reasons.append("Primary metric difference is not statistically significant.")
        return "DO NOT SHIP - no detectable effect"
    if primary.abs_diff < 0:
        reasons.append("Primary metric decreased significantly.")
        return "DO NOT SHIP - primary metric got worse"
    reasons.append(
        f"Primary metric improved: {primary.abs_diff * 100:+.2f} pp absolute "
        f"(95% CI {primary.ci_low * 100:+.2f} to {primary.ci_high * 100:+.2f} pp), "
        f"p={primary.p_value:.2g}."
    )
    by_status: dict[str, list[str]] = {}
    for g in guardrails:
        by_status.setdefault(g.status, []).append(g.name)
    if by_status.get("fail"):
        reasons.append(f"Guardrail breach beyond tolerance: {', '.join(by_status['fail'])}.")
        return "DO NOT SHIP - guardrail breach"
    if by_status.get("harm_detected"):
        reasons.append(f"Guardrail harm detected (size unclear): {', '.join(by_status['harm_detected'])}.")
        return "ESCALATE - trade-off decision needed"
    if by_status.get("pass"):
        reasons.append(f"Guardrails within tolerance: {', '.join(by_status['pass'])}.")
    if by_status.get("underpowered"):
        reasons.append(
            "No harm detected but too little data to rule out tolerated-size harm for: "
            f"{', '.join(by_status['underpowered'])} -> monitor after launch."
        )
        return "SHIP - with post-launch guardrail monitoring"
    return "SHIP"
