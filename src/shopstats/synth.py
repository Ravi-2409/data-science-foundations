"""Synthetic data generator for the fictional online store "Northwind Threads".

Why synthetic data? Because we KNOW the truth. The generator plants:

* a real but small treatment effect: the new one-page checkout raises the
  checkout -> purchase step by ~10% relative, which becomes a ~1.5-2 pp lift in
  user-level conversion during the 4-week experiment;
* a confounder: loyalty members use coupons more often AND spend more, so a naive
  "coupon users spend more" analysis overstates the causal coupon effect
  (true effect: +3% order value);
* outliers: 25 bot accounts with hundreds of sessions and ~0.3% bulk orders whose
  value is 15-40x a normal order;
* missing values: age is missing more often for social-media signups (MAR),
  0.4% of order values are lost by a logging bug (MCAR), 1% of session devices
  are missing, coupon code is NULL when no coupon was used (structural);
* duplicates: 0.2% of orders are delivered twice (at-least-once pipelines);
* a small latency regression in treatment (+3% page load) to exercise guardrails.

Because the truth is known, tests can check that the statistical methods recover
it (see tests/test_generator.py and tests/test_experiment.py).

All randomness flows from one ``numpy.random.Generator`` seeded in config.py, so
the same seed always produces byte-identical CSVs.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from shopstats.config import EXP, GEN, RAW_DIR, ExperimentConfig, GeneratorConfig

COUNTRIES = np.array(["US", "UK", "DE", "FR", "IN", "BR"])
COUNTRY_P = np.array([0.38, 0.14, 0.12, 0.10, 0.16, 0.10])
DEVICES = np.array(["mobile", "desktop", "tablet"])
DEVICE_P = np.array([0.58, 0.34, 0.08])
CHANNELS = np.array(["organic", "paid_search", "social", "email", "referral"])
CHANNEL_P = np.array([0.35, 0.25, 0.18, 0.12, 0.10])

# Funnel step probabilities (per session). Tuned so that user-level conversion in
# a 4-week window is ~17%, matching EXP.baseline_conversion.
P_VIEW_PRODUCT = 0.82
P_CART_BASE = 0.15
P_CHECKOUT_GIVEN_CART = 0.62
P_PURCHASE_GIVEN_CHECKOUT = 0.50
TRUE_RELATIVE_LIFT = 0.10  # treatment effect on checkout -> purchase
TRUE_COUPON_EFFECT = 0.03  # causal effect of a coupon on order value (+3%)
TREATMENT_LATENCY_FACTOR = 1.03  # +3% page load time in treatment
# User heterogeneity: wide spread = some heavy buyers, many light ones. This is what
# makes pre-period behaviour predictive of in-experiment behaviour (CUPED's fuel).
SPEND_SIGMA = 1.0
ENGAGE_SIGMA = 0.7
CART_SPEND_EXP = 1.0


@dataclass
class Dataset:
    """The raw tables, as they would land in a data lake's bronze layer."""

    users: pd.DataFrame
    sessions: pd.DataFrame
    events: pd.DataFrame
    orders: pd.DataFrame
    assignments: pd.DataFrame

    def tables(self) -> dict[str, pd.DataFrame]:
        return {
            "users": self.users,
            "sessions": self.sessions,
            "events": self.events,
            "orders": self.orders,
            "assignments": self.assignments,
        }


def hash_bucket(experiment_id: str, user_id: str, buckets: int = 10_000) -> int:
    """Deterministic bucketing, the way real experimentation platforms do it.

    md5(experiment_id + ":" + user_id) -> integer -> modulo. Properties:
    * the same user always lands in the same bucket (stable across sessions/devices
      if user_id is stable),
    * salting with experiment_id makes buckets independent ACROSS experiments,
      so being in treatment for test A says nothing about test B.
    """
    digest = hashlib.md5(f"{experiment_id}:{user_id}".encode()).hexdigest()
    return int(digest[:8], 16) % buckets


def assign_variant(experiment_id: str, user_id: str, split: float = 0.5) -> str:
    """Map a user to 'control' or 'treatment' using hash_bucket."""
    return "treatment" if hash_bucket(experiment_id, user_id) < split * 10_000 else "control"


def _days_between(a: date, b: date) -> int:
    return (b - a).days


def _make_users(cfg: GeneratorConfig, rng: np.random.Generator) -> pd.DataFrame:
    n = cfg.n_users
    span = _days_between(cfg.signup_start, cfg.signup_end) + 1
    # Growing business: later days get more signups (triangular-ish weights).
    day_w = np.linspace(1.0, 2.0, span)
    signup_offset = rng.choice(span, size=n, p=day_w / day_w.sum())
    signup = pd.to_datetime(cfg.signup_start) + pd.to_timedelta(signup_offset, unit="D")

    country = rng.choice(COUNTRIES, size=n, p=COUNTRY_P)
    device = rng.choice(DEVICES, size=n, p=DEVICE_P)
    # Acquisition mix shifts over time: marketing scales social ads, so later
    # cohorts contain more (lower-engagement) social signups. A cohort chart that
    # ignores this "mix shift" would blame the product for a marketing decision.
    frac = signup_offset / (span - 1)
    p_social = 0.10 + 0.16 * frac
    u_ch = rng.random(n)
    other = rng.choice(CHANNELS[CHANNELS != "social"], size=n,
                       p=CHANNEL_P[CHANNELS != "social"] / CHANNEL_P[CHANNELS != "social"].sum())
    channel = np.where(u_ch < p_social, "social", other)

    # Loyalty membership (the confounder). Email/referral signups and desktop users
    # join more often.
    logit = (
        -1.45
        + 1.2 * (channel == "email")
        + 0.5 * (channel == "referral")
        + 0.4 * (device == "desktop")
    )
    loyalty = rng.random(n) < 1 / (1 + np.exp(-logit))

    age = np.clip(rng.normal(35 + 4 * loyalty, 11), 18, 80).round()
    # Missing At Random: social signups skip the optional age field more often.
    p_age_missing = 0.08 + 0.20 * (channel == "social")
    age = np.where(rng.random(n) < p_age_missing, np.nan, age)

    users = pd.DataFrame(
        {
            "user_id": [f"u{i:06d}" for i in range(1, n + 1)],
            "signup_date": signup.date,
            "country": country,
            "primary_device": device,
            "acquisition_channel": channel,
            "is_loyalty_member": loyalty,
            "age": age,
        }
    )
    return users


def _latent_traits(users: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Hidden per-user traits that drive behaviour (never exported)."""
    n = len(users)
    loyal = users["is_loyalty_member"].to_numpy()
    spend = rng.lognormal(0.0, SPEND_SIGMA, n) * np.where(loyal, 1.35, 1.0)
    engage = rng.lognormal(0.0, ENGAGE_SIGMA, n) * np.where(loyal, 1.25, 1.0)
    channel = users["acquisition_channel"].to_numpy()
    engage = engage * np.select([channel == "social", channel == "email", channel == "referral"],
                                [0.75, 1.15, 1.10], 1.0)
    return pd.DataFrame({"spend": spend, "engage": engage})


def _make_sessions(
    users: pd.DataFrame,
    traits: pd.DataFrame,
    cfg: GeneratorConfig,
    exp: ExperimentConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate sessions on a user x week grid with decaying activity (retention)."""
    end = pd.Timestamp(cfg.data_end)
    signup = pd.to_datetime(users["signup_date"])
    n_weeks = ((end - signup).dt.days // 7 + 1).to_numpy()

    # Expand to user-week rows: user index repeated n_weeks times, week k = 0..n-1.
    uidx = np.repeat(np.arange(len(users)), n_weeks)
    week = np.concatenate([np.arange(k) for k in n_weeks])
    engage = traits["engage"].to_numpy()[uidx]
    # Classic retention curve: steep early drop, then a flattening plateau.
    p_active = np.clip(engage * (0.16 + 0.55 * (week + 1.0) ** -0.7), 0, 0.95)
    active = rng.random(len(uidx)) < p_active
    uidx, week, engage = uidx[active], week[active], engage[active]

    n_sess = 1 + rng.poisson(0.35 * engage)
    uidx = np.repeat(uidx, n_sess)
    week = np.repeat(week, n_sess)

    start = signup.to_numpy()[uidx] + (week * 7 + rng.integers(0, 7, len(uidx))).astype(
        "timedelta64[D]"
    )
    # Evening-heavy hour-of-day profile.
    hour_w = np.array([1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 5, 5, 6, 6, 5, 5, 5, 6, 7, 8, 8, 7, 4, 2])
    hours = rng.choice(24, size=len(uidx), p=hour_w / hour_w.sum())
    secs = hours * 3600 + rng.integers(0, 3600, len(uidx))
    start = start + secs.astype("timedelta64[s]")
    keep = start <= np.datetime64(end + pd.Timedelta(days=1))
    uidx, start = uidx[keep], start[keep]

    sessions = pd.DataFrame({"_uidx": uidx, "session_start": start})
    sessions = sessions.sort_values(["session_start", "_uidx"], kind="stable")
    sessions = sessions.reset_index(drop=True)
    return sessions


def _add_bots(
    users: pd.DataFrame, cfg: GeneratorConfig, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bot accounts: extreme session counts, never buy. Classic outliers."""
    n0 = len(users)
    ids = [f"u{i:06d}" for i in range(n0 + 1, n0 + cfg.n_bots + 1)]
    bots = pd.DataFrame(
        {
            "user_id": ids,
            "signup_date": [cfg.signup_start + timedelta(days=150)] * cfg.n_bots,
            "country": rng.choice(COUNTRIES, cfg.n_bots),
            "primary_device": "desktop",
            "acquisition_channel": "organic",
            "is_loyalty_member": False,
            "age": np.nan,
        }
    )
    counts = rng.integers(1_500, 3_000, cfg.n_bots)
    bidx = np.repeat(np.arange(n0, n0 + cfg.n_bots), counts)
    lo = pd.Timestamp(cfg.signup_start + timedelta(days=150)).value // 10**9
    hi = pd.Timestamp(cfg.data_end).value // 10**9
    ts = pd.to_datetime(rng.integers(lo, hi, len(bidx)), unit="s")
    bot_sessions = pd.DataFrame({"_uidx": bidx, "session_start": ts})
    return pd.concat([users, bots], ignore_index=True), bot_sessions


def generate(cfg: GeneratorConfig = GEN, exp: ExperimentConfig = EXP) -> Dataset:
    """Generate the whole dataset deterministically from ``cfg.seed``."""
    rng = np.random.default_rng(cfg.seed)
    users = _make_users(cfg, rng)
    traits = _latent_traits(users, rng)
    sessions = _make_sessions(users, traits, cfg, exp, rng)
    users, bot_sessions = _add_bots(users, cfg, rng)
    n_real = len(traits)
    bot_traits = pd.DataFrame({"spend": np.ones(cfg.n_bots), "engage": np.ones(cfg.n_bots)})
    traits = pd.concat([traits, bot_traits], ignore_index=True)
    is_bot = np.r_[np.zeros(n_real, bool), np.ones(cfg.n_bots, bool)]

    sessions = pd.concat([sessions, bot_sessions], ignore_index=True)
    sessions = sessions.sort_values(["session_start", "_uidx"], kind="stable")
    sessions = sessions.reset_index(drop=True)
    sessions["session_id"] = [f"s{i:07d}" for i in range(1, len(sessions) + 1)]
    u = sessions["_uidx"].to_numpy()
    sessions["user_id"] = users["user_id"].to_numpy()[u]
    ns = len(sessions)

    # Experiment: deterministic hash assignment for everybody, but only users who
    # show up during the window are "exposed" and recorded in the assignment log.
    variant_of_user = np.array([assign_variant(exp.experiment_id, x) for x in users["user_id"]])
    st = sessions["session_start"]
    in_window = (st >= pd.Timestamp(exp.start)) & (st < pd.Timestamp(exp.end) + pd.Timedelta(days=1))
    in_window = in_window.to_numpy()
    treated = in_window & (variant_of_user[u] == "treatment")

    # Device: mostly the user's primary device; 1% missing (client SDK bug).
    primary = users["primary_device"].to_numpy()[u]
    other = rng.choice(DEVICES, ns, p=DEVICE_P)
    device = np.where(rng.random(ns) < 0.85, primary, other).astype(object)
    device[rng.random(ns) < 0.01] = None
    sessions["device"] = device

    spend = traits["spend"].to_numpy()[u]
    engage = traits["engage"].to_numpy()[u]
    loyal = users["is_loyalty_member"].to_numpy()[u]
    bot = is_bot[u]
    sessions["pages_viewed"] = np.where(bot, rng.integers(40, 120, ns), 1 + rng.poisson(3 * engage))

    base_ms = np.where(device == "mobile", 1450.0, np.where(device == "tablet", 1300.0, 1000.0))
    load = rng.lognormal(np.log(base_ms), 0.35)
    load = np.where(treated, load * TREATMENT_LATENCY_FACTOR, load)
    sessions["page_load_ms"] = load.round().astype(int)

    # Funnel (each step conditional on the previous one).
    viewed = rng.random(ns) < P_VIEW_PRODUCT
    p_cart = np.clip(P_CART_BASE * spend**CART_SPEND_EXP * np.where(loyal, 1.2, 1.0), 0, 0.9)
    cart = viewed & (rng.random(ns) < p_cart) & ~bot
    checkout = cart & (rng.random(ns) < P_CHECKOUT_GIVEN_CART)
    p_buy = np.where(treated, P_PURCHASE_GIVEN_CHECKOUT * (1 + TRUE_RELATIVE_LIFT), P_PURCHASE_GIVEN_CHECKOUT)
    purchase = checkout & (rng.random(ns) < p_buy)

    events = _make_events(sessions, viewed, cart, checkout, purchase, rng)
    orders = _make_orders(sessions, purchase, spend, loyal, rng)

    # Assignment log: first exposure in the window per user.
    exposed = sessions.loc[in_window, ["user_id", "session_start"]]
    first = exposed.groupby("user_id", as_index=False)["session_start"].min()
    first = first.rename(columns={"session_start": "assigned_at"})
    vmap = dict(zip(users["user_id"], variant_of_user, strict=True))
    first["experiment_id"] = exp.experiment_id
    first["variant"] = first["user_id"].map(vmap)
    assignments = first[["experiment_id", "user_id", "variant", "assigned_at"]]

    sessions = sessions.drop(columns=["_uidx"])
    sessions = sessions[["session_id", "user_id", "session_start", "device", "pages_viewed", "page_load_ms"]]
    return Dataset(users, sessions, events, orders, assignments.reset_index(drop=True))


def _make_events(
    sessions: pd.DataFrame,
    viewed: np.ndarray,
    cart: np.ndarray,
    checkout: np.ndarray,
    purchase: np.ndarray,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Funnel events, one row per step reached, with increasing timestamps."""
    frames = []
    offset = np.zeros(len(sessions))
    steps = [
        ("session_start", np.ones(len(sessions), bool)),
        ("view_product", viewed),
        ("add_to_cart", cart),
        ("begin_checkout", checkout),
        ("purchase", purchase),
    ]
    for name, mask in steps:
        offset = offset + rng.exponential(60, len(sessions))
        ts = sessions["session_start"] + pd.to_timedelta(offset.round(), unit="s")
        frames.append(
            pd.DataFrame(
                {
                    "session_id": sessions["session_id"][mask],
                    "user_id": sessions["user_id"][mask],
                    "event_name": name,
                    "event_ts": ts[mask],
                }
            )
        )
    events = pd.concat(frames).sort_values(["event_ts", "session_id"], kind="stable")
    events = events.reset_index(drop=True)
    events.insert(0, "event_id", [f"e{i:08d}" for i in range(1, len(events) + 1)])
    return events


def _make_orders(
    sessions: pd.DataFrame,
    purchase: np.ndarray,
    spend: np.ndarray,
    loyal: np.ndarray,
    rng: np.random.Generator,
) -> pd.DataFrame:
    s = sessions.loc[purchase]
    n = len(s)
    sp, ly = spend[purchase], loyal[purchase]
    n_items = 1 + rng.poisson(1.1, n)
    # Confounder: loyalty members get emailed coupons -> use them more often.
    has_coupon = rng.random(n) < np.where(ly, 0.40, 0.15)
    pct = rng.choice([10, 15, 20], n)
    # Spend propensity drives HOW OFTEN people buy (strongly) and basket size (mildly).
    basket = rng.lognormal(np.log(38.0), 0.55, n) * sp**0.35 * n_items**0.8
    basket = basket * np.where(ly, 1.25, 1.0)  # members buy premium lines
    basket = basket * np.where(has_coupon, 1 + TRUE_COUPON_EFFECT, 1.0)
    value = basket * (1 - np.where(has_coupon, pct, 0) / 100)
    # Bulk/wholesale outliers.
    bulk = rng.random(n) < 0.003
    value = np.where(bulk, value * rng.uniform(15, 40, n), value)
    value = value.round(2)
    value[rng.random(n) < 0.004] = np.nan  # logging bug: MCAR missing values
    returned = rng.random(n) < (0.07 + 0.03 * (n_items > 3))

    orders = pd.DataFrame(
        {
            "session_id": s["session_id"].to_numpy(),
            "user_id": s["user_id"].to_numpy(),
            "order_ts": (s["session_start"]
                         + pd.to_timedelta(rng.integers(120, 900, n), unit="s")).to_numpy(),
            "order_value": value,
            "n_items": n_items,
            "coupon_code": np.where(has_coupon, np.char.add("SAVE", pct.astype(str)), None),
            "is_returned": returned,
        }
    )
    orders.insert(0, "order_id", [f"o{i:07d}" for i in range(1, n + 1)])
    # At-least-once delivery: ~0.2% of orders arrive twice (exact duplicates).
    dup = orders.sample(frac=0.002, random_state=int(rng.integers(0, 2**31)))
    orders = pd.concat([orders, dup]).sort_values(["order_ts", "order_id"], kind="stable")
    return orders.reset_index(drop=True)


def write_raw(ds: Dataset, out_dir: Path = RAW_DIR) -> dict[str, Path]:
    """Write every table as gzip CSV (a stand-in for files landing in a lake)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, df in ds.tables().items():
        p = out_dir / f"{name}.csv.gz"
        # mtime=0 makes the gzip header deterministic -> byte-identical reruns.
        df.to_csv(p, index=False, compression={"method": "gzip", "mtime": 0})
        paths[name] = p
    return paths


def summary(ds: Dataset) -> str:
    """Human-readable row counts for the CLI."""
    lines = [f"{k:<12} {len(v):>9,} rows" for k, v in ds.tables().items()]
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    t0 = datetime.now()
    d = generate()
    print(summary(d))
    print(f"generated in {(datetime.now() - t0).total_seconds():.1f}s")
