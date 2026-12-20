"""Central configuration: paths, seeds and the experiment's pre-registered design.

Everything that a reviewer might want to audit after an experiment (the dates, the
metric definitions, alpha, the minimum detectable effect) lives here, in code, so
that it is versioned with the analysis. Changing these values after looking at the
results is exactly the "garden of forking paths" problem described in
docs/04-hypothesis-testing.md.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

# Repo root = two levels above this file (src/shopstats/config.py -> repo/)
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = Path(os.environ.get("SHOPSTATS_DATA_DIR", REPO_ROOT / "data"))
RAW_DIR: Path = DATA_DIR / "raw"
DUCKDB_PATH: Path = DATA_DIR / "shop.duckdb"
SQL_DIR: Path = REPO_ROOT / "sql"
REPORTS_DIR: Path = REPO_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

# One seed for the whole repo -> every number in the docs is reproducible.
SEED: int = int(os.environ.get("SHOPSTATS_SEED", "42"))


@dataclass(frozen=True)
class GeneratorConfig:
    """Knobs for scripts/generate_data.py (see src/shopstats/synth.py)."""

    n_users: int = 40_000
    signup_start: date = date(2026, 1, 1)
    signup_end: date = date(2026, 6, 30)
    data_end: date = date(2026, 7, 28)  # last day of the experiment
    n_bots: int = 25  # outlier "users" with absurd session counts
    seed: int = SEED


@dataclass(frozen=True)
class ExperimentConfig:
    """The pre-registered design of the checkout A/B test.

    Written down BEFORE the test starts (in a real company: in the experiment
    platform or a design doc). The analysis code reads these values and never
    tunes them after the fact.
    """

    experiment_id: str = "exp_one_page_checkout_v1"
    start: date = date(2026, 7, 1)
    end: date = date(2026, 7, 28)  # inclusive, 4 full weeks (covers weekly cycles)
    pre_period_days: int = 56  # 8 weeks before start: window for CUPED covariates
    variants: tuple[str, ...] = ("control", "treatment")
    expected_split: tuple[float, ...] = (0.5, 0.5)
    alpha: float = 0.05  # two-sided type I error rate
    power: float = 0.80  # 1 - beta
    baseline_conversion: float = 0.17  # from historical data, used for sizing
    mde_abs: float = 0.015  # minimum detectable effect, absolute (1.5 pp)
    srm_alpha: float = 0.001  # strict threshold: SRM checks run on every test
    primary_metric: str = "converted"
    secondary_metrics: tuple[str, ...] = ("revenue", "orders")
    # guardrail -> (direction that is bad, max tolerated relative change)
    guardrails: dict[str, tuple[str, float]] = field(
        default_factory=lambda: {
            "aov": ("decrease", 0.05),  # average order value
            "return_rate": ("increase", 0.10),
            "p95_page_load_ms": ("increase", 0.10),
        }
    )


GEN = GeneratorConfig()
EXP = ExperimentConfig()
