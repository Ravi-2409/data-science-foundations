"""Loading the raw tables with explicit types.

Explicit dtypes are a mini data contract: if a producer changes a column's type,
we fail loudly here instead of silently computing nonsense downstream.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from shopstats.config import RAW_DIR

TABLES = ("users", "sessions", "events", "orders", "assignments")

# column -> pandas dtype; datetime columns are parsed separately.
SCHEMAS: dict[str, dict[str, str]] = {
    "users": {
        "user_id": "string",
        "country": "category",
        "primary_device": "category",
        "acquisition_channel": "category",
        "is_loyalty_member": "bool",
        "age": "float64",
    },
    "sessions": {
        "session_id": "string",
        "user_id": "string",
        "device": "category",
        "pages_viewed": "int64",
        "page_load_ms": "int64",
    },
    "events": {
        "event_id": "string",
        "session_id": "string",
        "user_id": "string",
        "event_name": "category",
    },
    "orders": {
        "order_id": "string",
        "session_id": "string",
        "user_id": "string",
        "order_value": "float64",
        "n_items": "int64",
        "coupon_code": "string",
        "is_returned": "bool",
    },
    "assignments": {
        "experiment_id": "string",
        "user_id": "string",
        "variant": "category",
    },
}
DATES: dict[str, list[str]] = {
    "users": ["signup_date"],
    "sessions": ["session_start"],
    "events": ["event_ts"],
    "orders": ["order_ts"],
    "assignments": ["assigned_at"],
}


def raw_exists(raw_dir: Path = RAW_DIR) -> bool:
    return all((raw_dir / f"{t}.csv.gz").exists() for t in TABLES)


def ensure_data(raw_dir: Path = RAW_DIR) -> None:
    """Generate the dataset if it is not on disk yet (used by notebooks)."""
    if not raw_exists(raw_dir):
        from shopstats.synth import generate, write_raw

        write_raw(generate(), raw_dir)


def load_table(name: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Read one raw table and enforce its schema."""
    if name not in TABLES:
        raise ValueError(f"unknown table {name!r}; expected one of {TABLES}")
    df = pd.read_csv(
        raw_dir / f"{name}.csv.gz",
        dtype=SCHEMAS[name],
        parse_dates=DATES[name],
    )
    missing = set(SCHEMAS[name]) - set(df.columns)
    if missing:
        raise ValueError(f"{name}: contract violation, missing columns {sorted(missing)}")
    return df


def load_raw(raw_dir: Path = RAW_DIR, tables: tuple[str, ...] = TABLES) -> dict[str, pd.DataFrame]:
    """Load all (or selected) raw tables, generating them first if needed."""
    ensure_data(raw_dir)
    return {t: load_table(t, raw_dir) for t in tables}
