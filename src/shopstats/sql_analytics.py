"""Run the analytics SQL in sql/ with DuckDB (an in-process OLAP database).

Docs: docs/10-sql-for-analytics.md. Notebook: notebooks/07_sql_analytics.ipynb.

Layers, as in a warehouse:
    raw_*  (bronze)  - the CSV files loaded as-is
    stg_*  (silver)  - sql/00_staging.sql: dedup, bot removal, null handling
    query results    - sql/01..06: cohorts, funnels, percentiles, metrics, RFM, DQ
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from shopstats.config import EXP, RAW_DIR, SQL_DIR, ExperimentConfig
from shopstats.io import TABLES, ensure_data

QUERIES = {
    "cohort_retention": "01_cohort_retention.sql",
    "checkout_funnel": "02_checkout_funnel.sql",
    "percentiles": "03_percentiles.sql",
    "experiment_user_metrics": "04_experiment_user_metrics.sql",
    "rfm": "05_rfm.sql",
    "data_quality": "06_data_quality_checks.sql",
}

# Explicit column types for the columns DuckDB's sniffer could guess wrong
# (all-null samples, booleans stored as text...).
_TYPES = {
    "orders": "{'order_value': 'DOUBLE', 'coupon_code': 'VARCHAR', 'is_returned': 'BOOLEAN'}",
    "sessions": "{'device': 'VARCHAR'}",
    "users": "{'age': 'DOUBLE', 'signup_date': 'DATE'}",
}


def connect(raw_dir: Path = RAW_DIR, exp: ExperimentConfig = EXP,
            database: str = ":memory:") -> duckdb.DuckDBPyConnection:
    """Create a connection with raw tables, experiment params and staging views."""
    ensure_data(raw_dir)
    con = duckdb.connect(database)
    for t in TABLES:
        path = (raw_dir / f"{t}.csv.gz").as_posix()
        types = f", types={_TYPES[t]}" if t in _TYPES else ""
        con.execute(
            f"CREATE OR REPLACE TABLE raw_{t} AS "
            f"SELECT * FROM read_csv('{path}', header=true, auto_detect=true{types})"
        )
    con.execute(
        "CREATE OR REPLACE TABLE exp_params AS SELECT "
        f"DATE '{exp.start}' AS start_date, DATE '{exp.end}' AS end_date, "
        f"{exp.pre_period_days} AS pre_period_days, '{exp.experiment_id}' AS experiment_id"
    )
    run_script(con, SQL_DIR / "00_staging.sql")
    return con


def run_script(con: duckdb.DuckDBPyConnection, path: Path) -> None:
    """Execute a multi-statement SQL file (DDL)."""
    con.execute(path.read_text())


def run_query(con: duckdb.DuckDBPyConnection, name: str) -> pd.DataFrame:
    """Run one named query from QUERIES and return a DataFrame."""
    sql = (SQL_DIR / QUERIES[name]).read_text()
    return con.execute(sql).df()


def retention_matrix(cohorts: pd.DataFrame) -> pd.DataFrame:
    """Pivot the long cohort table into the classic triangle (cohort x week)."""
    return cohorts.pivot(index="cohort", columns="week_number", values="retention_rate")


def run_all(con: duckdb.DuckDBPyConnection | None = None) -> dict[str, pd.DataFrame]:
    con = con or connect()
    return {name: run_query(con, name) for name in QUERIES}
