"""Run one (or all) of the DuckDB queries in sql/ and print the result.

Usage:
    python scripts/run_sql.py                    # list queries
    python scripts/run_sql.py checkout_funnel    # run one
    python scripts/run_sql.py all
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from shopstats import sql_analytics as sqla  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        print("queries:", ", ".join(sqla.QUERIES))
        return
    con = sqla.connect()
    names = list(sqla.QUERIES) if sys.argv[1] == "all" else sys.argv[1:]
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    for name in names:
        print(f"\n-- {name} ({sqla.QUERIES[name]})")
        print(sqla.run_query(con, name).head(40).to_string(index=False))


if __name__ == "__main__":
    main()
