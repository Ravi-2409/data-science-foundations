"""Run the full analysis and write reports/ab_test_decision_memo.md + figures.

Usage:
    python scripts/run_analysis.py              # everything
    python scripts/run_analysis.py --no-figures # skip matplotlib output
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shopstats.pipeline import run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-figures", action="store_true", help="skip writing PNG figures")
    args = ap.parse_args()
    run(make_figures=not args.no_figures)


if __name__ == "__main__":
    main()
