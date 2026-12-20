"""Generate the synthetic e-commerce dataset into data/raw/ (deterministic).

Usage:
    python scripts/generate_data.py            # default seed from config (42)
    SHOPSTATS_SEED=7 python scripts/generate_data.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shopstats.config import GEN, RAW_DIR  # noqa: E402
from shopstats.synth import generate, summary, write_raw  # noqa: E402


def main() -> None:
    t0 = time.time()
    ds = generate(GEN)
    paths = write_raw(ds, RAW_DIR)
    print(summary(ds))
    print(f"wrote {len(paths)} files to {RAW_DIR} in {time.time() - t0:.1f}s (seed={GEN.seed})")


if __name__ == "__main__":
    main()
