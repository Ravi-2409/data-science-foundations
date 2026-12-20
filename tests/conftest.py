"""Shared fixtures: a SMALL deterministic dataset so the suite runs in seconds."""

from __future__ import annotations

import os

# Small data: one thread is fastest and avoids OpenMP oversubscription on CI runners.
os.environ.setdefault("OMP_NUM_THREADS", "1")

from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from shopstats.cleaning import CleanData, clean_all  # noqa: E402
from shopstats.config import GEN  # noqa: E402
from shopstats.io import load_raw  # noqa: E402
from shopstats.synth import Dataset, generate, write_raw  # noqa: E402

SMALL = replace(GEN, n_users=5_000, n_bots=5, seed=123)


@pytest.fixture(scope="session")
def small_dataset() -> Dataset:
    return generate(SMALL)


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory: pytest.TempPathFactory, small_dataset: Dataset) -> Path:
    d = tmp_path_factory.mktemp("raw")
    write_raw(small_dataset, d)
    return d


@pytest.fixture(scope="session")
def clean(raw_dir: Path) -> CleanData:
    return clean_all(load_raw(raw_dir))
