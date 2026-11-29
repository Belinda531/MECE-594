"""Shared fixtures."""

from __future__ import annotations

import pytest

from olist_pipeline.config import Config
from synthetic import make_raw_tables, write_raw_csvs


@pytest.fixture(scope="session")
def raw_tables():
    """Synthetic raw tables (session-scoped: generated once)."""
    return make_raw_tables()


@pytest.fixture()
def cfg(tmp_path) -> Config:
    """Config whose output folders live in a temp dir."""
    c = Config()
    c.paths.raw_dir = str(tmp_path / "raw")
    c.paths.processed_dir = str(tmp_path / "processed")
    c.paths.artifacts_dir = str(tmp_path / "artifacts")
    c.paths.reports_dir = str(tmp_path / "reports")
    c.preprocessing.rare_category_min_frequency = 20
    return c


@pytest.fixture()
def raw_dir(tmp_path, raw_tables):
    """Synthetic raw CSVs written to disk with Olist's file names."""
    directory = tmp_path / "raw"
    write_raw_csvs(raw_tables, directory)
    return directory
