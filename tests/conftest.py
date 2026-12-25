"""Shared fixtures. Tests run on the CSVs committed in data/, so they need no network."""

import pandas as pd
import pytest

from configs.config import PROCESSED_DATA_PATH, RAW_DATA_PATH


@pytest.fixture(scope="session")
def processed() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DATA_PATH)


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    return pd.read_csv(RAW_DATA_PATH)


@pytest.fixture(scope="session")
def short_test_period(processed) -> pd.DataFrame:
    """History plus the first 60 trading days of 2022, so test-split episodes stay fast."""
    dates = sorted(processed.loc[processed["date"] >= "2022-01-01", "date"].unique())
    return processed[processed["date"] <= dates[59]].reset_index(drop=True)
