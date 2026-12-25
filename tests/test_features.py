import numpy as np

from configs.config import TECHNICAL_INDICATORS
from scripts.build_features import build_features


def test_committed_features_match_the_pipeline(raw, processed):
    rebuilt = build_features(raw)
    assert rebuilt[["date", "tic"]].equals(processed[["date", "tic"]])
    for column in TECHNICAL_INDICATORS:
        assert np.allclose(rebuilt[column], processed[column], rtol=1e-6), column


def test_first_day_bands_come_from_the_same_stock(processed):
    """Bollinger bands need two days. The gap must not be filled with another stock's bands."""
    first = processed[processed["date"] == processed["date"].min()]
    assert first["boll_ub"].nunique() == 10
    assert ((first["boll_ub"] / first["close"] - 1).abs() < 0.2).all()
