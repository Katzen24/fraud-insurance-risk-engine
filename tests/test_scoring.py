from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.composite import assign_tier, combine, composite_one, exposure_score
from src.config import CompositeWeights
from src.modeling import best_f1_threshold, reference_quantiles, score_percentile
from src.train import downsample_negatives, temporal_split


def test_percentile_is_monotonic_and_bounded() -> None:
    reference = reference_quantiles(np.linspace(0, 1, 500))
    values = score_percentile(np.array([-1.0, 0.1, 0.5, 0.9, 2.0]), reference)
    assert np.all(np.diff(values) >= 0)
    assert values[0] == 0.0 and values[-1] == 1.0
    assert values[2] == pytest.approx(0.5, abs=0.01)


def test_composite_contributions_sum_to_index() -> None:
    weights = CompositeWeights(0.5, 0.3, 0.2)
    index, claim, exposure, financial = combine([0.9, 0.1], [0.5, 0.5], [0.2, 0.8], weights)
    np.testing.assert_allclose(index, claim + exposure + financial)
    assert index[0] == pytest.approx(0.5 * 0.9 + 0.3 * 0.5 + 0.2 * 0.2)


def test_missing_financial_signal_renormalizes_weights() -> None:
    weights = CompositeWeights(0.5, 0.3, 0.2)
    result = composite_one(0.8, 0.4, None, "segment", weights, 0.6, 0.8)
    assert result.link_mode == "none"
    assert result.financial_component == 0.0
    assert result.index == pytest.approx((0.5 * 0.8 + 0.3 * 0.4) / 0.8)


def test_tiers_use_inclusive_cutoffs() -> None:
    assert assign_tier([0.2, 0.6, 0.79, 0.8], 0.6, 0.8).tolist() == ["low", "elevated", "elevated", "high"]


def test_exposure_falls_back_to_neutral_without_references() -> None:
    assert exposure_score(1000.0, None, None, None).tolist() == [0.5]


def test_temporal_split_never_mixes_time_periods() -> None:
    steps = pd.Series(np.repeat(np.arange(1, 101), 10))
    splits = temporal_split(steps)
    assert steps.loc[splits.train].max() < steps.loc[splits.valid].min()
    assert steps.loc[splits.valid].max() < steps.loc[splits.test].min()
    assert len(splits.train) + len(splits.valid) + len(splits.test) == len(steps)


def test_downsampling_keeps_every_positive() -> None:
    labels = pd.Series([1] * 20 + [0] * 980)
    kept = downsample_negatives(labels, max_rows=200, random_state=0)
    assert len(kept) == 200
    assert labels.loc[kept].sum() == 20


def test_best_threshold_separates_a_clean_problem() -> None:
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert 0.3 < best_f1_threshold(y, scores) <= 0.8


def test_pipeline_writes_consistent_insurance_scores(pipeline_env: Path) -> None:
    with sqlite3.connect(pipeline_env / "data" / "risk_engine.db") as conn:
        scored = pd.read_sql_query("SELECT * FROM insurance_scores", conn)
        prior = pd.read_sql_query("SELECT * FROM segment_financial_prior", conn)
        tx_splits = pd.read_sql_query("SELECT split, COUNT(*) n FROM transaction_scores GROUP BY split", conn)
    assert scored["insurance_index"].between(0, 1).all()
    parts = scored[["claim_component", "exposure_component", "financial_component"]].sum(axis=1)
    np.testing.assert_allclose(parts, scored["insurance_index"], atol=1e-9)
    assert set(scored["link_mode"]) <= {"segment", "none"}
    assert prior["financial_prior"].between(0, 1).all()
    assert set(tx_splits["split"]) == {"train", "valid", "test"}
    assert set(scored["split"]) == {"train", "valid", "test"}
