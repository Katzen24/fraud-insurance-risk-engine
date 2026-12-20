from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import (
    TRANSACTION_ALIASES,
    TRANSACTION_FEATURES,
    amount_band,
    build_claim_features,
    build_transaction_features,
    infer_claim_schema,
    normalize_columns,
    parse_binary_label,
    to_snake_case,
    validate_transactions,
)


def raw_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "step": [1, 30, 50, 51],
            "type": ["TRANSFER", "payment", "CASH_IN", "WIRE"],
            "amount": [1000.0, 50.0, 200.0, 10.0],
            "nameOrig": ["C1", "C2", "C3", "C4"],
            "oldbalanceOrg": [1000.0, 500.0, 100.0, 10.0],
            "newbalanceOrig": [0.0, 450.0, 300.0, 0.0],
            "nameDest": ["C9", "M8", "C7", "C6"],
            "oldbalanceDest": [0.0, 0.0, 400.0, 0.0],
            "newbalanceDest": [0.0, 0.0, 200.0, 10.0],
            "isFraud": [1, 0, 0, 0],
            "isFlaggedFraud": [0, 0, 0, 0],
        }
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("oldbalanceOrg", "oldbalance_org"),
        ("isFlaggedFraud", "is_flagged_fraud"),
        ("Total Claim Amount", "total_claim_amount"),
        ("capital-gains", "capital_gains"),
    ],
)
def test_snake_case(raw: str, expected: str) -> None:
    assert to_snake_case(raw) == expected


def test_paysim_columns_map_to_canonical_names() -> None:
    frame = normalize_columns(raw_transactions(), TRANSACTION_ALIASES)
    assert {"old_balance_orig", "new_balance_orig", "old_balance_dest", "new_balance_dest", "is_fraud"} <= set(frame)


def test_validation_drops_unknown_types_and_normalizes_case() -> None:
    frame = normalize_columns(raw_transactions(), TRANSACTION_ALIASES)
    clean, report = validate_transactions(frame)
    assert len(clean) == 3
    assert report.issues["unknown_type"] == 1
    assert set(clean["type"]) == {"TRANSFER", "PAYMENT", "CASH_IN"}


def test_validation_requires_core_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        validate_transactions(pd.DataFrame({"step": [1], "amount": [1.0]}))


def test_transaction_features_capture_balance_mismatch() -> None:
    frame = normalize_columns(raw_transactions(), TRANSACTION_ALIASES)
    clean, _ = validate_transactions(frame)
    features = build_transaction_features(clean)
    assert list(features.columns) == list(TRANSACTION_FEATURES)
    transfer, payment, cash_in = features.iloc[0], features.iloc[1], features.iloc[2]
    assert transfer["orig_emptied"] == 1
    assert transfer["dest_balance_error"] == pytest.approx(1000.0)
    assert payment["orig_balance_error"] == pytest.approx(0.0)
    assert payment["dest_is_merchant"] == 1
    assert cash_in["orig_balance_error"] == pytest.approx(0.0)
    assert features["hour_of_day"].tolist() == [1, 6, 2]


def test_feature_builder_does_not_read_the_label() -> None:
    frame = normalize_columns(raw_transactions(), TRANSACTION_ALIASES)
    clean, _ = validate_transactions(frame)
    flipped = clean.assign(is_fraud=1 - clean["is_fraud"], is_flagged_fraud=1)
    pd.testing.assert_frame_equal(build_transaction_features(clean), build_transaction_features(flipped))


def test_binary_labels_accept_common_encodings() -> None:
    parsed = parse_binary_label(pd.Series(["Y", "n", "Yes", "FALSE", None]))
    assert parsed.tolist()[:4] == [1, 0, 1, 0]
    assert pd.isna(parsed.iloc[4])
    with pytest.raises(ValueError):
        parse_binary_label(pd.Series(["maybe"]))


def claims_frame() -> pd.DataFrame:
    n = 60
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "claim_id": [f"C{i}" for i in range(n)],
            "policy_annual_premium": rng.uniform(500, 2000, n),
            "total_claim_amount": rng.uniform(1000, 50000, n),
            "incident_type": rng.choice(["theft", "collision"], n),
            "incident_date": pd.date_range("2023-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "claim_status": rng.choice(["approved", "rejected"], n),
            "free_text_notes": [f"note {i}" for i in range(n)],
            "constant_col": 1,
            "fraud_reported": rng.choice(["Y", "N"], n),
        }
    )


def test_claim_schema_drops_ids_leaky_and_free_text_columns() -> None:
    schema = infer_claim_schema(claims_frame())
    assert schema.target == "fraud_reported"
    assert schema.amount == "total_claim_amount"
    assert schema.premium == "policy_annual_premium"
    assert schema.date == "incident_date"
    assert schema.dropped["claim_id"] == "identifier"
    assert "leakage" in schema.dropped["claim_status"]
    assert schema.dropped["free_text_notes"] == "high-cardinality text"
    assert schema.dropped["constant_col"] == "constant"
    assert "incident_type" in schema.categorical


def test_claim_features_tolerate_missing_columns_and_unseen_levels() -> None:
    schema = infer_claim_schema(claims_frame())
    request = pd.DataFrame([{"incident_type": "meteor", "total_claim_amount": 2000, "policy_annual_premium": 1000}])
    features = build_claim_features(request, schema)
    assert list(features.columns) == schema.feature_columns
    assert pd.isna(features.loc[0, "incident_type"])
    assert features.loc[0, "claim_to_premium"] == pytest.approx(2.0)
    assert pd.isna(features.loc[0, "incident_month"])


def test_amount_bands_are_left_closed() -> None:
    bands = amount_band(np.array([0, 999.99, 1000, 5_000_000]))
    assert bands.tolist() == ["<1k", "<1k", "1k-5k", "500k+"]
