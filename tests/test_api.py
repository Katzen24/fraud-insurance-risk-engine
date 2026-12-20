from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

CLAIM = {
    "claim_amount": 15000,
    "annual_premium": 900,
    "incident_date": "2024-03-10",
    "attributes": {"incident_type": "theft", "police_report_available": "NO", "months_as_customer": 3},
}
TRANSACTION = {
    "step": 2,
    "type": "TRANSFER",
    "amount": 250000,
    "old_balance_orig": 250000,
    "new_balance_orig": 0,
}


def test_health_is_ok(api_client: TestClient) -> None:
    body = api_client.get("/health").json()
    assert body == {"status": "ok", "database": True, "models": True, "detail": None}


def test_kpis_match_sample_size(api_client: TestClient) -> None:
    body = api_client.get("/kpis").json()
    assert body["source"] == "synthetic-sample"
    assert body["transactions"] > 0 and body["claims"] > 0
    assert 0 < body["observed_fraud_rate"] < 1


def test_high_risk_claims_are_sorted_and_filtered(api_client: TestClient) -> None:
    rows = api_client.get("/cases/high-risk", params={"domain": "claims", "tier": "high", "limit": 25}).json()
    assert rows and all(r["risk_tier"] == "high" for r in rows)
    scores = [r["insurance_index"] for r in rows]
    assert scores == sorted(scores, reverse=True)


def test_high_risk_transactions_filter_by_type(api_client: TestClient) -> None:
    rows = api_client.get(
        "/cases/high-risk", params={"domain": "transactions", "tx_type": "transfer", "limit": 10}
    ).json()
    assert rows and {r["type"] for r in rows} == {"TRANSFER"}


def test_limit_is_validated(api_client: TestClient) -> None:
    assert api_client.get("/cases/high-risk", params={"limit": 0}).status_code == 422


def test_metrics_expose_thresholds_and_test_scores(api_client: TestClient) -> None:
    body = api_client.get("/models/metrics").json()
    for model in ("transaction_fraud", "claim_risk"):
        assert 0 <= body[model]["test"]["pr_auc"] <= 1
        assert "threshold" in body[model]["training"]


def test_predict_returns_three_signals_for_same_entity(api_client: TestClient) -> None:
    response = api_client.post("/predict", json={"transaction": TRANSACTION, "claim": CLAIM, "same_entity": True})
    assert response.status_code == 200
    body = response.json()
    assert body["transaction_fraud"]["flagged"] is True
    index = body["insurance_index"]
    assert index["link_mode"] == "entity"
    assert index["financial_signal"] == body["transaction_fraud"]["percentile"]
    assert sum(index["components"].values()) == pytest.approx(index["index"])


def test_predict_claim_only_uses_segment_prior(api_client: TestClient) -> None:
    body = api_client.post("/predict", json={"claim": CLAIM}).json()
    assert body["transaction_fraud"] is None
    assert body["insurance_index"]["link_mode"] == "segment"


def test_predict_reports_ignored_attributes(api_client: TestClient) -> None:
    claim = {**CLAIM, "attributes": {**CLAIM["attributes"], "favourite_colour": "blue"}}
    body = api_client.post("/predict", json={"claim": claim}).json()
    assert any("favourite_colour" in note for note in body["notes"])


def test_predict_rejects_invalid_payloads(api_client: TestClient) -> None:
    assert api_client.post("/predict", json={}).status_code == 422
    bad_amount = {**TRANSACTION, "amount": -5}
    assert api_client.post("/predict", json={"transaction": bad_amount}).status_code == 422
    bad_type = {**TRANSACTION, "type": "WIRE"}
    assert api_client.post("/predict", json={"transaction": bad_type}).status_code == 422
    assert api_client.post("/predict", json={"claim": CLAIM, "same_entity": True}).status_code == 422
