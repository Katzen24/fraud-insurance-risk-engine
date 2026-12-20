from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TransactionType = Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
Domain = Literal["transactions", "claims"]
Tier = Literal["low", "elevated", "high"]
LinkMode = Literal["entity", "segment", "none"]


class TransactionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int = Field(1, ge=0, description="Hour index since the start of the simulation")
    type: TransactionType
    amount: float = Field(..., ge=0)
    old_balance_orig: float = Field(..., ge=0)
    new_balance_orig: float = Field(..., ge=0)
    old_balance_dest: float = Field(0.0, ge=0)
    new_balance_dest: float = Field(0.0, ge=0)
    dest_is_merchant: bool = False


class ClaimIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_amount: float | None = Field(None, ge=0)
    annual_premium: float | None = Field(None, gt=0)
    incident_date: date | None = None
    attributes: dict[str, str | float | int | bool | None] = Field(default_factory=dict)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction: TransactionIn | None = None
    claim: ClaimIn | None = None
    same_entity: bool = Field(
        False,
        description="True only when the transaction and the claim belong to the same customer. "
        "Otherwise the financial signal comes from the amount-band segment prior.",
    )

    @model_validator(mode="after")
    def require_payload(self) -> PredictRequest:
        if self.transaction is None and self.claim is None:
            raise ValueError("Send at least a transaction or a claim")
        if self.same_entity and (self.transaction is None or self.claim is None):
            raise ValueError("same_entity requires both a transaction and a claim")
        return self


class FeatureEffect(BaseModel):
    feature: str
    effect: float


class ModelScore(BaseModel):
    score: float
    percentile: float
    flagged: bool
    threshold: float
    sensitivity: list[FeatureEffect]


class IndexComponents(BaseModel):
    claim: float
    exposure: float
    financial: float


class InsuranceIndex(BaseModel):
    index: float
    tier: Tier
    link_mode: LinkMode
    exposure_score: float
    financial_signal: float | None
    components: IndexComponents
    weights: IndexComponents


class PredictResponse(BaseModel):
    transaction_fraud: ModelScore | None
    claim_risk: ModelScore | None
    insurance_index: InsuranceIndex | None
    notes: list[str]


class Kpis(BaseModel):
    source: str
    transactions: int
    transactions_flagged: int
    flagged_amount: float
    observed_fraud_rate: float
    claims: int
    claims_high_tier: int
    claims_elevated_tier: int
    avg_insurance_index: float


class HealthOut(BaseModel):
    status: Literal["ok", "degraded"]
    database: bool
    models: bool
    detail: str | None = None
