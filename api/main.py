from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query

from api.schemas import (
    ClaimIn,
    Domain,
    FeatureEffect,
    HealthOut,
    IndexComponents,
    InsuranceIndex,
    Kpis,
    ModelScore,
    PredictRequest,
    PredictResponse,
    Tier,
    TransactionIn,
)
from src import db
from src.composite import composite_one, exposure_score
from src.config import Settings, get_settings
from src.features import ClaimSchema, amount_band, build_claim_features, build_transaction_features, to_snake_case
from src.modeling import ModelArtifact, load_artifacts, missing_value_sensitivity
from src.score import TRANSACTION_KPI_SQL

API_TITLE = "Risk & Insurance Scoring API"


@dataclass
class Engine:
    settings: Settings
    transaction_model: ModelArtifact
    claim_model: ModelArtifact

    @property
    def claim_schema(self) -> ClaimSchema:
        return ClaimSchema.from_dict(self.claim_model.extra["schema"])


@lru_cache(maxsize=1)
def _load_engine(db_path: str, models_dir: str) -> Engine:
    settings = get_settings()
    tx_model, claim_model = load_artifacts(settings.models_dir)
    return Engine(settings, tx_model, claim_model)


def get_engine() -> Engine:
    settings = get_settings()
    try:
        return _load_engine(str(settings.db_path), str(settings.models_dir))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def query(settings: Settings, sql: str, params: tuple[Any, ...] = ()) -> pd.DataFrame:
    try:
        with db.connect(settings.db_path, read_only=True) as conn:
            return db.read_frame(conn, sql, params)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return frame.replace({np.nan: None}).to_dict(orient="records")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    if os.environ.get("API_PRELOAD", "1") == "1":
        try:
            get_engine()
        except HTTPException:
            pass
    yield


app = FastAPI(
    title=API_TITLE,
    version="1.0.0",
    description="KPIs, high-risk cases, model metrics and real-time scoring backed by SQLite.",
    lifespan=lifespan,
)

EngineDep = Annotated[Engine, Depends(get_engine)]


@app.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    settings = get_settings()
    database = settings.db_path.exists()
    try:
        get_engine()
        models, detail = True, None
    except HTTPException as exc:
        models, detail = False, str(exc.detail)
    status = "ok" if database and models else "degraded"
    return HealthOut(status=status, database=database, models=models, detail=detail)


def transaction_totals(settings: Settings) -> pd.Series:
    try:
        return query(settings, "SELECT * FROM kpi_summary").iloc[0]
    except (pd.errors.DatabaseError, IndexError):
        return query(settings, TRANSACTION_KPI_SQL).iloc[0]


@app.get("/kpis", response_model=Kpis)
def kpis() -> Kpis:
    settings = get_settings()
    tx = transaction_totals(settings)
    claims = query(
        settings,
        """
        SELECT COUNT(*) AS claims,
               COALESCE(SUM(risk_tier = 'high'), 0) AS high,
               COALESCE(SUM(risk_tier = 'elevated'), 0) AS elevated,
               COALESCE(AVG(insurance_index), 0) AS avg_index
        FROM insurance_scores
        """,
    ).iloc[0]
    source = query(settings, "SELECT value FROM run_metadata WHERE key = 'source_origin'")
    return Kpis(
        source=str(source["value"].iloc[0]) if not source.empty else "unknown",
        transactions=int(tx["transactions"]),
        transactions_flagged=int(tx["flagged"]),
        flagged_amount=float(tx["flagged_amount"]),
        observed_fraud_rate=float(tx["fraud_rate"]),
        claims=int(claims["claims"]),
        claims_high_tier=int(claims["high"]),
        claims_elevated_tier=int(claims["elevated"]),
        avg_insurance_index=float(claims["avg_index"]),
    )


@app.get("/cases/high-risk")
def high_risk_cases(
    domain: Domain = "claims",
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    min_score: Annotated[float, Query(ge=0, le=1)] = 0.0,
    tier: Tier | None = None,
    tx_type: str | None = None,
    split: str | None = None,
) -> list[dict[str, Any]]:
    settings = get_settings()
    filters: list[str] = []
    params: list[Any] = []
    if domain == "transactions":
        filters.append("s.fraud_score >= ?")
        params.append(min_score)
        if tx_type:
            filters.append("t.type = ?")
            params.append(tx_type.upper())
        if split:
            filters.append("s.split = ?")
            params.append(split)
        sql = f"""
            SELECT t.tx_id, t.step, t.type, t.amount, t.old_balance_orig, t.new_balance_orig,
                   t.old_balance_dest, t.new_balance_dest, s.fraud_score, s.fraud_percentile,
                   s.is_flagged, s.amount_band, s.split, t.is_fraud AS actual_label
            FROM transaction_scores s JOIN transactions t ON t.tx_id = s.tx_id
            WHERE {" AND ".join(filters)}
            ORDER BY s.fraud_score DESC
            LIMIT ?
        """
    else:
        filters.append("insurance_index >= ?")
        params.append(min_score)
        if tier:
            filters.append("risk_tier = ?")
            params.append(tier)
        if split:
            filters.append("split = ?")
            params.append(split)
        sql = f"""
            SELECT claim_key, claim_ref, claim_amount, claim_score, claim_percentile, claim_flag,
                   exposure_score, amount_band, financial_prior, link_mode, insurance_index,
                   risk_tier, split, actual_label
            FROM insurance_scores
            WHERE {" AND ".join(filters)}
            ORDER BY insurance_index DESC
            LIMIT ?
        """
    params.append(limit)
    return records(query(settings, sql, tuple(params)))


@app.get("/models/metrics")
def model_metrics(engine: EngineDep) -> dict[str, Any]:
    frame = query(engine.settings, "SELECT model, split, metric, value FROM model_metrics")
    nested: dict[str, Any] = {}
    for row in frame.itertuples(index=False):
        value = None if pd.isna(row.value) else float(row.value)
        nested.setdefault(row.model, {}).setdefault(row.split, {})[row.metric] = value
    for artifact in (engine.transaction_model, engine.claim_model):
        nested.setdefault(artifact.name, {})["training"] = {
            "threshold": artifact.threshold,
            "split": artifact.split,
            "features": artifact.feature_columns,
        }
    return nested


@app.get("/models/importance")
def model_importance(model: str | None = None) -> list[dict[str, Any]]:
    settings = get_settings()
    if model:
        frame = query(settings, "SELECT * FROM model_importance WHERE model = ? ORDER BY rank", (model,))
    else:
        frame = query(settings, "SELECT * FROM model_importance ORDER BY model, rank")
    return records(frame)


@app.get("/models/pr-curve")
def pr_curve(model: str) -> list[dict[str, Any]]:
    frame = query(get_settings(), "SELECT * FROM model_pr_curve WHERE model = ? ORDER BY recall", (model,))
    if frame.empty:
        raise HTTPException(status_code=404, detail=f"No curve stored for model '{model}'")
    return records(frame)


@app.get("/models/claim-schema")
def claim_schema(engine: EngineDep) -> dict[str, Any]:
    schema = engine.claim_schema
    return {
        "target": schema.target,
        "amount_column": schema.amount,
        "premium_column": schema.premium,
        "date_column": schema.date,
        "numeric": schema.numeric,
        "categorical": schema.categorical,
        "dropped": schema.dropped,
        "defaults": engine.claim_model.extra.get("defaults", {}),
        "importance": engine.claim_model.importance,
    }


@app.get("/segments")
def segments() -> list[dict[str, Any]]:
    return records(query(get_settings(), "SELECT * FROM segment_financial_prior"))


@app.get("/data-quality")
def data_quality() -> list[dict[str, Any]]:
    return records(query(get_settings(), "SELECT * FROM data_quality"))


def transaction_frame(payload: TransactionIn) -> pd.DataFrame:
    row = payload.model_dump()
    row["name_dest"] = "M0" if row.pop("dest_is_merchant") else "C0"
    return pd.DataFrame([row])


def claim_frame(payload: ClaimIn, schema: ClaimSchema) -> tuple[pd.DataFrame, list[str]]:
    row: dict[str, Any] = {to_snake_case(k): v for k, v in payload.attributes.items()}
    known = set(schema.numeric) | set(schema.categorical)
    ignored = sorted(k for k in row if k not in known)
    if schema.amount and payload.claim_amount is not None:
        row[schema.amount] = payload.claim_amount
    if schema.premium and payload.annual_premium is not None:
        row[schema.premium] = payload.annual_premium
    if schema.date and payload.incident_date is not None:
        row[schema.date] = payload.incident_date.isoformat()
    for col in schema.categorical:
        if row.get(col) is not None:
            row[col] = str(row[col])
    return pd.DataFrame([row]), ignored


def score_payload(artifact: ModelArtifact, features: pd.DataFrame) -> ModelScore:
    score = float(artifact.predict_proba(features)[0])
    return ModelScore(
        score=score,
        percentile=float(artifact.to_percentile(np.array([score]))[0]),
        flagged=score >= artifact.threshold,
        threshold=artifact.threshold,
        sensitivity=[FeatureEffect(**e) for e in missing_value_sensitivity(artifact, features)],
    )


def segment_prior(settings: Settings, claim_amount: float) -> float | None:
    band = amount_band(np.array([claim_amount])).iloc[0]
    frame = query(settings, "SELECT financial_prior FROM segment_financial_prior WHERE amount_band = ?", (band,))
    return None if frame.empty else float(frame["financial_prior"].iloc[0])


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest, engine: EngineDep) -> PredictResponse:
    notes: list[str] = []
    tx_score: ModelScore | None = None
    claim_score: ModelScore | None = None
    index: InsuranceIndex | None = None

    if request.transaction is not None:
        tx_features = build_transaction_features(transaction_frame(request.transaction))
        tx_score = score_payload(engine.transaction_model, tx_features)

    if request.claim is not None:
        schema = engine.claim_schema
        frame, ignored = claim_frame(request.claim, schema)
        if ignored:
            notes.append(f"Ignored attributes not used by the claim model: {', '.join(ignored)}")
        claim_features = build_claim_features(frame, schema)
        claim_score = score_payload(engine.claim_model, claim_features)

        ratio = claim_features["claim_to_premium"].iloc[0] if "claim_to_premium" in claim_features else None
        exposure = float(
            exposure_score(
                request.claim.claim_amount,
                None if ratio is None or pd.isna(ratio) else float(ratio),
                engine.claim_model.extra.get("claim_amount_reference"),
                engine.claim_model.extra.get("claim_to_premium_reference"),
            )[0]
        )
        if request.same_entity and tx_score is not None:
            financial, mode = tx_score.percentile, "entity"
            notes.append("Financial signal: this customer's own transaction (entity-level link).")
        elif request.claim.claim_amount is not None:
            financial, mode = segment_prior(engine.settings, request.claim.claim_amount), "segment"
            notes.append(
                "Financial signal: average fraud percentile of transactions in the same amount band "
                "(segment prior, not a statement about this customer)."
            )
        else:
            financial, mode = None, "none"
            notes.append("No financial signal: weights were re-normalised over claim and exposure.")

        settings = engine.settings
        result = composite_one(
            claim_score.percentile,
            exposure,
            financial,
            mode,
            settings.weights,
            settings.elevated_tier,
            settings.high_tier,
        )
        w = settings.weights
        index = InsuranceIndex(
            index=result.index,
            tier=result.tier,
            link_mode=result.link_mode,
            exposure_score=exposure,
            financial_signal=financial,
            components=IndexComponents(
                claim=result.claim_component,
                exposure=result.exposure_component,
                financial=result.financial_component,
            ),
            weights=IndexComponents(claim=w.claim, exposure=w.exposure, financial=w.financial),
        )
    elif tx_score is not None:
        notes.append("No claim supplied: the insurance index needs a claim and was not computed.")

    return PredictResponse(transaction_fraud=tx_score, claim_risk=claim_score, insurance_index=index, notes=notes)
