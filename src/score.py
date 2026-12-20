from __future__ import annotations

import argparse
import logging
import time

import numpy as np
import pandas as pd

from src import db
from src.composite import assign_tier, combine, exposure_score
from src.config import Settings, get_settings
from src.features import (
    AMOUNT_BAND_LABELS,
    ClaimSchema,
    amount_band,
    build_claim_features,
    build_transaction_features,
    claim_labels,
)
from src.modeling import ModelArtifact, classification_metrics, load_artifacts

log = logging.getLogger(__name__)

SCORE_CHUNK = 250_000


def split_label(step: pd.Series, split: dict) -> pd.Series:
    if split.get("strategy") != "temporal":
        return pd.Series("unknown", index=step.index)
    train_until, valid_until = float(split["train_until"]), float(split["valid_until"])
    return pd.Series(
        np.where(step <= train_until, "train", np.where(step <= valid_until, "valid", "test")), index=step.index
    )


def score_transactions(conn, artifact: ModelArtifact) -> pd.DataFrame:
    conn.execute("DROP TABLE IF EXISTS transaction_scores")
    segments: list[pd.DataFrame] = []
    query = "SELECT * FROM transactions ORDER BY tx_id"
    for chunk in pd.read_sql_query(query, conn, chunksize=SCORE_CHUNK):
        features = build_transaction_features(chunk)
        scores = artifact.predict_proba(features)
        percentiles = artifact.to_percentile(scores)
        scored = pd.DataFrame(
            {
                "tx_id": chunk["tx_id"].to_numpy(),
                "fraud_score": scores,
                "fraud_percentile": percentiles,
                "is_flagged": (scores >= artifact.threshold).astype(int),
                "amount_band": amount_band(chunk["amount"].to_numpy()).to_numpy(),
                "split": split_label(chunk["step"], artifact.split).to_numpy(),
            }
        )
        db.append_table(conn, "transaction_scores", scored)
        segments.append(
            scored.assign(is_fraud=chunk["is_fraud"].to_numpy())
            .groupby("amount_band")
            .agg(
                transactions=("tx_id", "size"),
                pct_sum=("fraud_percentile", "sum"),
                flagged=("is_flagged", "sum"),
                frauds=("is_fraud", "sum"),
            )
        )
    db.create_index(conn, "transaction_scores", ["tx_id"])
    db.create_index(conn, "transaction_scores", ["fraud_score"])
    totals = pd.concat(segments).groupby(level=0).sum()
    prior = pd.DataFrame(
        {
            "amount_band": totals.index,
            "transactions": totals["transactions"].astype(int).to_numpy(),
            "financial_prior": (totals["pct_sum"] / totals["transactions"]).to_numpy(),
            "flag_rate": (totals["flagged"] / totals["transactions"]).to_numpy(),
            "observed_fraud_rate": (totals["frauds"] / totals["transactions"]).to_numpy(),
        }
    )
    order = {label: i for i, label in enumerate(AMOUNT_BAND_LABELS)}
    prior = prior.sort_values("amount_band", key=lambda s: s.map(order)).reset_index(drop=True)
    db.replace_table(conn, "segment_financial_prior", prior)
    return prior


def score_claims(conn, artifact: ModelArtifact, prior: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    frame = db.read_frame(conn, "SELECT * FROM claims ORDER BY claim_key")
    schema = ClaimSchema.from_dict(artifact.extra["schema"])
    features = build_claim_features(frame, schema)
    scores = artifact.predict_proba(features)
    percentiles = artifact.to_percentile(scores)

    amount = pd.to_numeric(frame[schema.amount], errors="coerce") if schema.amount else None
    ratio = features["claim_to_premium"] if "claim_to_premium" in features.columns else None
    exposure = exposure_score(
        None if amount is None else amount.to_numpy(),
        None if ratio is None else ratio.to_numpy(),
        artifact.extra.get("claim_amount_reference"),
        artifact.extra.get("claim_to_premium_reference"),
    )
    if amount is not None:
        bands = amount_band(amount.fillna(0).to_numpy())
        lookup = prior.set_index("amount_band")["financial_prior"]
        financial = bands.map(lookup).astype(float).to_numpy()
        link_mode = np.where(np.isnan(financial), "none", "segment")
    else:
        bands = pd.Series(pd.NA, index=frame.index, dtype="string")
        financial = np.full(len(frame), np.nan)
        link_mode = np.full(len(frame), "none")

    index, claim_part, expo_part, fin_part = combine(percentiles, exposure, financial, settings.weights)
    splits = (
        db.read_frame(conn, "SELECT claim_key, split FROM claim_split")
        if db.table_exists(conn, "claim_split")
        else None
    )
    labels = claim_labels(frame, schema).astype("Float64")

    result = pd.DataFrame(
        {
            "claim_key": frame["claim_key"],
            "claim_ref": _claim_reference(frame),
            "claim_amount": None if amount is None else amount,
            "claim_score": scores,
            "claim_percentile": percentiles,
            "claim_flag": (scores >= artifact.threshold).astype(int),
            "exposure_score": exposure,
            "amount_band": bands.to_numpy(),
            "financial_prior": financial,
            "link_mode": link_mode,
            "claim_component": claim_part,
            "exposure_component": expo_part,
            "financial_component": fin_part,
            "insurance_index": index,
            "risk_tier": assign_tier(index, settings.elevated_tier, settings.high_tier),
            "actual_label": labels,
        }
    )
    if splits is not None:
        result = result.merge(splits, on="claim_key", how="left")
    else:
        result["split"] = "unknown"
    db.replace_table(conn, "insurance_scores", result)
    db.create_index(conn, "insurance_scores", ["insurance_index"])
    return result


def _claim_reference(frame: pd.DataFrame) -> pd.Series:
    for col in ("claim_id", "claim_number", "policy_number", "policy_id", "id"):
        if col in frame.columns:
            return frame[col].astype("string")
    return frame["claim_key"].astype("string")


def index_metrics(scored: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    test = scored[(scored["split"] == "test") & scored["actual_label"].notna()]
    if test.empty or test["actual_label"].nunique() < 2:
        return pd.DataFrame(columns=["model", "split", "metric", "value"])
    rows = []
    for name, column, threshold in (
        ("insurance_index", "insurance_index", settings.high_tier),
        ("claim_only_percentile", "claim_percentile", settings.high_tier),
    ):
        values = classification_metrics(test["actual_label"].astype(int).to_numpy(), test[column].to_numpy(), threshold)
        rows += [{"model": name, "split": "test", "metric": k, "value": v} for k, v in values.items()]
    return pd.DataFrame(rows)


TRANSACTION_KPI_SQL = """
    SELECT COUNT(*) AS transactions,
           COALESCE(SUM(s.is_flagged), 0) AS flagged,
           COALESCE(SUM(CASE WHEN s.is_flagged = 1 THEN t.amount END), 0) AS flagged_amount,
           COALESCE(AVG(t.is_fraud), 0) AS fraud_rate
    FROM transaction_scores s JOIN transactions t ON t.tx_id = s.tx_id
"""


def write_kpi_summary(conn) -> pd.DataFrame:
    db.create_index(conn, "transactions", ["tx_id"])
    summary = db.read_frame(conn, TRANSACTION_KPI_SQL)
    db.replace_table(conn, "kpi_summary", summary)
    return summary


def run(settings: Settings | None = None) -> dict[str, int]:
    settings = settings or get_settings()
    started = time.perf_counter()
    tx_artifact, claim_artifact = load_artifacts(settings.models_dir)
    with db.connect(settings.db_path) as conn:
        prior = score_transactions(conn, tx_artifact)
        scored = score_claims(conn, claim_artifact, prior, settings)
        extra = index_metrics(scored, settings)
        if not extra.empty and db.table_exists(conn, "model_metrics"):
            conn.execute("DELETE FROM model_metrics WHERE model IN ('insurance_index', 'claim_only_percentile')")
            db.append_table(conn, "model_metrics", extra)
        n_tx = int(write_kpi_summary(conn)["transactions"].iloc[0])
    log.info(
        "scoring done in %.1fs: %s transactions, %s claims",
        time.perf_counter() - started,
        f"{n_tx:,}",
        f"{len(scored):,}",
    )
    return {"transactions": int(n_tx), "claims": len(scored)}


def main() -> None:
    argparse.ArgumentParser(description="Score transactions and claims, then build the insurance index").parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()


if __name__ == "__main__":
    main()
