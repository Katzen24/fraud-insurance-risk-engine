from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from src import db
from src.config import Settings, get_settings
from src.features import (
    ClaimSchema,
    build_claim_features,
    build_transaction_features,
    claim_labels,
    infer_claim_schema,
)
from src.modeling import (
    CLAIM_MODEL_FILE,
    METRICS_FILE,
    TRANSACTION_MODEL_FILE,
    ModelArtifact,
    best_f1_threshold,
    classification_metrics,
    make_classifier,
    pr_curve_points,
    reference_quantiles,
)

log = logging.getLogger(__name__)

TRANSACTION_COLUMNS = (
    "tx_id, step, type, amount, old_balance_orig, new_balance_orig, "
    "old_balance_dest, new_balance_dest, name_dest, is_fraud"
)


@dataclass
class Splits:
    train: pd.Index
    valid: pd.Index
    test: pd.Index
    description: dict[str, Any]


def _boundary(value: Any) -> str | float:
    return value.isoformat() if hasattr(value, "isoformat") else float(value)


def temporal_split(order_key: pd.Series, valid_share: float = 0.15, test_share: float = 0.15) -> Splits:
    train_cut = order_key.quantile(1 - valid_share - test_share)
    valid_cut = order_key.quantile(1 - test_share)
    train = order_key.index[order_key <= train_cut]
    valid = order_key.index[(order_key > train_cut) & (order_key <= valid_cut)]
    test = order_key.index[order_key > valid_cut]
    if min(len(train), len(valid), len(test)) == 0:
        raise ValueError("Temporal split produced an empty partition; the time column has too few distinct values")
    return Splits(
        train,
        valid,
        test,
        {"strategy": "temporal", "train_until": _boundary(train_cut), "valid_until": _boundary(valid_cut)},
    )


def stratified_split(labels: pd.Series, random_state: int) -> Splits:
    train, rest = train_test_split(labels.index, test_size=0.30, stratify=labels, random_state=random_state)
    valid, test = train_test_split(rest, test_size=0.50, stratify=labels.loc[rest], random_state=random_state)
    return Splits(pd.Index(train), pd.Index(valid), pd.Index(test), {"strategy": "stratified", "seed": random_state})


def downsample_negatives(labels: pd.Series, max_rows: int, random_state: int) -> pd.Index:
    if len(labels) <= max_rows:
        return labels.index
    positives = labels.index[labels == 1]
    negatives = labels.index[labels == 0]
    keep = max(max_rows - len(positives), len(positives))
    rng = np.random.default_rng(random_state)
    sampled = rng.choice(negatives.to_numpy(), size=min(keep, len(negatives)), replace=False)
    return pd.Index(np.sort(np.concatenate([positives.to_numpy(), sampled])))


def compute_importance(
    artifact_model, features: pd.DataFrame, labels: pd.Series, random_state: int, max_rows: int = 40_000
) -> dict[str, float]:
    if len(features) > max_rows:
        features, _, labels, _ = train_test_split(
            features, labels, train_size=max_rows, stratify=labels, random_state=random_state
        )
    result = permutation_importance(
        artifact_model,
        features,
        labels,
        scoring="average_precision",
        n_repeats=3,
        random_state=random_state,
        n_jobs=1,
    )
    ranked = sorted(zip(features.columns, result.importances_mean), key=lambda kv: kv[1], reverse=True)
    return {name: float(value) for name, value in ranked}


def fit_and_evaluate(
    name: str,
    features: pd.DataFrame,
    labels: pd.Series,
    splits: Splits,
    settings: Settings,
    train_index: pd.Index | None = None,
) -> tuple[ModelArtifact, pd.DataFrame]:
    train_index = splits.train if train_index is None else train_index
    model = make_classifier(settings.random_state)
    model.fit(features.loc[train_index], labels.loc[train_index])

    valid_scores = model.predict_proba(features.loc[splits.valid])[:, 1]
    test_scores = model.predict_proba(features.loc[splits.test])[:, 1]
    threshold = best_f1_threshold(labels.loc[splits.valid].to_numpy(), valid_scores)
    metrics = {
        "valid": classification_metrics(labels.loc[splits.valid].to_numpy(), valid_scores, threshold),
        "test": classification_metrics(labels.loc[splits.test].to_numpy(), test_scores, threshold),
    }
    importance = compute_importance(model, features.loc[splits.valid], labels.loc[splits.valid], settings.random_state)
    curve = pr_curve_points(labels.loc[splits.test].to_numpy(), test_scores)
    curve.insert(0, "model", name)
    split_info = {
        **splits.description,
        "train_rows": len(train_index),
        "valid_rows": len(splits.valid),
        "test_rows": len(splits.test),
    }
    artifact = ModelArtifact(
        name=name,
        model=model,
        feature_columns=list(features.columns),
        threshold=threshold,
        score_reference=reference_quantiles(valid_scores),
        importance=importance,
        metrics=metrics,
        split=split_info,
    )
    log.info(
        "%s: test PR-AUC %.3f | precision %.3f | recall %.3f | F1 %.3f @ threshold %.3f",
        name,
        metrics["test"]["pr_auc"],
        metrics["test"]["precision"],
        metrics["test"]["recall"],
        metrics["test"]["f1"],
        threshold,
    )
    return artifact, curve


def rule_baseline(frame: pd.DataFrame, labels: pd.Series, test_index: pd.Index) -> dict[str, float] | None:
    if "is_flagged_fraud" not in frame.columns:
        return None
    flags = frame.loc[test_index, "is_flagged_fraud"].astype(float).to_numpy()
    return classification_metrics(labels.loc[test_index].to_numpy(), flags, 0.5)


def train_transaction_model(conn, settings: Settings) -> tuple[ModelArtifact, pd.DataFrame]:
    has_flag = "is_flagged_fraud" in {r[1] for r in conn.execute("PRAGMA table_info(transactions)")}
    columns = TRANSACTION_COLUMNS + (", is_flagged_fraud" if has_flag else "")
    frame = db.read_frame(conn, f"SELECT {columns} FROM transactions")
    if frame.empty:
        raise ValueError("transactions table is empty")
    labels = frame["is_fraud"].astype(int)
    features = build_transaction_features(frame)
    splits = temporal_split(frame["step"])
    train_index = downsample_negatives(labels.loc[splits.train], settings.max_train_rows, settings.random_state)
    artifact, curve = fit_and_evaluate("transaction_fraud", features, labels, splits, settings, train_index)
    baseline = rule_baseline(frame, labels, splits.test)
    if baseline:
        artifact.metrics["test_rule_baseline"] = baseline
    artifact.extra["amount_reference"] = reference_quantiles(frame.loc[splits.train, "amount"].to_numpy())
    return artifact, curve


def choose_claim_splits(frame: pd.DataFrame, labels: pd.Series, schema: ClaimSchema, settings: Settings) -> Splits:
    if schema.date:
        dates = pd.to_datetime(frame[schema.date], errors="coerce")
        if dates.notna().mean() >= 0.9 and dates.nunique() >= 20:
            dates = dates.fillna(dates.min())
            return temporal_split(dates)
    return stratified_split(labels, settings.random_state)


def feature_defaults(frame: pd.DataFrame, schema: ClaimSchema) -> dict[str, Any]:
    defaults: dict[str, Any] = {}
    for col in schema.numeric:
        median = pd.to_numeric(frame[col], errors="coerce").median()
        defaults[col] = None if pd.isna(median) else float(median)
    for col, levels in schema.categorical.items():
        mode = frame[col].dropna().astype(str).mode()
        defaults[col] = str(mode.iloc[0]) if not mode.empty and str(mode.iloc[0]) in levels else levels[0]
    return defaults


def train_claim_model(conn, settings: Settings) -> tuple[ModelArtifact, pd.DataFrame]:
    frame = db.read_frame(conn, "SELECT * FROM claims")
    if frame.empty:
        raise ValueError("claims table is empty")
    schema = infer_claim_schema(frame.drop(columns=["claim_key"]))
    labels = claim_labels(frame, schema)
    keep = labels.notna()
    frame, labels = frame.loc[keep].reset_index(drop=True), labels.loc[keep].astype(int).reset_index(drop=True)
    features = build_claim_features(frame, schema)
    splits = choose_claim_splits(frame, labels, schema, settings)
    artifact, curve = fit_and_evaluate("claim_risk", features, labels, splits, settings)
    assignment = pd.Series("train", index=frame.index)
    assignment.loc[splits.valid] = "valid"
    assignment.loc[splits.test] = "test"
    db.replace_table(conn, "claim_split", pd.DataFrame({"claim_key": frame["claim_key"], "split": assignment}))
    train_rows = frame.loc[splits.train]
    artifact.extra["schema"] = schema.to_dict()
    artifact.extra["defaults"] = feature_defaults(train_rows, schema)
    if schema.amount:
        amounts = pd.to_numeric(train_rows[schema.amount], errors="coerce").dropna().to_numpy()
        artifact.extra["claim_amount_reference"] = reference_quantiles(amounts)
    if "claim_to_premium" in features.columns:
        ratio = features.loc[splits.train, "claim_to_premium"].dropna().to_numpy()
        if len(ratio):
            artifact.extra["claim_to_premium_reference"] = reference_quantiles(ratio)
    return artifact, curve


def metrics_frame(artifacts: list[ModelArtifact]) -> pd.DataFrame:
    rows = []
    for artifact in artifacts:
        for split, values in artifact.metrics.items():
            rows += [{"model": artifact.name, "split": split, "metric": k, "value": v} for k, v in values.items()]
    return pd.DataFrame(rows)


def importance_frame(artifacts: list[ModelArtifact]) -> pd.DataFrame:
    rows = [
        {"model": a.name, "feature": feature, "importance": value, "rank": rank}
        for a in artifacts
        for rank, (feature, value) in enumerate(a.importance.items(), start=1)
    ]
    return pd.DataFrame(rows)


def run(settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or get_settings()
    started = time.perf_counter()
    with db.connect(settings.db_path) as conn:
        tx_artifact, tx_curve = train_transaction_model(conn, settings)
        claim_artifact, claim_curve = train_claim_model(conn, settings)
        artifacts = [tx_artifact, claim_artifact]
        db.replace_table(conn, "model_metrics", metrics_frame(artifacts))
        db.replace_table(conn, "model_importance", importance_frame(artifacts))
        db.replace_table(conn, "model_pr_curve", pd.concat([tx_curve, claim_curve], ignore_index=True))

    tx_artifact.save(settings.models_dir, TRANSACTION_MODEL_FILE)
    claim_artifact.save(settings.models_dir, CLAIM_MODEL_FILE)
    summary = {
        a.name: {"threshold": a.threshold, "split": a.split, "metrics": a.metrics, "features": a.feature_columns}
        for a in artifacts
    }
    summary["claim_risk"]["schema"] = claim_artifact.extra["schema"]
    summary["trained_seconds"] = round(time.perf_counter() - started, 1)
    (settings.models_dir / METRICS_FILE).write_text(json.dumps(summary, indent=2, default=str))
    log.info("training done in %.1fs", summary["trained_seconds"])
    return summary


def main() -> None:
    argparse.ArgumentParser(description="Train the transaction fraud and claim risk models").parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()


if __name__ == "__main__":
    main()
