from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

TRANSACTION_MODEL_FILE = "transaction_fraud.joblib"
CLAIM_MODEL_FILE = "claim_risk.joblib"
METRICS_FILE = "metrics.json"
REFERENCE_POINTS = np.linspace(0.0, 1.0, 1001)


@dataclass
class ModelArtifact:
    name: str
    model: HistGradientBoostingClassifier
    feature_columns: list[str]
    threshold: float
    score_reference: np.ndarray
    importance: dict[str, float]
    metrics: dict[str, dict[str, float]]
    split: dict[str, Any]
    extra: dict[str, Any] = field(default_factory=dict)

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(features.loc[:, self.feature_columns])[:, 1]

    def to_percentile(self, scores: np.ndarray) -> np.ndarray:
        return score_percentile(scores, self.score_reference)

    def save(self, directory: Path, filename: str) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / filename
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: Path) -> ModelArtifact:
        if not path.exists():
            raise FileNotFoundError(f"Model artifact not found: {path}. Run `python -m src.train` first.")
        return joblib.load(path)


def make_classifier(random_state: int, max_iter: int = 300) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=max_iter,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        class_weight="balanced",
        categorical_features="from_dtype",
        early_stopping=False,
        random_state=random_state,
    )


def reference_quantiles(scores: np.ndarray) -> np.ndarray:
    return np.quantile(np.asarray(scores, dtype=float), REFERENCE_POINTS)


def score_percentile(scores: np.ndarray, reference: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    lower = np.searchsorted(reference, scores, side="left")
    upper = np.searchsorted(reference, scores, side="right")
    return np.clip((lower + upper) / (2.0 * len(reference)), 0.0, 1.0)


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.nanargmax(f1))])


def classification_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    predicted = (scores >= threshold).astype(int)
    has_both = len(np.unique(y_true)) > 1
    return {
        "rows": float(len(y_true)),
        "positives": float(y_true.sum()),
        "base_rate": float(y_true.mean()) if len(y_true) else 0.0,
        "pr_auc": float(average_precision_score(y_true, scores)) if has_both else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, scores)) if has_both else float("nan"),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "flagged_share": float(predicted.mean()) if len(predicted) else 0.0,
        "threshold": float(threshold),
    }


def pr_curve_points(y_true: np.ndarray, scores: np.ndarray, max_points: int = 200) -> pd.DataFrame:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    frame = pd.DataFrame({"precision": precision[:-1], "recall": recall[:-1], "threshold": thresholds})
    if len(frame) > max_points:
        idx = np.unique(np.linspace(0, len(frame) - 1, max_points).astype(int))
        frame = frame.iloc[idx]
    return frame.reset_index(drop=True)


def load_artifacts(models_dir: Path) -> tuple[ModelArtifact, ModelArtifact]:
    return (
        ModelArtifact.load(models_dir / TRANSACTION_MODEL_FILE),
        ModelArtifact.load(models_dir / CLAIM_MODEL_FILE),
    )


def missing_value_sensitivity(artifact: ModelArtifact, row: pd.DataFrame, top_n: int = 6) -> list[dict[str, float]]:
    baseline = float(artifact.predict_proba(row)[0])
    variants = []
    for col in artifact.feature_columns:
        variant = row.copy()
        if isinstance(variant[col].dtype, pd.CategoricalDtype):
            variant[col] = pd.Categorical([None] * len(variant), categories=variant[col].cat.categories)
        else:
            variant[col] = np.nan
        variants.append(variant)
    stacked = pd.concat(variants, ignore_index=True)
    shifted = artifact.predict_proba(stacked)
    effects = [
        {"feature": col, "effect": float(baseline - shifted[i])} for i, col in enumerate(artifact.feature_columns)
    ]
    effects.sort(key=lambda item: abs(item["effect"]), reverse=True)
    return effects[:top_n]
