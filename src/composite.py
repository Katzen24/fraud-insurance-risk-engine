from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from src.config import CompositeWeights
from src.modeling import score_percentile

LinkMode = Literal["entity", "segment", "none"]
Tier = Literal["low", "elevated", "high"]


@dataclass(frozen=True)
class CompositeResult:
    index: float
    tier: Tier
    claim_component: float
    exposure_component: float
    financial_component: float
    link_mode: LinkMode


def exposure_score(
    claim_amount: np.ndarray | float | None,
    claim_to_premium: np.ndarray | float | None,
    amount_reference: np.ndarray | None,
    ratio_reference: np.ndarray | None,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    if claim_amount is not None and amount_reference is not None:
        parts.append(_percentile_or_nan(claim_amount, amount_reference))
    if claim_to_premium is not None and ratio_reference is not None:
        parts.append(_percentile_or_nan(claim_to_premium, ratio_reference))
    if not parts:
        size = np.atleast_1d(claim_amount if claim_amount is not None else 0.0).shape
        return np.full(size, 0.5)
    stacked = np.vstack(parts)
    counts = np.sum(~np.isnan(stacked), axis=0)
    totals = np.nansum(stacked, axis=0)
    return np.where(counts > 0, totals / np.maximum(counts, 1), 0.5)


def _percentile_or_nan(values: np.ndarray | float, reference: np.ndarray) -> np.ndarray:
    array = np.atleast_1d(np.asarray(values, dtype=float))
    out = np.full(array.shape, np.nan)
    valid = ~np.isnan(array)
    out[valid] = score_percentile(array[valid], reference)
    return out


def assign_tier(index: np.ndarray | float, elevated: float, high: float) -> np.ndarray:
    values = np.atleast_1d(np.asarray(index, dtype=float))
    return np.where(values >= high, "high", np.where(values >= elevated, "elevated", "low"))


def combine(
    claim_percentile: np.ndarray | float,
    exposure: np.ndarray | float,
    financial: np.ndarray | float | None,
    weights: CompositeWeights,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    claim = np.atleast_1d(np.asarray(claim_percentile, dtype=float))
    expo = np.atleast_1d(np.asarray(exposure, dtype=float))
    if financial is None:
        fin = np.full(claim.shape, np.nan)
    else:
        fin = np.atleast_1d(np.asarray(financial, dtype=float))
    w = weights.normalized()
    missing_fin = np.isnan(fin)
    fin_weight = np.where(missing_fin, 0.0, w.financial)
    scale = w.claim + w.exposure + fin_weight
    claim_part = w.claim * claim / scale
    expo_part = w.exposure * expo / scale
    fin_part = np.where(missing_fin, 0.0, fin_weight * np.nan_to_num(fin) / scale)
    index = claim_part + expo_part + fin_part
    return index, claim_part, expo_part, fin_part


def composite_one(
    claim_percentile: float,
    exposure: float,
    financial: float | None,
    link_mode: LinkMode,
    weights: CompositeWeights,
    elevated: float,
    high: float,
) -> CompositeResult:
    index, claim_part, expo_part, fin_part = combine(claim_percentile, exposure, financial, weights)
    return CompositeResult(
        index=float(index[0]),
        tier=str(assign_tier(index, elevated, high)[0]),
        claim_component=float(claim_part[0]),
        exposure_component=float(expo_part[0]),
        financial_component=float(fin_part[0]),
        link_mode=link_mode if financial is not None else "none",
    )
