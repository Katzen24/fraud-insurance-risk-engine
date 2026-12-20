from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

TRANSACTION_TYPES: tuple[str, ...] = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")

TRANSACTION_ALIASES: dict[str, str] = {
    "oldbalance_org": "old_balance_orig",
    "oldbalance_orig": "old_balance_orig",
    "newbalance_orig": "new_balance_orig",
    "newbalance_org": "new_balance_orig",
    "oldbalance_dest": "old_balance_dest",
    "newbalance_dest": "new_balance_dest",
    "name_orig": "name_orig",
    "name_dest": "name_dest",
    "is_fraud": "is_fraud",
    "is_flagged_fraud": "is_flagged_fraud",
}

TRANSACTION_REQUIRED: tuple[str, ...] = (
    "step",
    "type",
    "amount",
    "old_balance_orig",
    "new_balance_orig",
    "old_balance_dest",
    "new_balance_dest",
)

TRANSACTION_FEATURES: tuple[str, ...] = (
    "type",
    "amount",
    "log_amount",
    "hour_of_day",
    "day_of_week",
    "old_balance_orig",
    "new_balance_orig",
    "old_balance_dest",
    "new_balance_dest",
    "orig_balance_error",
    "dest_balance_error",
    "amount_to_orig_balance",
    "orig_emptied",
    "dest_balances_zero",
    "dest_is_merchant",
)

CLAIM_TARGET_CANDIDATES: tuple[str, ...] = (
    "fraud_reported",
    "is_fraud",
    "fraud",
    "fraud_flag",
    "fraudulent",
    "fraud_label",
    "is_fraudulent",
    "claim_fraud",
    "label",
    "target",
)
CLAIM_AMOUNT_CANDIDATES: tuple[str, ...] = (
    "total_claim_amount",
    "claim_amount",
    "claim_amt",
    "claimed_amount",
    "total_claim",
    "amount_claimed",
    "amount",
)
CLAIM_PREMIUM_CANDIDATES: tuple[str, ...] = (
    "policy_annual_premium",
    "annual_premium",
    "premium_amount",
    "premium",
)
CLAIM_DATE_CANDIDATES: tuple[str, ...] = (
    "incident_date",
    "claim_date",
    "date_of_incident",
    "accident_date",
    "loss_date",
    "date",
)
CLAIM_LEAKY_TOKENS: tuple[str, ...] = (
    "fraud",
    "investigat",
    "claim_status",
    "decision",
    "approved",
    "rejected",
    "settle",
    "payout",
    "outcome",
    "flagged",
    "suspicious",
)
POSITIVE_LABELS = {"y", "yes", "true", "1", "fraud", "fraudulent", "t"}
NEGATIVE_LABELS = {"n", "no", "false", "0", "legit", "genuine", "not_fraud", "f"}
MISSING_TOKENS = {"?", "", "na", "n/a", "none", "null", "nan", "unknown"}
MAX_CATEGORY_LEVELS = 40


def to_snake_case(name: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z]+", "_", name.strip())
    cleaned = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", cleaned)
    return re.sub(r"_+", "_", cleaned).strip("_").lower()


def normalize_columns(frame: pd.DataFrame, aliases: dict[str, str] | None = None) -> pd.DataFrame:
    renamed = {col: to_snake_case(str(col)) for col in frame.columns}
    out = frame.rename(columns=renamed)
    if aliases:
        out = out.rename(columns={k: v for k, v in aliases.items() if k in out.columns})
    return out


def parse_binary_label(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce")
        unknown = ~values.isin([0, 1]) & values.notna()
        if unknown.any():
            raise ValueError(f"Label column has non-binary numeric values: {sorted(values[unknown].unique())[:5]}")
        return values.astype("Int64")
    text = series.astype("string").str.strip().str.lower()
    mapped = pd.Series(pd.NA, index=series.index, dtype="Int64")
    mapped[text.isin(POSITIVE_LABELS)] = 1
    mapped[text.isin(NEGATIVE_LABELS)] = 0
    unknown = mapped.isna() & text.notna()
    if unknown.any():
        raise ValueError(f"Unrecognised label values: {sorted(text[unknown].unique())[:5]}")
    return mapped


@dataclass
class ValidationReport:
    dataset: str
    rows_in: int
    rows_out: int
    issues: dict[str, int] = field(default_factory=dict)

    def as_records(self) -> list[dict[str, Any]]:
        base = {"dataset": self.dataset}
        records = [
            {**base, "check_name": "rows_in", "value": self.rows_in},
            {**base, "check_name": "rows_out", "value": self.rows_out},
        ]
        records += [{**base, "check_name": k, "value": v} for k, v in self.issues.items()]
        return records


def validate_transactions(frame: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
    missing = [c for c in TRANSACTION_REQUIRED if c not in frame.columns]
    if missing:
        raise ValueError(f"Transactions file is missing columns: {missing}")
    report = ValidationReport("transactions", rows_in=len(frame), rows_out=len(frame))
    out = frame.copy()
    numeric = ["step", "amount", "old_balance_orig", "new_balance_orig", "old_balance_dest", "new_balance_dest"]
    for col in numeric:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["type"] = out["type"].astype("string").str.strip().str.upper()

    checks = {
        "null_numeric": out[numeric].isna().any(axis=1),
        "negative_amount": out["amount"] < 0,
        "negative_balance": (out[numeric[2:]] < 0).any(axis=1),
        "unknown_type": ~out["type"].isin(TRANSACTION_TYPES),
    }
    bad = pd.Series(False, index=out.index)
    for name, mask in checks.items():
        report.issues[name] = int(mask.sum())
        bad |= mask.fillna(True)
    if "is_fraud" in out.columns:
        out["is_fraud"] = parse_binary_label(out["is_fraud"])
        label_missing = out["is_fraud"].isna()
        report.issues["missing_label"] = int(label_missing.sum())
        bad |= label_missing
    report.issues["duplicate_rows"] = int(out.duplicated().sum())
    out = out.loc[~bad].drop_duplicates().reset_index(drop=True)
    out["step"] = out["step"].astype(int)
    if "is_fraud" in out.columns:
        out["is_fraud"] = out["is_fraud"].astype(int)
    report.rows_out = len(out)
    return out, report


def build_transaction_features(frame: pd.DataFrame) -> pd.DataFrame:
    amount = frame["amount"].astype(float)
    old_orig = frame["old_balance_orig"].astype(float)
    new_orig = frame["new_balance_orig"].astype(float)
    old_dest = frame["old_balance_dest"].astype(float)
    new_dest = frame["new_balance_dest"].astype(float)
    tx_type = frame["type"].astype("string").str.upper()
    inflow = tx_type.eq("CASH_IN")
    expected_orig = np.where(inflow, old_orig + amount, old_orig - amount)
    expected_dest = np.where(inflow, old_dest - amount, old_dest + amount)
    if "name_dest" in frame.columns:
        dest_is_merchant = frame["name_dest"].astype("string").str.startswith("M").fillna(False)
    else:
        dest_is_merchant = tx_type.eq("PAYMENT")
    step = frame["step"].astype(int)

    features = pd.DataFrame(
        {
            "type": pd.Categorical(tx_type, categories=list(TRANSACTION_TYPES)),
            "amount": amount,
            "log_amount": np.log1p(amount),
            "hour_of_day": step % 24,
            "day_of_week": (step // 24) % 7,
            "old_balance_orig": old_orig,
            "new_balance_orig": new_orig,
            "old_balance_dest": old_dest,
            "new_balance_dest": new_dest,
            "orig_balance_error": expected_orig - new_orig,
            "dest_balance_error": expected_dest - new_dest,
            "amount_to_orig_balance": amount / (old_orig + 1.0),
            "orig_emptied": ((old_orig > 0) & (new_orig == 0)).astype(int),
            "dest_balances_zero": ((old_dest == 0) & (new_dest == 0)).astype(int),
            "dest_is_merchant": dest_is_merchant.astype(int),
        },
        index=frame.index,
    )
    return features.loc[:, list(TRANSACTION_FEATURES)]


@dataclass
class ClaimSchema:
    target: str
    amount: str | None
    premium: str | None
    date: str | None
    numeric: list[str]
    categorical: dict[str, list[str]]
    dropped: dict[str, str]

    @property
    def feature_columns(self) -> list[str]:
        derived = ["claim_to_premium", "incident_month", "incident_dayofweek"]
        return self.numeric + list(self.categorical) + [c for c in derived if self._has_derived(c)]

    def _has_derived(self, name: str) -> bool:
        if name == "claim_to_premium":
            return self.amount is not None and self.premium is not None
        return self.date is not None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ClaimSchema:
        return cls(**payload)


def _first_present(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lowered = set(columns)
    return next((c for c in candidates if c in lowered), None)


def clean_claims(frame: pd.DataFrame) -> pd.DataFrame:
    out = normalize_columns(frame)
    out = out.loc[:, ~out.columns.duplicated()]
    for col in out.columns:
        if out[col].dtype == object or pd.api.types.is_string_dtype(out[col]):
            text = out[col].astype("string").str.strip()
            out[col] = text.mask(text.str.lower().isin(MISSING_TOKENS))
    return out


def infer_claim_schema(frame: pd.DataFrame, target: str | None = None) -> ClaimSchema:
    columns = list(frame.columns)
    target = target or _first_present(columns, CLAIM_TARGET_CANDIDATES)
    if target is None or target not in frame.columns:
        raise ValueError(f"No fraud/risk label found. Looked for: {CLAIM_TARGET_CANDIDATES}")
    amount = _first_present([c for c in columns if c != target], CLAIM_AMOUNT_CANDIDATES)
    premium = _first_present(columns, CLAIM_PREMIUM_CANDIDATES)
    date = _first_present(columns, CLAIM_DATE_CANDIDATES)

    numeric: list[str] = []
    categorical: dict[str, list[str]] = {}
    dropped: dict[str, str] = {}
    n_rows = max(len(frame), 1)
    for col in columns:
        if col == target:
            continue
        series = frame[col]
        if col != date and any(token in col for token in CLAIM_LEAKY_TOKENS):
            dropped[col] = "possible post-decision leakage"
            continue
        if col.endswith("_id") or col in {"id", "policy_number", "claim_number", "policy_id", "customer_id"}:
            dropped[col] = "identifier"
            continue
        if col == date or "date" in col or col.endswith("_at"):
            dropped[col] = "raw date (derived features used instead)" if col == date else "date column"
            continue
        numeric_values = pd.to_numeric(series, errors="coerce")
        if numeric_values.notna().mean() >= 0.95 and series.notna().any():
            if numeric_values.nunique() <= 1:
                dropped[col] = "constant"
            else:
                numeric.append(col)
            continue
        levels = series.dropna().astype(str)
        n_levels = levels.nunique()
        if n_levels <= 1:
            dropped[col] = "constant"
        elif n_levels / n_rows > 0.5:
            dropped[col] = "high-cardinality text"
        else:
            top = levels.value_counts().head(MAX_CATEGORY_LEVELS).index.tolist()
            categorical[col] = sorted(top)
    return ClaimSchema(target, amount, premium, date, numeric, categorical, dropped)


def build_claim_features(frame: pd.DataFrame, schema: ClaimSchema) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    for col in schema.numeric:
        values = frame[col] if col in frame.columns else pd.Series(np.nan, index=frame.index)
        out[col] = pd.to_numeric(values, errors="coerce").astype(float)
    for col, levels in schema.categorical.items():
        values = frame[col] if col in frame.columns else pd.Series(pd.NA, index=frame.index)
        text = values.astype("string")
        out[col] = pd.Categorical(text.where(text.isin(levels)), categories=levels)
    if schema.amount and schema.premium:
        amount = pd.to_numeric(frame.get(schema.amount), errors="coerce")
        premium = pd.to_numeric(frame.get(schema.premium), errors="coerce")
        out["claim_to_premium"] = (amount / premium.where(premium > 0)).astype(float)
    if schema.date:
        source = frame[schema.date] if schema.date in frame.columns else pd.Series(pd.NA, index=frame.index)
        parsed = pd.to_datetime(source, errors="coerce")
        out["incident_month"] = parsed.dt.month.astype(float)
        out["incident_dayofweek"] = parsed.dt.dayofweek.astype(float)
    return out.loc[:, schema.feature_columns]


def claim_labels(frame: pd.DataFrame, schema: ClaimSchema) -> pd.Series:
    return parse_binary_label(frame[schema.target])


AMOUNT_BAND_EDGES: tuple[float, ...] = (0.0, 1_000.0, 5_000.0, 20_000.0, 100_000.0, 500_000.0, float("inf"))
AMOUNT_BAND_LABELS: tuple[str, ...] = ("<1k", "1k-5k", "5k-20k", "20k-100k", "100k-500k", "500k+")


def amount_band(values: pd.Series | np.ndarray) -> pd.Series:
    series = pd.Series(values, dtype=float)
    bands = pd.cut(series, bins=list(AMOUNT_BAND_EDGES), labels=list(AMOUNT_BAND_LABELS), right=False)
    return bands.astype("string").fillna(AMOUNT_BAND_LABELS[0])
