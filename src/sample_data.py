from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import get_settings

TRANSACTION_TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
TYPE_WEIGHTS = (0.22, 0.35, 0.01, 0.34, 0.08)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def make_transactions(n_rows: int = 30_000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    step = np.sort(rng.integers(1, 744, size=n_rows))
    tx_type = rng.choice(TRANSACTION_TYPES, size=n_rows, p=TYPE_WEIGHTS)
    amount = np.round(rng.lognormal(mean=10.5, sigma=1.3, size=n_rows), 2)
    old_org = np.round(rng.lognormal(mean=10.8, sigma=1.6, size=n_rows) * (rng.random(n_rows) > 0.25), 2)

    hour = step % 24
    eligible = np.isin(tx_type, ("TRANSFER", "CASH_OUT"))
    night = (hour < 6).astype(float)
    logit = -4.4 + 1.4 * night + 0.9 * (tx_type == "TRANSFER") + 0.35 * np.log1p(amount / 50_000)
    is_fraud = (eligible & (rng.random(n_rows) < _sigmoid(logit))).astype(int)

    amount = np.where(is_fraud == 1, np.maximum(old_org, amount), amount)
    old_org = np.where((is_fraud == 1) & (old_org == 0), amount, old_org)

    debit = np.isin(tx_type, ("CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"))
    new_org = np.where(debit, np.maximum(old_org - amount, 0.0), old_org + amount)
    new_org = np.where(is_fraud == 1, 0.0, new_org)
    sloppy = rng.random(n_rows) < 0.04
    new_org = np.where(sloppy & (is_fraud == 0), old_org, new_org)
    drained = (is_fraud == 0) & debit & (rng.random(n_rows) < 0.03)
    amount = np.where(drained, np.maximum(old_org, 1.0), amount)
    new_org = np.where(drained, 0.0, new_org)
    partial = (is_fraud == 1) & (rng.random(n_rows) < 0.25)
    new_org = np.where(partial, np.round(old_org * rng.uniform(0.05, 0.4, size=n_rows), 2), new_org)

    merchant = tx_type == "PAYMENT"
    old_dest = np.where(merchant, 0.0, np.round(rng.lognormal(11.5, 1.8, size=n_rows) * (rng.random(n_rows) > 0.3), 2))
    dest_moves = np.isin(tx_type, ("CASH_OUT", "TRANSFER", "DEBIT"))
    new_dest = np.where(dest_moves, old_dest + amount, np.where(merchant, 0.0, np.maximum(old_dest - amount, 0.0)))
    hidden = (is_fraud == 1) & (rng.random(n_rows) < 0.5)
    old_dest = np.where(hidden, 0.0, old_dest)
    new_dest = np.where(hidden, 0.0, new_dest)

    name_orig = np.char.add("C", rng.integers(10**8, 10**9, size=n_rows).astype(str))
    dest_prefix = np.where(merchant, "M", "C")
    name_dest = np.char.add(dest_prefix, rng.integers(10**8, 10**9, size=n_rows).astype(str))
    flagged = ((is_fraud == 1) & (tx_type == "TRANSFER") & (amount > 200_000)).astype(int)

    return pd.DataFrame(
        {
            "step": step,
            "type": tx_type,
            "amount": np.round(amount, 2),
            "nameOrig": name_orig,
            "oldbalanceOrg": np.round(old_org, 2),
            "newbalanceOrig": np.round(new_org, 2),
            "nameDest": name_dest,
            "oldbalanceDest": np.round(old_dest, 2),
            "newbalanceDest": np.round(new_dest, 2),
            "isFraud": is_fraud,
            "isFlaggedFraud": flagged,
        }
    )


def make_claims(n_rows: int = 4_000, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2022-01-01")
    incident_offset = rng.integers(0, 3 * 365, size=n_rows)
    incident_date = start + pd.to_timedelta(incident_offset, unit="D")
    tenure_months = rng.integers(1, 240, size=n_rows)
    policy_type = rng.choice(["auto", "home", "health", "travel"], size=n_rows, p=[0.45, 0.25, 0.2, 0.1])
    region = rng.choice(["north", "south", "east", "west", "central"], size=n_rows)
    incident_type = rng.choice(["collision", "theft", "fire", "water_damage", "medical", "vandalism"], size=n_rows)
    severity = rng.choice(["minor", "major", "total_loss"], size=n_rows, p=[0.55, 0.33, 0.12])
    premium = np.round(rng.normal(1_250, 320, size=n_rows).clip(300, 3_500), 2)
    deductible = rng.choice([250, 500, 1_000, 2_000], size=n_rows)
    coverage_limit = rng.choice([25_000, 50_000, 100_000, 250_000], size=n_rows)
    severity_factor = pd.Series(severity).map({"minor": 0.6, "major": 1.4, "total_loss": 2.6}).to_numpy()
    claim_amount = np.round(rng.lognormal(8.6, 0.8, size=n_rows) * severity_factor, 2)
    prior_claims = rng.poisson(0.6, size=n_rows)
    days_to_report = rng.gamma(2.0, 4.0, size=n_rows).round().astype(int)
    police_report = rng.choice(["YES", "NO", "?"], size=n_rows, p=[0.55, 0.35, 0.10])
    witnesses = rng.integers(0, 4, size=n_rows)
    incident_hour = rng.integers(0, 24, size=n_rows)
    customer_age = rng.integers(19, 80, size=n_rows)

    logit = (
        -3.2
        + 0.8 * np.log1p(claim_amount / premium)
        - 0.018 * tenure_months
        + 0.7 * prior_claims
        + 0.08 * days_to_report
        + 1.1 * (police_report == "NO")
        - 0.4 * witnesses
        + 0.9 * np.isin(incident_type, ["theft", "fire"])
        + 0.8 * (incident_hour < 5)
    )
    fraud = rng.random(n_rows) < _sigmoid(logit)

    return pd.DataFrame(
        {
            "claim_id": [f"CLM-{i:06d}" for i in range(1, n_rows + 1)],
            "policy_number": rng.integers(100_000, 999_999, size=n_rows),
            "customer_age": customer_age,
            "months_as_customer": tenure_months,
            "policy_type": policy_type,
            "policy_annual_premium": premium,
            "policy_deductable": deductible,
            "coverage_limit": coverage_limit,
            "region": region,
            "incident_date": incident_date.strftime("%Y-%m-%d"),
            "incident_type": incident_type,
            "incident_severity": severity,
            "incident_hour_of_the_day": incident_hour,
            "witnesses": witnesses,
            "police_report_available": police_report,
            "prior_claims": prior_claims,
            "days_to_report": days_to_report,
            "total_claim_amount": claim_amount,
            "fraud_reported": np.where(fraud, "Y", "N"),
        }
    )


def write_samples(target_dir: Path, n_transactions: int = 30_000, n_claims: int = 4_000) -> tuple[Path, Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    tx_path = target_dir / "transactions_sample.csv"
    claims_path = target_dir / "claims_sample.csv"
    make_transactions(n_transactions).to_csv(tx_path, index=False)
    make_claims(n_claims).to_csv(claims_path, index=False)
    return tx_path, claims_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a small synthetic dataset for offline runs")
    parser.add_argument("--transactions", type=int, default=30_000)
    parser.add_argument("--claims", type=int, default=4_000)
    args = parser.parse_args()
    tx_path, claims_path = write_samples(get_settings().sample_dir, args.transactions, args.claims)
    print(f"wrote {tx_path}")
    print(f"wrote {claims_path}")


if __name__ == "__main__":
    main()
