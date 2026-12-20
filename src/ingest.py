from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from src import db
from src.config import Settings, get_settings
from src.features import (
    TRANSACTION_ALIASES,
    ValidationReport,
    clean_claims,
    normalize_columns,
    validate_transactions,
)
from src.sample_data import write_samples

log = logging.getLogger(__name__)

TRANSACTIONS_DATASET = "sriharshaeedala/financial-fraud-detection-dataset"
CLAIMS_DATASET = "mobeenfatimah/insurance-claim-fraud-detection-dataset"
CHUNK_ROWS = 500_000

Source = Literal["auto", "sample", "files", "kaggle"]


@dataclass(frozen=True)
class ResolvedSources:
    transactions: Path
    claims: Path
    origin: str


def find_csv(path: Path) -> Path:
    if path.is_file():
        return path
    if path.is_dir():
        candidates = sorted(path.rglob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
        if candidates:
            return candidates[0]
    raise FileNotFoundError(f"No CSV found at {path}")


def download_from_kaggle(handle: str) -> Path:
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError("kagglehub is not installed. Run: pip install kagglehub") from exc
    return find_csv(Path(kagglehub.dataset_download(handle)))


def resolve_sources(settings: Settings, source: Source) -> ResolvedSources:
    if source == "kaggle":
        return ResolvedSources(
            download_from_kaggle(TRANSACTIONS_DATASET), download_from_kaggle(CLAIMS_DATASET), "kaggle"
        )
    tx_path = settings.transactions_csv
    claims_path = settings.claims_csv
    raw_tx = settings.raw_dir / "transactions"
    raw_claims = settings.raw_dir / "claims"
    if tx_path is None and raw_tx.exists() and any(raw_tx.rglob("*.csv")):
        tx_path = raw_tx
    if claims_path is None and raw_claims.exists() and any(raw_claims.rglob("*.csv")):
        claims_path = raw_claims

    if source == "files" and tx_path is None:
        raise FileNotFoundError("Set TRANSACTIONS_CSV or drop the CSV into data/raw/transactions/")
    if source == "sample" or tx_path is None:
        sample_tx, sample_claims = write_samples(settings.sample_dir)
        return ResolvedSources(sample_tx, sample_claims, "synthetic-sample")

    if claims_path is None:
        log.warning("No claims file configured, using the synthetic claims sample")
        _, sample_claims = write_samples(settings.sample_dir)
        return ResolvedSources(find_csv(tx_path), sample_claims, "files+synthetic-claims")
    return ResolvedSources(find_csv(tx_path), find_csv(claims_path), "files")


def ingest_transactions(conn, path: Path) -> ValidationReport:
    total = ValidationReport("transactions", 0, 0)
    next_id = 1
    conn.execute("DROP TABLE IF EXISTS transactions")
    for chunk in pd.read_csv(path, chunksize=CHUNK_ROWS):
        frame = normalize_columns(chunk, TRANSACTION_ALIASES)
        clean, report = validate_transactions(frame)
        clean.insert(0, "tx_id", range(next_id, next_id + len(clean)))
        next_id += len(clean)
        db.append_table(conn, "transactions", clean)
        total.rows_in += report.rows_in
        total.rows_out += report.rows_out
        for key, value in report.issues.items():
            total.issues[key] = total.issues.get(key, 0) + value
        log.info("transactions: %s rows loaded", f"{total.rows_out:,}")
    db.create_index(conn, "transactions", ["step"])
    db.create_index(conn, "transactions", ["tx_id"])
    return total


def ingest_claims(conn, path: Path) -> ValidationReport:
    raw = pd.read_csv(path, low_memory=False)
    clean = clean_claims(raw)
    duplicates = int(clean.duplicated().sum())
    clean = clean.drop_duplicates().reset_index(drop=True)
    clean.insert(0, "claim_key", range(1, len(clean) + 1))
    db.replace_table(conn, "claims", clean)
    nulls = int(clean.isna().any(axis=1).sum())
    return ValidationReport(
        "claims",
        rows_in=len(raw),
        rows_out=len(clean),
        issues={"duplicate_rows": duplicates, "rows_with_nulls": nulls},
    )


def run(settings: Settings | None = None, source: Source = "auto") -> ResolvedSources:
    settings = settings or get_settings()
    sources = resolve_sources(settings, source)
    started = time.perf_counter()
    with db.connect(settings.db_path) as conn:
        tx_report = ingest_transactions(conn, sources.transactions)
        claims_report = ingest_claims(conn, sources.claims)
        quality = pd.DataFrame(tx_report.as_records() + claims_report.as_records())
        db.replace_table(conn, "data_quality", quality)
        meta = pd.DataFrame(
            [
                {"key": "source_origin", "value": sources.origin},
                {"key": "transactions_file", "value": sources.transactions.name},
                {"key": "claims_file", "value": sources.claims.name},
                {"key": "ingested_at", "value": pd.Timestamp.now(tz="UTC").isoformat()},
            ]
        )
        db.replace_table(conn, "run_metadata", meta)
    log.info(
        "ingest done in %.1fs: %s transactions, %s claims (%s)",
        time.perf_counter() - started,
        f"{tx_report.rows_out:,}",
        f"{claims_report.rows_out:,}",
        sources.origin,
    )
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(description="Load transactions and claims CSVs into SQLite")
    parser.add_argument("--source", choices=["auto", "sample", "files", "kaggle"], default="auto")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(source=args.source)


if __name__ == "__main__":
    main()
