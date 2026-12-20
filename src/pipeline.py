from __future__ import annotations

import argparse
import logging
import time

from src import ingest, score, train
from src.config import get_settings
from src.modeling import METRICS_FILE


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ingest, training and scoring end to end")
    parser.add_argument("--source", choices=["auto", "sample", "files", "kaggle"], default="auto")
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument(
        "--if-missing", action="store_true", help="Do nothing when the database and models already exist"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    if args.if_missing and settings.db_path.exists() and (settings.models_dir / METRICS_FILE).exists():
        logging.getLogger(__name__).info("database and models found, skipping (drop --if-missing to rebuild)")
        return
    started = time.perf_counter()
    if not args.skip_ingest:
        ingest.run(settings, source=args.source)
    train.run(settings)
    score.run(settings)
    logging.getLogger(__name__).info(
        "pipeline finished in %.1fs -> %s", time.perf_counter() - started, settings.db_path
    )


if __name__ == "__main__":
    main()
