from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ["RISK_SKIP_DOTENV"] = "1"

ENV_KEYS = ("RISK_DATA_DIR", "RISK_DB_PATH", "RISK_MODELS_DIR", "TRANSACTIONS_CSV", "CLAIMS_CSV", "API_PRELOAD")


@pytest.fixture(scope="session")
def pipeline_env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("risk")
    saved = {key: os.environ.get(key) for key in ENV_KEYS}
    os.environ["RISK_DATA_DIR"] = str(root / "data")
    os.environ["RISK_DB_PATH"] = str(root / "data" / "risk_engine.db")
    os.environ["RISK_MODELS_DIR"] = str(root / "models")
    os.environ["API_PRELOAD"] = "0"
    os.environ.pop("TRANSACTIONS_CSV", None)
    os.environ.pop("CLAIMS_CSV", None)

    from src import ingest, score, train
    from src.config import get_settings

    settings = get_settings()
    ingest.run(settings, source="sample")
    train.run(settings)
    score.run(settings)
    yield root

    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@pytest.fixture(scope="session")
def api_client(pipeline_env: Path) -> Iterator[TestClient]:
    from api.main import _load_engine, app

    _load_engine.cache_clear()
    with TestClient(app) as client:
        yield client
    _load_engine.cache_clear()
