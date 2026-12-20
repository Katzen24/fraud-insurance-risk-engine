from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    if os.environ.get("RISK_SKIP_DOTENV") == "1" or not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _data_location(name: str) -> Path | None:
    value = os.environ.get(name)
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if path.is_file() or (path.is_dir() and any(path.rglob("*.csv"))):
        return path
    return None


def _path_from_env(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


def _float_from_env(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value else default


def _int_from_env(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value else default


@dataclass(frozen=True)
class CompositeWeights:
    claim: float = 0.55
    exposure: float = 0.25
    financial: float = 0.20

    def normalized(self) -> CompositeWeights:
        total = self.claim + self.exposure + self.financial
        if total <= 0:
            raise ValueError("Composite weights must add up to a positive number")
        return CompositeWeights(self.claim / total, self.exposure / total, self.financial / total)


@dataclass(frozen=True)
class Settings:
    db_path: Path
    models_dir: Path
    sample_dir: Path
    raw_dir: Path
    transactions_csv: Path | None
    claims_csv: Path | None
    max_train_rows: int
    random_state: int
    weights: CompositeWeights = field(default_factory=CompositeWeights)
    elevated_tier: float = 0.60
    high_tier: float = 0.80

    @property
    def data_dir(self) -> Path:
        return self.db_path.parent


def get_settings() -> Settings:
    load_dotenv()
    data_dir = _path_from_env("RISK_DATA_DIR", PROJECT_ROOT / "data")
    tx = os.environ.get("TRANSACTIONS_CSV") or _data_location("TRANSACTIONS_HOST_DIR")
    claims = os.environ.get("CLAIMS_CSV") or _data_location("CLAIMS_HOST_DIR")
    weights = CompositeWeights(
        claim=_float_from_env("WEIGHT_CLAIM", 0.55),
        exposure=_float_from_env("WEIGHT_EXPOSURE", 0.25),
        financial=_float_from_env("WEIGHT_FINANCIAL", 0.20),
    ).normalized()
    return Settings(
        db_path=_path_from_env("RISK_DB_PATH", data_dir / "risk_engine.db"),
        models_dir=_path_from_env("RISK_MODELS_DIR", PROJECT_ROOT / "models"),
        sample_dir=data_dir / "sample",
        raw_dir=data_dir / "raw",
        transactions_csv=Path(tx).expanduser() if tx else None,
        claims_csv=Path(claims).expanduser() if claims else None,
        max_train_rows=_int_from_env("MAX_TRAIN_ROWS", 1_500_000),
        random_state=_int_from_env("RANDOM_STATE", 42),
        weights=weights,
        elevated_tier=_float_from_env("TIER_ELEVATED", 0.60),
        high_tier=_float_from_env("TIER_HIGH", 0.80),
    )
