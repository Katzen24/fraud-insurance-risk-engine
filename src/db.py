from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd


@contextmanager
def connect(db_path: Path, read_only: bool = False) -> Iterator[sqlite3.Connection]:
    if read_only:
        if not db_path.exists():
            raise FileNotFoundError(f"Database not found at {db_path}. Run the pipeline first.")
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    else:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        if not read_only:
            conn.commit()
    finally:
        conn.close()


def replace_table(conn: sqlite3.Connection, name: str, frame: pd.DataFrame, chunksize: int = 100_000) -> int:
    frame.to_sql(name, conn, if_exists="replace", index=False, chunksize=chunksize)
    return len(frame)


def append_table(conn: sqlite3.Connection, name: str, frame: pd.DataFrame, chunksize: int = 100_000) -> int:
    frame.to_sql(name, conn, if_exists="append", index=False, chunksize=chunksize)
    return len(frame)


def read_frame(conn: sqlite3.Connection, query: str, params: tuple[Any, ...] | dict[str, Any] = ()) -> pd.DataFrame:
    return pd.read_sql_query(query, conn, params=params)


def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name = ?", (name,)).fetchone()
    return row is not None


def create_index(conn: sqlite3.Connection, table: str, columns: list[str]) -> None:
    cols = ", ".join(columns)
    conn.execute(f"CREATE INDEX IF NOT EXISTS ix_{table}_{'_'.join(columns)} ON {table} ({cols})")
