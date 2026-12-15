from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ReviewStateStore:
    """Fast WAL-backed SQLite store for watermarks, preferences, and persistent snapshot/GitHub caches."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir).expanduser()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "review_pane.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=3.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        wal_path = Path(f"{self.db_path}-wal")
        # Fast-path: if DB exists and already has our newest table, skip DDL on every startup
        if self.db_path.exists() and self.db_path.stat().st_size > 0:
            try:
                with self._connect() as conn:
                    row = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='github_cache'"
                    ).fetchone()
                    if row is not None:
                        if wal_path.exists() and wal_path.stat().st_size > 1_000_000:
                            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                        return
            except Exception:
                pass
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS session_watermarks (
                    session_id TEXT PRIMARY KEY,
                    last_reviewed_at TEXT NOT NULL,
                    last_reviewed_step INTEGER NOT NULL DEFAULT -1,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS preferences (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS dismissed_items (
                    session_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    dismissed_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, item_id)
                );
                CREATE TABLE IF NOT EXISTS snapshot_cache (
                    cache_key TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS github_cache (
                    repo_path TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )

    def get_watermark(self, session_id: str) -> dict[str, Any] | None:
        if not session_id:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT session_id, last_reviewed_at, last_reviewed_step, updated_at "
                "FROM session_watermarks WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return dict(row) if row else None

    def set_watermark(
        self,
        session_id: str,
        last_reviewed_step: int,
        last_reviewed_at: str | None = None,
    ) -> dict[str, Any]:
        ts = last_reviewed_at or utc_now_iso()
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO session_watermarks (session_id, last_reviewed_at, last_reviewed_step, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    last_reviewed_at = excluded.last_reviewed_at,
                    last_reviewed_step = excluded.last_reviewed_step,
                    updated_at = excluded.updated_at
                """,
                (session_id, ts, int(last_reviewed_step), now),
            )
        return {
            "session_id": session_id,
            "last_reviewed_at": ts,
            "last_reviewed_step": int(last_reviewed_step),
            "updated_at": now,
        }

    def clear_watermark(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM session_watermarks WHERE session_id = ?",
                (session_id,),
            )

    def get_pref(self, key: str, default: str | None = None) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM preferences WHERE key = ?",
                (key,),
            ).fetchone()
            return str(row["value"]) if row else default

    def set_pref(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO preferences (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )

    def dismiss_item(self, session_id: str, item_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO dismissed_items (session_id, item_id, dismissed_at)
                VALUES (?, ?, ?)
                """,
                (session_id, item_id, utc_now_iso()),
            )

    def clear_dismissed(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM dismissed_items WHERE session_id = ?",
                (session_id,),
            )

    def list_dismissed(self, session_id: str) -> list[str]:
        if not session_id:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT item_id FROM dismissed_items WHERE session_id = ?",
                (session_id,),
            ).fetchall()
            return [str(r["item_id"]) for r in rows]

    def get_cached_snapshot(self, cache_key: str) -> tuple[dict[str, Any], float] | None:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT payload_json, updated_at FROM snapshot_cache WHERE cache_key = ?",
                    (cache_key,),
                ).fetchone()
                if not row:
                    return None
                return json.loads(row["payload_json"]), float(row["updated_at"])
        except Exception:
            return None

    def save_cached_snapshot(self, cache_key: str, payload: dict[str, Any]) -> None:
        try:
            raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO snapshot_cache (cache_key, payload_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (cache_key, raw, time.time()),
                )
        except Exception:
            pass

    def get_cached_github(self, repo_path: str) -> tuple[dict[str, Any], float] | None:
        if not repo_path:
            return None
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT payload_json, updated_at FROM github_cache WHERE repo_path = ?",
                    (repo_path,),
                ).fetchone()
                if not row:
                    return None
                return json.loads(row["payload_json"]), float(row["updated_at"])
        except Exception:
            return None

    def save_cached_github(self, repo_path: str, payload: dict[str, Any]) -> None:
        if not repo_path:
            return
        try:
            raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO github_cache (repo_path, payload_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(repo_path) DO UPDATE SET
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (repo_path, raw, time.time()),
                )
        except Exception:
            pass
